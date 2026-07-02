"""Perception agents: turn raw telecom data into typed Evidence on the blackboard.

  AlarmAgent    - normalize/correlate alarms, find earliest (root) alarm
  KpiAgent      - detect KPI anomalies and quantify impact
  LogAgent      - extract error log signatures
  TopologyAgent - compute blast radius / affected sub-network
"""
from __future__ import annotations

import math
import json
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (Domain, Evidence, EvidenceKind,
                                      LLMObservationCandidate,
                                      LLMObservationInterpretation,
                                      ObservationNodeProfile,
                                      TimeAlignedObservationProfile)
from telco_marco.data.generator import Incident
from telco_marco.llm.backend import (LLMBackend, LLMConfigurationError,
                                     LLMRequestError)


class AlarmAgent:
    name = "alarm_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        crit = [a for a in inc.alarms if a.severity in ("critical", "major")]
        crit.sort(key=lambda a: a.t)
        for a in inc.alarms:
            bb.add_evidence(Evidence(
                kind=EvidenceKind.ALARM,
                summary=f"{a.alarm_type} ({a.severity}) on {a.ne_id} @t={a.t}s",
                source_agent=self.name,
                payload={"alarm_id": a.id, "type": a.alarm_type,
                         "severity": a.severity, "t": a.t},
                node_ref=a.ne_id, domain=a.domain, strength="retrieved",
            ))
        earliest = crit[0] if crit else None
        bb.log("EVIDENCE", self.name,
               f"Ingested {len(inc.alarms)} alarms; "
               f"earliest critical/major: "
               f"{earliest.alarm_type+'@'+earliest.ne_id if earliest else 'none'}",
               earliest_node=earliest.ne_id if earliest else None)


class KpiAgent:
    name = "kpi_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        anomalies = 0
        for k in inc.kpis:
            statistically_anomalous = (
                k.anomaly_score >= 3.0 and k.persistence >= 0.10
            )
            if abs(k.deviation) > 0.2 or statistically_anomalous:
                anomalies += 1
                bb.add_evidence(Evidence(
                    kind=EvidenceKind.KPI,
                    summary=f"{k.kpi} {k.deviation:+.0%} on {k.ne_id} "
                            f"({k.baseline:.0f}->{k.value:.1f}) @t={k.t}s",
                    source_agent=self.name,
                    payload={"kpi": k.kpi, "deviation": k.deviation,
                             "value": k.value, "baseline": k.baseline, "t": k.t,
                             "anomaly_score": k.anomaly_score,
                             "persistence": k.persistence,
                             "metric_family": k.metric_family,
                             "direction": k.direction},
                    node_ref=k.ne_id, domain=k.domain, strength="retrieved",
                ))
        bb.log("EVIDENCE", self.name, f"Detected {anomalies} KPI anomalies")


class LogAgent:
    name = "log_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        for lg in inc.logs:
            if lg.severity in ("ERROR", "WARN"):
                bb.add_evidence(Evidence(
                    kind=EvidenceKind.LOG,
                    summary=f"[{lg.severity}] {lg.ne_id}: {lg.template} @t={lg.t}s",
                    source_agent=self.name,
                    payload={"template": lg.template, "severity": lg.severity, "t": lg.t},
                    node_ref=lg.ne_id, domain=lg.domain, strength="retrieved",
                ))
        bb.log("EVIDENCE", self.name, f"Extracted {len(inc.logs)} log signatures")


class TopologyAgent:
    name = "topology_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        topo = inc.topology
        affected_nodes = {e.node_ref for e in bb.evidence.values() if e.node_ref}
        # blast radius summary
        bb.add_evidence(Evidence(
            kind=EvidenceKind.TOPOLOGY,
            summary=f"Affected sub-network spans {len(affected_nodes)} NEs "
                    f"across {len({topo.elements[n].domain for n in affected_nodes if n in topo.elements})} domains",
            source_agent=self.name,
            payload={"affected": sorted(affected_nodes)},
            domain=Domain.UNKNOWN, strength="retrieved",
        ))
        bb.log("EVIDENCE", self.name,
               f"Computed blast radius over {len(affected_nodes)} NEs")


class ObservationFusionAgent:
    """Tool-assisted multimodal perception summary.

    TAMO-style systems avoid feeding raw observability streams directly to the
    LLM. This deterministic tool performs the same design move for the
    prototype: it fuses alarm/KPI/log evidence into node-level, time-aligned
    profiles that downstream agents and reports can audit.
    """
    name = "observation_fusion"

    @staticmethod
    def _event_time(ev: Evidence) -> int:
        return int(ev.payload.get("t", 10**6))

    @staticmethod
    def _profile_strength(ev: Evidence) -> float:
        if ev.kind != EvidenceKind.KPI:
            return 0.0
        anomaly = max(0.0, float(ev.payload.get("anomaly_score", 0.0)))
        persistence = max(
            0.0, min(1.0, float(ev.payload.get("persistence", 0.0)))
        )
        if anomaly > 0.0:
            return anomaly * (0.5 + 0.5 * persistence)
        return min(10.0, 10.0 * abs(float(ev.payload.get("deviation", 0.0))))

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        by_node: Dict[str, List[Evidence]] = defaultdict(list)
        for ev in bb.evidence.values():
            if ev.node_ref and ev.kind in (
                EvidenceKind.ALARM, EvidenceKind.KPI, EvidenceKind.LOG
            ):
                by_node[ev.node_ref].append(ev)
        if not by_node:
            bb.observation_profile = TimeAlignedObservationProfile()
            return

        node_times = {
            node: min(self._event_time(ev) for ev in evidence)
            for node, evidence in by_node.items()
        }
        global_first = min(node_times.values())
        global_last = max(
            self._event_time(ev)
            for evidence in by_node.values()
            for ev in evidence
        )
        max_profile_strength = max(
            (
                self._profile_strength(ev)
                for evidence in by_node.values()
                for ev in evidence
            ),
            default=0.0,
        )

        raw_downstream_support: Dict[str, float] = {}
        for node, first in node_times.items():
            descendants = set(inc.topology.downstream(node))
            support = 0.0
            for descendant in descendants:
                if descendant not in by_node:
                    continue
                if node_times[descendant] >= first:
                    # Later downstream evidence is useful but should not let a
                    # broad upstream node dominate without direct root signal.
                    support += 1.0 / max(1.0, math.sqrt(len(descendants) or 1))
            raw_downstream_support[node] = support
        max_downstream = max(raw_downstream_support.values(), default=0.0)

        profiles: List[ObservationNodeProfile] = []
        all_modalities = set()
        for node, evidence in by_node.items():
            counts = Counter(ev.kind.value for ev in evidence)
            all_modalities.update(counts)
            first_seen = node_times[node]
            last_seen = max(self._event_time(ev) for ev in evidence)
            metric_strength_by_family: Dict[str, float] = defaultdict(float)
            for ev in evidence:
                if ev.kind == EvidenceKind.KPI:
                    family = str(
                        ev.payload.get("metric_family")
                        or ev.payload.get("kpi")
                        or ""
                    )
                    metric_strength_by_family[family] += self._profile_strength(ev)
            dominant_family = ""
            profile_strength = 0.0
            if metric_strength_by_family:
                dominant_family, profile_strength = max(
                    metric_strength_by_family.items(),
                    key=lambda item: item[1],
                )
            modality_score = min(len(counts), 3) / 3.0
            has_direct_fault_signal = any(
                (
                    ev.kind == EvidenceKind.ALARM
                    and ev.payload.get("severity") in ("critical", "major")
                )
                or (
                    ev.kind == EvidenceKind.LOG
                    and ev.payload.get("severity") == "ERROR"
                )
                for ev in evidence
            )
            temporal_score = max(
                0.0,
                1.0 - 0.08 * max(0, first_seen - global_first),
            )
            normalized_profile = (
                profile_strength / max_profile_strength
                if max_profile_strength > 0 else 0.0
            )
            downstream_support = (
                raw_downstream_support[node] / max_downstream
                if max_downstream > 0 else 0.0
            )
            fused_score = (
                0.34 * float(has_direct_fault_signal)
                + 0.22 * modality_score
                + 0.18 * temporal_score
                + 0.16 * downstream_support
                + 0.10 * normalized_profile
            )
            role_hint = (
                "candidate"
                if has_direct_fault_signal or first_seen == global_first
                else "symptom"
                if downstream_support == 0.0
                else "context"
            )
            profiles.append(
                ObservationNodeProfile(
                    node_ref=node,
                    first_seen=first_seen,
                    last_seen=last_seen,
                    modality_counts=dict(sorted(counts.items())),
                    evidence_refs=[ev.id for ev in evidence],
                    dominant_metric_family=dominant_family,
                    profile_strength=round(profile_strength, 4),
                    downstream_support=round(downstream_support, 4),
                    fused_score=round(min(1.0, fused_score), 4),
                    role_hint=role_hint,
                )
            )

        profiles.sort(
            key=lambda profile: (-profile.fused_score, profile.first_seen, profile.node_ref)
        )
        bb.observation_profile = TimeAlignedObservationProfile(
            nodes=profiles,
            modality_set=sorted(all_modalities),
            time_span=[global_first, global_last],
        )
        bb.log(
            "EVIDENCE",
            self.name,
            (
                "Built time-aligned multimodal observation profile for "
                f"{len(profiles)} nodes"
            ),
            top=[
                {
                    "node": p.node_ref,
                    "score": p.fused_score,
                    "modalities": p.modality_counts,
                    "first_seen": p.first_seen,
                }
                for p in profiles[:5]
            ],
        )


LLM_OBSERVATION_FUSION_SYSTEM_PROMPT = """\
You are the LLM OBSERVATION FUSION INTERPRETER in a telecom NOC multi-agent
RCA system. A tool has already normalized raw alarms, KPIs, logs and topology
into a time-aligned observation profile. Interpret that profile, but do not
invent nodes or evidence.

Return ONLY a JSON object:
{
  "narrative": "short incident-level observation summary",
  "candidates": [
    {
      "node_ref": "NE-ID",
      "role_hint": "candidate|symptom|context",
      "confidence": 0.0,
      "rationale": "why this node has that role",
      "evidence_refs": ["ev-..."],
      "risk_notes": ["possible ambiguity"]
    }
  ]
}

Rules:
- Use only supplied node_ref values and evidence_refs.
- Focus on temporal precedence, cross-modal support, topology propagation and
  symptom-as-cause risks.
- Do not produce a final root-cause verdict and do not propose network changes.
- If signals are weak, mark nodes as context/symptom and explain uncertainty.
"""


def _json_object(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        obj = json.loads(text[start:end + 1])
        return obj if isinstance(obj, dict) else {}
    except (json.JSONDecodeError, ValueError):
        return {}


class LLMObservationFusionAgent:
    """LLM-first interpreter over the tool-fused perception profile.

    This agent adds semantic interpretation that pure scoring cannot express
    well (for example, "this node is likely a downstream symptom despite many
    alarms"). It is bounded to known nodes/evidence and can only nudge the
    observation profile used by diagnosis; it cannot create hypotheses or
    verdicts directly.
    """
    name = "llm_observation_fusion"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    @staticmethod
    def _context(bb: Blackboard) -> str:
        profile_rows = []
        if bb.observation_profile:
            for node in bb.observation_profile.nodes[:16]:
                ev_rows = []
                for ev in bb.evidence_for(node.evidence_refs[:8]):
                    ev_rows.append({
                        "id": ev.id,
                        "kind": ev.kind.value,
                        "node": ev.node_ref,
                        "summary": ev.summary[:180],
                        "severity": ev.payload.get("severity", ""),
                        "t": ev.payload.get("t"),
                    })
                profile_rows.append({
                    "node_ref": node.node_ref,
                    "first_seen": node.first_seen,
                    "last_seen": node.last_seen,
                    "modalities": node.modality_counts,
                    "dominant_metric_family": node.dominant_metric_family,
                    "profile_strength": node.profile_strength,
                    "downstream_support": node.downstream_support,
                    "fused_score": node.fused_score,
                    "tool_role_hint": node.role_hint,
                    "evidence_refs": node.evidence_refs[:8],
                    "evidence": ev_rows,
                })
        topology_edges = []
        if bb.tacg:
            for parent, children in bb.tacg.topology.children.items():
                for child in children:
                    topology_edges.append({"parent": parent, "child": child})
        return json.dumps(
            {
                "incident_id": bb.incident_id,
                "profile": profile_rows,
                "valid_nodes": (
                    list(bb.tacg.topology.elements.keys()) if bb.tacg else []
                ),
                "topology_edges": topology_edges[:120],
                "symptom_nodes": list(bb.tacg.symptom_nodes()) if bb.tacg else [],
                "allowed_roles": ["candidate", "symptom", "context"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _validate(obj: Dict[str, Any], bb: Blackboard) -> LLMObservationInterpretation:
        valid_nodes = set(bb.tacg.topology.elements.keys()) if bb.tacg else set()
        valid_ev_ids = set(bb.evidence)
        allowed_roles = {"candidate", "symptom", "context"}
        rows = obj.get("candidates", [])
        if not isinstance(rows, list):
            rows = []
        candidates: List[LLMObservationCandidate] = []
        seen = set()
        for row in rows[:10]:
            if not isinstance(row, dict):
                continue
            node = str(row.get("node_ref", "")).strip()
            if node not in valid_nodes or node in seen:
                continue
            role = str(row.get("role_hint", "context")).strip().lower()
            if role not in allowed_roles:
                role = "context"
            refs = [
                str(ref) for ref in row.get("evidence_refs", [])
                if str(ref) in valid_ev_ids
            ][:8]
            if not refs:
                # Interpretation must remain evidence-attached; use the
                # profile's local refs if the model selected a real node but
                # omitted exact IDs.
                profile = next(
                    (
                        item for item in (bb.observation_profile.nodes if bb.observation_profile else [])
                        if item.node_ref == node
                    ),
                    None,
                )
                refs = list(profile.evidence_refs[:4]) if profile else []
            try:
                confidence = float(row.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            candidates.append(
                LLMObservationCandidate(
                    node_ref=node,
                    role_hint=role,
                    confidence=max(0.0, min(1.0, confidence)),
                    rationale=str(row.get("rationale", "")).strip()[:500],
                    evidence_refs=refs,
                    risk_notes=[
                        str(note).strip()[:240]
                        for note in row.get("risk_notes", [])
                        if str(note).strip()
                    ][:4],
                )
            )
            seen.add(node)
        return LLMObservationInterpretation(
            candidates=candidates,
            narrative=str(obj.get("narrative", "")).strip()[:800],
        )

    @staticmethod
    def _apply_bounded_nudge(bb: Blackboard, interpretation: LLMObservationInterpretation) -> None:
        if not bb.observation_profile:
            return
        by_node = {node.node_ref: node for node in bb.observation_profile.nodes}
        for candidate in interpretation.candidates:
            profile = by_node.get(candidate.node_ref)
            if profile is None:
                continue
            if candidate.role_hint == "candidate" and candidate.confidence >= 0.50:
                profile.role_hint = "candidate"
                profile.fused_score = round(
                    min(1.0, max(profile.fused_score, 0.45 + 0.35 * candidate.confidence)),
                    4,
                )
            elif candidate.role_hint == "symptom" and candidate.confidence >= 0.70:
                # The LLM may demote a downstream-looking node, but not erase
                # its score; diagnosis can still consider it if evidence wins.
                profile.role_hint = "symptom"
                profile.fused_score = round(min(profile.fused_score, 0.55), 4)
        bb.observation_profile.nodes.sort(
            key=lambda profile: (-profile.fused_score, profile.first_seen, profile.node_ref)
        )

    def perceive(self, bb: Blackboard, raise_on_error: bool = False) -> int:
        if self.backend is None:
            raise LLMConfigurationError(
                "LLMObservationFusionAgent requires an LLM backend"
            )
        if not bb.observation_profile or not bb.observation_profile.nodes:
            # No observable evidence means there is nothing to ground. This is a
            # safe abstention condition (evidence-or-abstain), not an LLM
            # failure, so do not raise even in strict mode.
            return 0
        try:
            raw = self.backend.complete(
                LLM_OBSERVATION_FUSION_SYSTEM_PROMPT,
                self._context(bb),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("EVIDENCE", self.name, f"LLM observation fusion failed: {exc}")
            if raise_on_error:
                raise LLMRequestError(
                    f"LLM observation fusion failed: {exc}"
                ) from exc
            return 0
        interpretation = self._validate(_json_object(raw), bb)
        if not interpretation.candidates:
            bb.log(
                "EVIDENCE",
                self.name,
                "LLM observation fusion rejected: no valid grounded candidates",
            )
            if raise_on_error:
                raise LLMRequestError(
                    "LLM observation fusion rejected: no valid grounded candidates"
                )
            return 0
        self._apply_bounded_nudge(bb, interpretation)
        bb.llm_observation_interpretation = interpretation
        bb.log(
            "EVIDENCE",
            self.name,
            (
                "LLM interpreted fused observations for "
                f"{len(interpretation.candidates)} nodes"
            ),
            candidates=[
                {
                    "node": item.node_ref,
                    "role": item.role_hint,
                    "confidence": item.confidence,
                }
                for item in interpretation.candidates
            ],
        )
        return len(interpretation.candidates)


def run_perception(
    bb: Blackboard,
    inc: Incident,
    llm_backend: Optional[LLMBackend] = None,
    strict_llm: bool = False,
) -> None:
    AlarmAgent().perceive(bb, inc)
    KpiAgent().perceive(bb, inc)
    LogAgent().perceive(bb, inc)
    TopologyAgent().perceive(bb, inc)
    ObservationFusionAgent().perceive(bb, inc)
    if llm_backend is not None or strict_llm:
        LLMObservationFusionAgent(llm_backend).perceive(
            bb,
            raise_on_error=strict_llm,
        )
