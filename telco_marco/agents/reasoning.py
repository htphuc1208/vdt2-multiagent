"""Reasoning agents: causal analysis, hypothesis generation, debate, verification."""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Set

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (Argument, Domain, Evidence, EvidenceKind,
                                      Hypothesis, InformationRequest)
from telco_marco.data.generator import Incident
from telco_marco.llm.backend import (LLMBackend, LLMConfigurationError,
                                     LLMRequestError)


LLM_VERIFICATION_SYSTEM_PROMPT = """\
You are the LLM BOUNDED VERIFIER in a telecom NOC multi-agent RCA system.
Verify or reject one candidate root-cause hypothesis using only the supplied
blackboard evidence, topology and observation profile. Do not use outside fault
signature tables, ground-truth labels, or invented telemetry.

Return ONLY a JSON object:
{
  "verified": false,
  "uncertainty": 1.0,
  "root_signal_present": false,
  "fault_class_supported": false,
  "propagation_consistency": 0.0,
  "temporal_consistency": 0.0,
  "missing_evidence": ["specific observation needed"],
  "evidence_refs": ["ev-..."],
  "verification_basis": "short grounded rationale",
  "automation_eligible": false
}

Rules:
- Cite only evidence IDs supplied in the input.
- A verified hypothesis must cite direct telemetry on the claimed root node.
- automation_eligible should be true only when direct root alarm or log evidence
  supports the claim; metric-only cases can still be useful but are not
  automation eligible.
- If evidence is insufficient or ambiguous, set verified=false and raise
  uncertainty instead of guessing.
"""


def _modalities(evidence) -> Set[EvidenceKind]:
    """Independent telemetry modalities, not telecom network domains."""
    return {
        e.kind for e in evidence
        if e.kind in (EvidenceKind.ALARM, EvidenceKind.KPI, EvidenceKind.LOG)
    }


def _text_similarity(left: str, right: str) -> float:
    a = set(re.findall(r"[a-z0-9_]+", left.lower()))
    b = set(re.findall(r"[a-z0-9_]+", right.lower()))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CausalAnalystAgent:
    """Ranks candidate root nodes on the TACG.

    Seeds candidates from nodes that own an EARLY critical/major alarm (classic
    fault-localization heuristic: the originating fault fires first), then
    augments with topology coverage-ranked candidates so over-broad upstream
    nodes are still considered (and later filtered by verification/parsimony).
    """
    name = "causal_analyst"

    def analyze(self, bb: Blackboard) -> List[str]:
        from telco_marco.core.schemas import EvidenceKind
        # Nodes with direct fault signals, ordered by onset time. ERROR logs are
        # included because FM alarm loss must not erase a still-observable root.
        owners = {}
        for ev in bb.evidence.values():
            if ev.kind == EvidenceKind.ALARM and ev.node_ref:
                if ev.payload.get("severity") in ("critical", "major"):
                    t = ev.payload.get("t", 10**6)
                    owners[ev.node_ref] = min(owners.get(ev.node_ref, 10**6), t)
            elif (
                ev.kind == EvidenceKind.LOG and ev.node_ref
                and ev.payload.get("severity") == "ERROR"
            ):
                t = ev.payload.get("t", 10**6)
                owners[ev.node_ref] = min(owners.get(ev.node_ref, 10**6), t)
        seeds = sorted(owners, key=lambda n: owners[n])
        # Profile-based external telemetry may have no alarm/log at all. Seed
        # candidates from persistent, high-magnitude pre/post KPI shifts. This
        # is label-free: only the observed distribution change is used. The
        # score is topology-aware: root-level metric shift is required, then
        # downstream shifts of the same family provide causal support, while
        # overly broad roots are penalized by profile specificity.
        profile_by_node_family: Dict[str, Dict[str, float]] = {}
        for ev in bb.evidence.values():
            if ev.kind != EvidenceKind.KPI or not ev.node_ref:
                continue
            score = float(ev.payload.get("anomaly_score", 0.0))
            persistence = float(ev.payload.get("persistence", 0.0))
            if score >= 3.0 and persistence >= 0.10:
                strength = score * (0.5 + 0.5 * persistence)
                family = str(ev.payload.get("metric_family", ""))
                if not family:
                    continue
                by_family = profile_by_node_family.setdefault(ev.node_ref, {})
                by_family[family] = by_family.get(family, 0.0) + strength

        observed_profile_nodes = {
            node for node, families in profile_by_node_family.items()
            if families
        }
        profile_strength = {}
        if observed_profile_nodes:
            families = {
                family for values in profile_by_node_family.values()
                for family in values
            }
            for node in bb.tacg.topology.elements:
                reach = set(bb.tacg.topology.downstream(node)) | {node}
                specificity = (
                    len(reach & observed_profile_nodes) / len(reach)
                    if reach else 0.0
                )
                best = 0.0
                for family in families:
                    own = profile_by_node_family.get(node, {}).get(family, 0.0)
                    if own < 3.0:
                        continue
                    downstream = sum(
                        profile_by_node_family.get(descendant, {}).get(
                            family, 0.0
                        )
                        for descendant in reach
                        if descendant != node
                    )
                    best = max(
                        best,
                        (1.5 * own + downstream) * math.sqrt(specificity),
                    )
                if best > 0.0:
                    profile_strength[node] = best
        profile_seeds = sorted(
            profile_strength,
            key=lambda node: -profile_strength[node],
        )
        fusion_seeds = []
        if bb.observation_profile:
            fusion_seeds = [
                profile.node_ref
                for profile in bb.observation_profile.nodes
                if profile.role_hint == "candidate"
                and profile.fused_score >= 0.45
            ]
        tool_seeds = []
        if bb.diagnostic_tool_audit:
            tool_seeds = [
                candidate.node_ref
                for candidate in bb.diagnostic_tool_audit.candidates
                if candidate.root_score >= 0.35
            ]
        coverage_ranked = bb.tacg.candidate_roots()
        # merge: seeds first (earliest fault origin), then coverage order
        ordered, seen = [], set()
        for n in tool_seeds + profile_seeds + seeds + fusion_seeds + coverage_ranked:
            if n not in seen:
                ordered.append(n); seen.add(n)
        bb.log("DIAGNOSIS", self.name,
               "Ranked candidate roots (early-alarm seeds + causal coverage)",
               seeds=seeds[:5],
               profile_seeds=[
                   (node, round(profile_strength[node], 2))
                   for node in profile_seeds[:5]
               ],
               fusion_seeds=[
                   (
                       profile.node_ref,
                       profile.fused_score,
                       profile.first_seen,
                   )
                   for profile in (
                       bb.observation_profile.nodes[:5]
                       if bb.observation_profile else []
                   )
               ],
               tool_seeds=[
                   (
                       candidate.node_ref,
                       candidate.root_score,
                       candidate.fault_class,
                   )
                   for candidate in (
                       bb.diagnostic_tool_audit.candidates[:5]
                       if bb.diagnostic_tool_audit else []
                   )
               ],
               candidates=[(c, round(bb.tacg.coverage(c), 2)) for c in ordered[:5]])
        return ordered


class HypothesisGeneratorAgent:
    """Emits competing, evidence-grounded, falsifiable hypotheses.

    This legacy deterministic generator is retained as a fallback/test utility,
    but it no longer maps alarm or log signatures to fault classes. Runtime
    diagnosis is LLM-first, and this fallback only uses metric-family hints plus
    lexical KB evidence.
    """
    name = "hypothesis_generator"

    def __init__(self, kb=None):
        self.kb = kb

    def _anchor_fault_class(self, bb: Blackboard, node: str) -> str:
        profile_evidence = [
            ev for ev in bb.evidence.values()
            if ev.node_ref == node
            and ev.kind == EvidenceKind.KPI
            and ev.payload.get("metric_family")
        ]
        if profile_evidence:
            strongest = max(
                profile_evidence,
                key=lambda ev: (
                    float(ev.payload.get("anomaly_score", 0.0))
                    * (0.5 + 0.5 * float(ev.payload.get("persistence", 0.0)))
                ),
            )
            return str(strongest.payload["metric_family"])
        return "unknown_fault"

    def _kb_fault_class(self, bb: Blackboard, refs) -> str:
        if self.kb is None:
            return ""
        summaries = [e.summary for e in bb.evidence_for(refs)]
        ranked = self.kb.infer_fault_class(summaries, k=1)
        return ranked[0][0] if ranked and ranked[0][1] > 0 else ""

    def _infer_fault_class(self, bb: Blackboard, node: str, refs=None) -> str:
        anchored = self._anchor_fault_class(bb, node)
        kb_fc = self._kb_fault_class(bb, refs or [])
        if anchored != "unknown_fault":
            return anchored
        if kb_fc:
            bb.log("DIAGNOSIS", self.name,
                   f"fault-class for {node} inferred from KB evidence: {kb_fc}")
            return kb_fc
        return "unknown_fault"

    def generate(self, bb: Blackboard, candidates: List[str], top_n: int = 3) -> None:
        total = len(bb.tacg.symptom_nodes())
        generated = 0
        existing_roots = {h.root_node for h in bb.hypotheses.values()}
        for node in candidates[:top_n]:
            if node in existing_roots:
                continue
            explained = bb.tacg.explained_symptoms(node)
            refs = [e.id for e in bb.evidence.values()
                    if e.node_ref in explained or e.node_ref == node]
            domains = sorted({e.domain for e in bb.evidence_for(refs)
                              if e.domain != Domain.UNKNOWN}, key=lambda d: d.value)
            fc = self._infer_fault_class(bb, node, refs)
            fault_classes = [fc]
            for fault_class in fault_classes:
                h = Hypothesis(
                    root_node=node,
                    fault_class=fault_class,
                    statement=(
                        f"{fault_class} at {node} explains "
                        f"{len(explained)}/{total} symptoms"
                    ),
                    source_agent=self.name,
                    evidence_refs=refs,
                    falsification_test=(
                        f"Re-query alarms/KPIs at {node}; if no root-level "
                        f"{fault_class} fault signal present, reject."
                    ),
                    domains_supporting=domains,
                )
                bb.add_hypothesis(h)
                existing_roots.add(node)
                generated += 1
        bb.log("DIAGNOSIS", self.name,
               f"Generated {generated} competing hypotheses")


class ProsecutorAgent:
    name = "prosecutor"

    def argue(self, bb: Blackboard, h: Hypothesis) -> Argument:
        ev = bb.evidence_for(h.evidence_refs)
        alarms = [e for e in ev if e.kind == EvidenceKind.ALARM]
        t_root = min((e.payload.get("t", 999) for e in alarms
                      if e.node_ref == h.root_node), default=None)
        text = (f"{h.root_node}: {len(ev)} corroborating evidence items across "
                f"{len(h.domains_supporting)} domains. Root alarm onset "
                f"t={t_root}s precedes downstream symptoms (temporal precedence).")
        arg = Argument(h.id, "prosecute", text, self.name, h.evidence_refs)
        bb.add_argument(arg)
        return arg


class DefenderAgent:
    """Skeptic: seeks contradictions and weak grounding (raises rebuttals)."""
    name = "defender"

    def argue(self, bb: Blackboard, h: Hypothesis) -> Argument:
        ev = bb.evidence_for(h.evidence_refs)
        rebuttals = []
        # contradiction 1: no root-level alarm on the claimed root node
        has_root_alarm = any(e.node_ref == h.root_node and e.kind == EvidenceKind.ALARM
                             for e in ev)
        root_profiles = [
            e for e in ev
            if e.node_ref == h.root_node
            and e.kind == EvidenceKind.KPI
            and float(e.payload.get("anomaly_score", 0.0)) >= 3.0
            and float(e.payload.get("persistence", 0.0)) >= 0.10
        ]
        if not has_root_alarm and not root_profiles:
            rebuttals.append(
                f"No direct alarm or persistent metric shift on root "
                f"{h.root_node}."
            )
        # contradiction 2: only one telemetry modality (alarm/KPI/log).
        # Network domains (RAN/CORE/...) are not independent data sources.
        persistent_profile = any(
            float(e.payload.get("persistence", 0.0)) >= 0.25
            for e in root_profiles
        )
        if len(_modalities(ev)) < 2 and not persistent_profile:
            rebuttals.append(
                "Support comes from a single telemetry modality "
                "(weak cross-validation)."
            )
        # contradiction 3: low causal coverage
        if bb.tacg.coverage(h.root_node) < 0.5:
            rebuttals.append("Explains less than half of observed symptoms.")
        h.rebuttals = rebuttals
        text = " ".join(rebuttals) if rebuttals else f"No strong contradiction for {h.root_node}."
        arg = Argument(h.id, "defend", text, self.name, [])
        bb.add_argument(arg)
        return arg


class VerifierAgent:
    """LLM-bounded Grounded Verification Layer (GVL).

    The LLM judges whether a hypothesis is supported by supplied evidence. Code
    remains the boundary: it validates schema, node/evidence IDs, clamps scores,
    requires cited direct root telemetry for verified=True, and fails closed.
    """
    name = "verifier"

    def __init__(
        self,
        backend: Optional[LLMBackend] = None,
        strict: bool = False,
    ):
        self.backend = backend
        self.strict = bool(strict)

    @staticmethod
    def _json_object(raw: str) -> Dict[str, Any]:
        text = (raw or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(
                lines[1:-1] if lines and lines[-1].strip() == "```"
                else lines[1:]
            )
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            return {}
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _clamp(value: Any, default: float = 0.0) -> float:
        try:
            return round(max(0.0, min(1.0, float(value))), 4)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _clean_list(value: Any, limit: int = 8) -> List[str]:
        if not isinstance(value, list):
            return []
        out: List[str] = []
        for item in value:
            text = str(item).strip()
            if text and text not in out:
                out.append(text[:240])
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _profile_based(bb: Blackboard, h: Hypothesis, inc: Incident) -> bool:
        if inc.meta.get("profile_verification"):
            return True
        root_evidence = [
            ev for ev in bb.evidence_for(h.evidence_refs)
            if ev.node_ref == h.root_node
        ]
        has_metric_profile = any(
            ev.node_ref == h.root_node
            and ev.kind == EvidenceKind.KPI
            and (
                ev.payload.get("metric_family")
                or float(ev.payload.get("anomaly_score", 0.0)) > 0.0
            )
            for ev in root_evidence
        )
        has_direct_alarm_or_log = any(
            ev.kind in {EvidenceKind.ALARM, EvidenceKind.LOG}
            for ev in root_evidence
        )
        return has_metric_profile and not has_direct_alarm_or_log

    @staticmethod
    def _context(bb: Blackboard, h: Hypothesis, inc: Incident) -> str:
        evidence_rows = []
        for ev in bb.evidence.values():
            evidence_rows.append({
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary[:220],
                "strength": ev.strength,
                "severity": ev.payload.get("severity", ""),
                "t": ev.payload.get("t"),
                "metric_family": ev.payload.get("metric_family", ""),
                "anomaly_score": ev.payload.get("anomaly_score", 0.0),
                "persistence": ev.payload.get("persistence", 0.0),
            })
        evidence_rows.sort(
            key=lambda row: (
                0 if row["id"] in set(h.evidence_refs) else 1,
                0 if row["node"] == h.root_node else 1,
                row["t"] if row["t"] is not None else 10**9,
            )
        )
        topology_edges = []
        downstream_nodes: List[str] = []
        symptom_nodes: List[str] = []
        if bb.tacg:
            downstream_nodes = bb.tacg.topology.downstream(h.root_node)[:20]
            symptom_nodes = list(bb.tacg.symptom_nodes())
            for parent, children in bb.tacg.topology.children.items():
                for child in children:
                    topology_edges.append({"parent": parent, "child": child})
        profile_rows = []
        if bb.observation_profile:
            for node in bb.observation_profile.nodes[:16]:
                profile_rows.append({
                    "node": node.node_ref,
                    "role_hint": node.role_hint,
                    "fused_score": node.fused_score,
                    "first_seen": node.first_seen,
                    "last_seen": node.last_seen,
                    "modalities": node.modality_counts,
                    "metric_family": node.dominant_metric_family,
                    "downstream_support": node.downstream_support,
                    "evidence_refs": node.evidence_refs[:8],
                })
        return json.dumps(
            {
                "incident_id": inc.incident_id,
                "hypothesis": {
                    "id": h.id,
                    "root_node": h.root_node,
                    "fault_class": h.fault_class,
                    "statement": h.statement,
                    "falsification_test": h.falsification_test,
                    "evidence_refs": h.evidence_refs[:20],
                },
                "valid_nodes": (
                    list(bb.tacg.topology.elements.keys()) if bb.tacg else []
                ),
                "symptom_nodes": symptom_nodes,
                "downstream_nodes": downstream_nodes,
                "topology_edges": topology_edges[:120],
                "evidence": evidence_rows[:60],
                "time_aligned_observation_profile": profile_rows,
                "profile_based": VerifierAgent._profile_based(bb, h, inc),
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _fail_closed(
        self,
        bb: Blackboard,
        h: Hypothesis,
        inc: Incident,
        reason: str,
        raise_on_error: bool = False,
    ) -> bool:
        h.verified = False
        h.uncertainty = 1.0
        h.missing_evidence = [reason]
        h.verification_details = {
            "llm_based": True,
            "profile_based": self._profile_based(bb, h, inc),
            "root_signal_present": False,
            "fault_class_supported": False,
            "automation_eligible": False,
            "propagation_consistency": 0.0,
            "temporal_consistency": 0.0,
            "verification_basis": reason,
            "evidence_refs": [],
        }
        bb.log("GROUNDED_ARBITRATION", self.name, f"LLM verification rejected: {reason}")
        if raise_on_error or self.strict:
            raise LLMRequestError(f"LLM verification failed: {reason}")
        return False

    def _validate(
        self,
        obj: Dict[str, Any],
        bb: Blackboard,
        h: Hypothesis,
        inc: Incident,
    ) -> bool:
        if not obj:
            return self._fail_closed(bb, h, inc, "invalid or empty verifier JSON")

        valid_refs = [
            str(ref) for ref in obj.get("evidence_refs", [])
            if isinstance(ref, str) and ref in bb.evidence
        ]
        direct_root_refs = [
            ref for ref in valid_refs
            if bb.evidence[ref].node_ref == h.root_node
            and bb.evidence[ref].kind in (
                EvidenceKind.ALARM, EvidenceKind.KPI, EvidenceKind.LOG
            )
        ]
        direct_root_alarm_log_refs = [
            ref for ref in direct_root_refs
            if bb.evidence[ref].kind in (EvidenceKind.ALARM, EvidenceKind.LOG)
        ]

        missing = self._clean_list(obj.get("missing_evidence"))
        verified = bool(obj.get("verified", False))
        root_signal_present = bool(obj.get("root_signal_present", False))
        fault_class_supported = bool(obj.get("fault_class_supported", False))
        propagation_consistency = self._clamp(
            obj.get("propagation_consistency"), 0.0
        )
        temporal_consistency = self._clamp(obj.get("temporal_consistency"), 0.0)
        uncertainty = self._clamp(obj.get("uncertainty"), 1.0)
        guardrail_notes = []

        if verified and not valid_refs:
            verified = False
            uncertainty = max(uncertainty, 0.9)
            guardrail_notes.append("verifier did not cite any valid evidence IDs")
        if verified and not direct_root_refs:
            verified = False
            uncertainty = max(uncertainty, 0.9)
            guardrail_notes.append(
                f"verified=True requires cited direct telemetry on {h.root_node}"
            )
        if verified and not root_signal_present:
            verified = False
            uncertainty = max(uncertainty, 0.8)
            guardrail_notes.append("verifier did not assert a direct root signal")
        if root_signal_present and not direct_root_refs:
            root_signal_present = False
        if verified and temporal_consistency < 0.5:
            verified = False
            uncertainty = max(uncertainty, 0.75)
            guardrail_notes.append("temporal consistency is too weak")

        for note in guardrail_notes:
            if note not in missing:
                missing.append(note)
        if not verified and not missing:
            missing.append("LLM verifier found insufficient grounded evidence")

        automation_eligible = (
            bool(obj.get("automation_eligible", False))
            and verified
            and bool(direct_root_alarm_log_refs)
        )
        profile_based = self._profile_based(bb, h, inc)

        h.verified = verified
        h.uncertainty = round(uncertainty, 4)
        h.missing_evidence = missing[:8]
        h.verification_details = {
            "llm_based": True,
            "profile_based": profile_based,
            "automation_eligible": automation_eligible,
            "root_signal_present": root_signal_present,
            "fault_class_supported": fault_class_supported,
            "propagation_consistency": propagation_consistency,
            "temporal_consistency": temporal_consistency,
            "evidence_refs": valid_refs[:12],
            "root_direct_evidence_refs": direct_root_refs[:12],
            "verification_basis": str(
                obj.get("verification_basis", "")
            ).strip()[:700],
            "guardrail_notes": guardrail_notes,
        }

        if verified:
            for ref in direct_root_refs:
                bb.evidence[ref].strength = "verified"
        bb.log(
            "GROUNDED_ARBITRATION",
            self.name,
            (
                f"LLM-verified hypothesis {h.root_node}: {verified} "
                f"(root_signal={root_signal_present}, "
                f"propagation={propagation_consistency:.2f}, "
                f"uncertainty={h.uncertainty:.2f})"
            ),
            evidence_refs=valid_refs[:12],
            guardrail_notes=guardrail_notes,
        )
        return verified

    def verify(self, bb: Blackboard, h: Hypothesis, inc: Incident) -> bool:
        if self.backend is None:
            raise LLMConfigurationError("VerifierAgent requires an LLM backend")
        try:
            raw = self.backend.complete(
                LLM_VERIFICATION_SYSTEM_PROMPT,
                self._context(bb, h, inc),
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            return self._fail_closed(
                bb,
                h,
                inc,
                f"LLM verifier request failed: {exc}",
                raise_on_error=self.strict,
            )
        return self._validate(self._json_object(raw), bb, h, inc)


class EvidenceAcquisitionAgent:
    """Turns an inconclusive verdict into concrete, ranked observation requests.

    This closes the loop on incomplete exploration: the system identifies which
    alarm/log/KPI query would most reduce uncertainty rather than repeatedly
    debating the same snapshot.
    """
    name = "evidence_acquisition"

    @staticmethod
    def _ancestors(bb: Blackboard, node: str) -> List[str]:
        out, queue, seen = [], list(bb.tacg.topology.upstream(node)), set()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            out.append(current)
            queue.extend(bb.tacg.topology.upstream(current))
        return out

    def request(self, bb: Blackboard, limit: int = 16) -> List[InformationRequest]:
        created = []
        ranked = bb.ranked_hypotheses()[:5]
        if not ranked and bb.tacg is not None:
            # Zero-signal incidents (for example an isolated leaf whose alarm
            # and log were both lost) provide no candidate to target. Query the
            # whole incident-scoped topology rather than silently returning no
            # next action.
            for priority, node in enumerate(bb.tacg.topology.elements, 1):
                request = InformationRequest(
                    node_ref=node,
                    evidence_kinds=[
                        EvidenceKind.ALARM, EvidenceKind.LOG, EvidenceKind.KPI
                    ],
                    rationale=(
                        "No symptoms survived ingestion; query this node to "
                        "reconstruct the incident boundary."
                    ),
                    expected_information_gain=1.0,
                    priority=priority,
                )
                bb.add_information_request(request)
                created.append(request)
            bb.log(
                "EVIDENCE",
                self.name,
                f"Generated {len(created)} exhaustive requests for a "
                "zero-signal incident",
            )
            return bb.information_requests

        for rank, h in enumerate(ranked, 1):
            kinds = [EvidenceKind.ALARM, EvidenceKind.LOG]
            rationale = (
                f"Verify {h.fault_class} at {h.root_node}; missing: "
                + (", ".join(h.missing_evidence) or "decisive direct evidence")
            )
            request = InformationRequest(
                node_ref=h.root_node,
                evidence_kinds=kinds,
                rationale=rationale,
                expected_information_gain=round(
                    min(1.0, h.uncertainty * (1.0 / rank + 0.35)), 3
                ),
                priority=rank,
                hypothesis_id=h.id,
            )
            bb.add_information_request(request)
            created.append(request)

            # Symptom-as-cause guard: query upstream dependencies that could
            # explain the candidate but currently lack direct root evidence.
            for ancestor in self._ancestors(bb, h.root_node)[:2]:
                ancestor_request = InformationRequest(
                    node_ref=ancestor,
                    evidence_kinds=[
                        EvidenceKind.ALARM, EvidenceKind.LOG, EvidenceKind.KPI
                    ],
                    rationale=(
                        f"Rule out upstream cause of symptoms attributed to "
                        f"{h.root_node}"
                    ),
                    expected_information_gain=round(
                        min(1.0, 0.45 + 0.4 * h.uncertainty), 3
                    ),
                    priority=min(rank + 1, 5),
                    hypothesis_id=h.id,
                )
                bb.add_information_request(ancestor_request)
                created.append(ancestor_request)
                if len(created) >= limit:
                    break
            if len(created) >= limit:
                break

        # Exploration frontier: hypotheses are generated from only top_n
        # candidates, so query additional topology-plausible roots to avoid
        # confirmation bias around the current shortlist.
        if bb.tacg is not None and len(bb.information_requests) < limit:
            for rank, node in enumerate(bb.tacg.candidate_roots(), 1):
                if len(bb.information_requests) >= limit:
                    break
                request = InformationRequest(
                    node_ref=node,
                    evidence_kinds=[EvidenceKind.ALARM, EvidenceKind.LOG],
                    rationale=(
                        "Explore a topology-plausible root outside the current "
                        "hypothesis shortlist."
                    ),
                    expected_information_gain=round(
                        0.4 + 0.5 * bb.tacg.coverage(node), 3
                    ),
                    priority=min(rank + 2, 9),
                )
                bb.add_information_request(request)

        bb.information_requests.sort(
            key=lambda r: (-r.expected_information_gain, r.priority)
        )
        bb.log(
            "EVIDENCE",
            self.name,
            f"Generated {len(bb.information_requests)} active evidence requests "
            "to reduce diagnostic uncertainty",
        )
        return bb.information_requests
