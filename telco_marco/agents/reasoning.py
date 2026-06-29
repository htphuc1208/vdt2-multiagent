"""Reasoning agents: causal analysis, hypothesis generation, debate, verification."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Set

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (Argument, Domain, Evidence, EvidenceKind,
                                      Hypothesis, InformationRequest)
from telco_marco.data.generator import FAULT_PROFILES, Incident


# crude mapping from root alarm signatures -> fault class (domain knowledge)
FAULT_CLASS_BY_ALARM = {
    "LinkDown": "transport_link_failure",
    "RemoteNodeUnreachable": "transport_link_failure",
    "CellDown": "cell_outage",
    "NFOverload": "core_nf_overload",
    "RegistrationFailure": "core_nf_overload",
    "HighPRBUtilization": "prb_congestion",
    # new fault classes
    "LossOfSignal": "fibre_cut",
    "RemoteLinkDown": "fibre_cut",
    "PowerFailure": "power_outage",
    "NodeUnreachable": "power_outage",
    "ConfigMismatch": "config_error",
    "S1NGSetupFailure": "s1_ng_signalling_failure",
    "CellBarred": "s1_ng_signalling_failure",
    "DNSResolutionFailure": "dns_resolution_failure",
    "ServiceUnreachable": "dns_resolution_failure",
}

ROOT_SIGNATURE_BY_FAULT = {
    fault_class: profile["root_alarm"][0]
    for fault_class, profile in FAULT_PROFILES.items()
}

ROOT_LOG_SIGNATURE_BY_FAULT = {
    fault_class: profile["root_log"]
    for fault_class, profile in FAULT_PROFILES.items()
}

DOWNSTREAM_SIGNATURE_BY_FAULT = {
    fault_class: profile["down_alarm"][0]
    for fault_class, profile in FAULT_PROFILES.items()
}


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

    Fault-class inference is *hybrid*, not purely hard-coded:
      1. Fast path: the alarm-signature anchor on the candidate node.
      2. Generalization: KnowledgeBase.infer_fault_class scores the observed
         evidence against SOP/ticket text, covering signatures not in the lookup.
      3. Cross-check: if a KB store is available and the two disagree, the
         anchored class wins but the KB suggestion is logged for auditability.
    """
    name = "hypothesis_generator"

    def __init__(self, kb=None):
        self.kb = kb

    def _anchor_fault_class(self, bb: Blackboard, node: str) -> str:
        for ev in bb.evidence.values():
            if ev.node_ref == node and ev.kind == EvidenceKind.ALARM:
                fc = FAULT_CLASS_BY_ALARM.get(ev.payload.get("type", ""))
                if fc:
                    return fc
        # Alarm loss can leave a highly characteristic root ERROR log. Match it
        # against fault profiles before falling back to lexical KB retrieval.
        best_fc, best_score = "", 0.0
        for ev in bb.evidence.values():
            if (
                ev.node_ref == node and ev.kind == EvidenceKind.LOG
                and ev.payload.get("severity") == "ERROR"
            ):
                template = ev.payload.get("template", "")
                for fc, signature in ROOT_LOG_SIGNATURE_BY_FAULT.items():
                    score = _text_similarity(template, signature)
                    if score > best_score:
                        best_fc, best_score = fc, score
        if best_score >= 0.35:
            return best_fc
        # Generic profile branch: infer the root-cause indicator from the
        # strongest persistent metric shift on the candidate itself.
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
            if kb_fc and kb_fc != anchored:
                bb.log("DIAGNOSIS", self.name,
                       f"fault-class cross-check on {node}: anchor={anchored}, "
                       f"KB-evidence={kb_fc} (using anchor)")
            return anchored
        # anchor failed (e.g. unknown alarm signature) -> fall back to KB inference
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
    """Grounded Verification Layer (GVL).

    Verification is fault-class aware: a generic critical/major alarm is not
    enough. The candidate must own the expected root signature, be supported by
    independent telemetry modalities, and exhibit a causally consistent
    downstream propagation pattern. Missing observations become explicit
    uncertainty instead of being silently interpreted as negative evidence.
    """
    name = "verifier"

    def _verify_profile(
        self,
        bb: Blackboard,
        h: Hypothesis,
        inc: Incident,
    ) -> bool:
        root_points = [
            point for point in inc.kpis
            if point.ne_id == h.root_node and point.anomaly_score > 0.0
        ]
        if not root_points:
            h.verified = False
            h.uncertainty = 1.0
            h.missing_evidence = [
                f"persistent pre/post metric shift on {h.root_node}"
            ]
            h.verification_details = {
                "profile_based": True,
                "root_profile_present": False,
                "propagation_consistency": 0.0,
                "temporal_consistency": 0.0,
            }
            return False

        strongest = max(
            root_points,
            key=lambda point: (
                point.anomaly_score * (0.5 + 0.5 * point.persistence)
            ),
        )
        root_signal = (
            strongest.anomaly_score >= 3.0
            and strongest.persistence >= 0.10
        )
        family_match = (
            h.fault_class == strongest.metric_family
            or h.fault_class == "unknown_fault"
        )
        corroborated = (
            strongest.persistence >= 0.25
            or sum(
                point.anomaly_score >= 3.0
                and point.persistence >= 0.10
                for point in root_points
            ) >= 2
        )

        descendants = set(bb.tacg.topology.downstream(h.root_node))
        symptomatic_descendants = bb.tacg.symptom_nodes() & descendants
        descendant_points = [
            point for point in inc.kpis
            if point.ne_id in symptomatic_descendants
            and point.anomaly_score >= 3.0
            and point.persistence >= 0.10
        ]
        temporally_consistent = [
            point for point in descendant_points if point.t >= strongest.t
        ]
        if not descendants or not symptomatic_descendants:
            propagation_consistency = 1.0
        else:
            propagated_nodes = {
                point.ne_id for point in temporally_consistent
            }
            propagation_consistency = (
                len(propagated_nodes) / len(symptomatic_descendants)
            )
        temporal_consistency = (
            1.0
            if not descendant_points
            or all(point.t >= strongest.t for point in descendant_points)
            else 0.0
        )
        propagation_ok = (
            not descendants
            or propagation_consistency > 0.0
            or bb.tacg.coverage(h.root_node) < 0.25
        )
        verified = bool(
            root_signal
            and family_match
            and corroborated
            and propagation_ok
            and temporal_consistency == 1.0
        )
        h.verified = verified

        anomaly_certainty = min(
            1.0,
            math.log1p(max(0.0, strongest.anomaly_score))
            / math.log1p(20.0),
        )
        certainty = (
            0.45 * anomaly_certainty
            + 0.25 * min(1.0, strongest.persistence)
            + 0.15 * float(family_match)
            + 0.15 * min(1.0, propagation_consistency)
        )
        h.uncertainty = round(max(0.0, 1.0 - certainty), 4)
        missing = []
        if not root_signal:
            missing.append("a sufficiently strong persistent root metric shift")
        if not family_match:
            missing.append("fault-family agreement with the strongest root metric")
        if not corroborated:
            missing.append("persistent samples or a second root metric channel")
        if not propagation_ok:
            missing.append("topology-consistent downstream impact")
        if temporal_consistency == 0.0:
            missing.append("root-before-effect profile onset")
        h.missing_evidence = missing
        h.verification_details = {
            "profile_based": True,
            "automation_eligible": any(
                evidence.node_ref == h.root_node
                and evidence.kind in (EvidenceKind.ALARM, EvidenceKind.LOG)
                for evidence in bb.evidence_for(h.evidence_refs)
            ),
            "root_profile_present": root_signal,
            "root_metric": strongest.kpi,
            "root_metric_family": strongest.metric_family,
            "root_anomaly_score": round(strongest.anomaly_score, 3),
            "root_persistence": round(strongest.persistence, 3),
            "family_match": family_match,
            "propagation_consistency": round(propagation_consistency, 3),
            "temporal_consistency": round(temporal_consistency, 3),
        }
        if verified:
            for evidence in bb.evidence_for(h.evidence_refs):
                if (
                    evidence.node_ref == h.root_node
                    and evidence.kind == EvidenceKind.KPI
                ):
                    evidence.strength = "verified"
        bb.log(
            "GROUNDED_ARBITRATION",
            self.name,
            f"Profile-verified {h.root_node}: {verified} "
            f"(metric={strongest.kpi}, score={strongest.anomaly_score:.2f}, "
            f"persistence={strongest.persistence:.2f}, "
            f"uncertainty={h.uncertainty:.2f})",
        )
        return verified

    def verify(self, bb: Blackboard, h: Hypothesis, inc: Incident) -> bool:
        if (
            inc.meta.get("profile_verification")
            and ROOT_SIGNATURE_BY_FAULT.get(h.fault_class) is None
        ):
            return self._verify_profile(bb, h, inc)
        # Executable falsification: re-query raw incident data for the expected
        # fault-class-specific root signal on the claimed root node.
        root_alarms = [a for a in inc.alarms if a.ne_id == h.root_node]
        expected_root = ROOT_SIGNATURE_BY_FAULT.get(h.fault_class)
        expected_root_log = ROOT_LOG_SIGNATURE_BY_FAULT.get(h.fault_class, "")
        matching_root = [
            a for a in root_alarms
            if a.alarm_type == expected_root
            and a.severity in ("critical", "major")
        ]
        root_logs = [
            log for log in inc.logs
            if log.ne_id == h.root_node and log.severity == "ERROR"
        ]
        root_log_similarity = max(
            (_text_similarity(log.template, expected_root_log) for log in root_logs),
            default=0.0,
        )
        matching_root_logs = [
            log for log in root_logs
            if _text_similarity(log.template, expected_root_log) >= 0.45
        ]
        root_alarm_signal = bool(matching_root)
        root_log_signal = bool(matching_root_logs)
        root_signal = root_alarm_signal or root_log_signal

        ev = bb.evidence_for(h.evidence_refs)
        modalities = _modalities(ev)

        # Counterfactual propagation check: if H were the cause, descendants
        # should exhibit the fault profile's expected effect after the root.
        descendants = set(bb.tacg.topology.downstream(h.root_node))
        strong_direct_root = root_alarm_signal or root_log_similarity >= 0.75
        # A leaf fault has no downstream source to corroborate against. An exact
        # direct root signature is sufficient in that special case.
        corroborated = (
            len(modalities) >= 2
            or (not descendants and strong_direct_root)
        )
        expected_down = DOWNSTREAM_SIGNATURE_BY_FAULT.get(h.fault_class)
        downstream_alarms = [
            a for a in inc.alarms
            if a.ne_id in descendants and a.alarm_type == expected_down
        ]
        if not descendants:
            propagation_consistency = 1.0
        elif downstream_alarms:
            matching_descendants = {a.ne_id for a in downstream_alarms}
            symptomatic_descendants = bb.tacg.symptom_nodes() & descendants
            propagation_consistency = (
                len(matching_descendants) / len(symptomatic_descendants)
                if symptomatic_descendants else 1.0
            )
        else:
            propagation_consistency = 0.0

        root_t = min(
            [a.t for a in matching_root] + [log.t for log in matching_root_logs],
            default=None,
        )
        downstream_t = min((a.t for a in downstream_alarms), default=None)
        temporal_consistency = (
            1.0 if root_t is not None
            and (downstream_t is None or root_t <= downstream_t)
            else 0.0
        )

        propagation_ok = (
            not descendants
            or propagation_consistency > 0.0
            or bb.tacg.coverage(h.root_node) < 0.25
        )
        verified = bool(
            root_signal and corroborated and propagation_ok
            and temporal_consistency == 1.0
        )
        h.verified = verified

        missing = []
        if not root_signal:
            missing.append(
                f"expected root alarm '{expected_root or 'known signature'}' "
                f"or matching ERROR log on {h.root_node}"
            )
        if not corroborated:
            missing.append("a second independent telemetry modality")
        if not propagation_ok:
            missing.append(
                f"downstream propagation signature '{expected_down}'"
            )
        if root_signal and temporal_consistency == 0.0:
            missing.append("root-before-effect temporal ordering")
        h.missing_evidence = missing

        # Explicit uncertainty enables selective prediction / safe abstention.
        # Direct root evidence dominates, followed by cross-modal corroboration,
        # propagation consistency, and temporal ordering.
        certainty = (
            0.50 * float(root_signal)
            + 0.20 * min(len(modalities), 2) / 2.0
            + 0.20 * min(propagation_consistency, 1.0)
            + 0.10 * temporal_consistency
        )
        h.uncertainty = round(max(0.0, min(1.0, 1.0 - certainty)), 4)
        h.verification_details = {
            "expected_root_signature": expected_root,
            "expected_root_log_signature": expected_root_log,
            "root_alarm_signature_present": root_alarm_signal,
            "root_log_signature_present": root_log_signal,
            "root_log_similarity": round(root_log_similarity, 3),
            "root_signature_present": root_signal,
            "modalities": sorted(m.value for m in modalities),
            "propagation_consistency": round(propagation_consistency, 3),
            "temporal_consistency": round(temporal_consistency, 3),
        }

        # promote verified evidence strength
        if verified:
            for e in ev:
                if e.node_ref == h.root_node:
                    e.strength = "verified"
        bb.log("GROUNDED_ARBITRATION", self.name,
               f"Verified hypothesis {h.root_node}: {verified} "
               f"(signature={root_signal}, modalities={len(modalities)}, "
               f"propagation={propagation_consistency:.2f}, "
               f"uncertainty={h.uncertainty:.2f})")
        return verified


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
            # explain the candidate but currently lack a direct root signature.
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
