"""Tool-assisted diagnostic workbench for TELCO-MARCO.

TAMO-style systems make LLM RCA stronger by exposing specialized tools rather
than raw telemetry alone. This module produces compact, auditable tool outputs:
root localization, SOP lexical matches, and propagation support. It does not
classify faults from signature tables; the LLM diagnosis/verifier own that
bounded reasoning step.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (DiagnosticToolAudit,
                                      DiagnosticToolCandidate, Evidence,
                                      EvidenceKind)
from telco_marco.data.knowledge import KnowledgeBase


class DiagnosticToolAgent:
    """Build a TAMO/FoA-facing diagnostic tool audit.

    The audit is intentionally advisory: downstream LLM agents and deterministic
    fallbacks may use it as a ranked tool signal, while GVL, EWAC, and
    diagnostic triage remain the authority for conclusive handoff.
    """

    name = "diagnostic_tool_agent"
    tool_names = [
        "root_localizer",
        "sop_matcher",
        "propagation_checker",
    ]

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    @staticmethod
    def _event_time(ev: Evidence) -> int:
        return int(ev.payload.get("t", 10**6))

    @staticmethod
    def _profile_strength(ev: Evidence) -> float:
        if ev.kind != EvidenceKind.KPI:
            return 0.0
        anomaly = max(0.0, float(ev.payload.get("anomaly_score", 0.0)))
        persistence = max(
            0.0,
            min(1.0, float(ev.payload.get("persistence", 0.0))),
        )
        if anomaly > 0.0:
            return anomaly * (0.5 + 0.5 * persistence)
        return min(10.0, 10.0 * abs(float(ev.payload.get("deviation", 0.0))))

    @staticmethod
    def _direct_signal(evidence: List[Evidence]) -> float:
        if any(
            ev.kind == EvidenceKind.ALARM
            and ev.payload.get("severity") in ("critical", "major")
            for ev in evidence
        ):
            return 1.0
        if any(
            ev.kind == EvidenceKind.LOG
            and ev.payload.get("severity") == "ERROR"
            for ev in evidence
        ):
            return 0.8
        if any(
            ev.kind == EvidenceKind.KPI
            and float(ev.payload.get("anomaly_score", 0.0)) >= 3.0
            and float(ev.payload.get("persistence", 0.0)) >= 0.10
            for ev in evidence
        ):
            return 0.6
        return 0.0

    def _fault_hint_from_metrics(self, evidence: List[Evidence]) -> Tuple[str, float, str]:
        kpis = [
            ev for ev in evidence
            if ev.kind == EvidenceKind.KPI and ev.payload.get("metric_family")
        ]
        if kpis:
            strongest = max(
                kpis,
                key=lambda ev: self._profile_strength(ev),
            )
            return (
                str(strongest.payload.get("metric_family")),
                min(0.8, 0.35 + self._profile_strength(strongest) / 20.0),
                "metric-family profile",
            )
        return "unknown_fault", 0.0, "no metric-family hint"

    def _sop_match(
        self, bb: Blackboard, candidate_text: str, fault_class: str,
    ) -> Tuple[str, float]:
        hits = self.kb.search_sops(candidate_text, fault_class=fault_class, k=1)
        self.kb.attach_last_audit(bb, self.name)
        sops = [(hit.score, hit.document) for hit in hits]
        if not sops and fault_class:
            hits = self.kb.search_sops(candidate_text, k=1)
            self.kb.attach_last_audit(bb, self.name)
            sops = [(hit.score, hit.document) for hit in hits]
        if not sops:
            return "", 0.0
        score, sop = sops[0]
        return sop.id, min(1.0, float(score))

    def run(self, bb: Blackboard, top_k: int = 8) -> DiagnosticToolAudit:
        if not bb.tacg:
            audit = DiagnosticToolAudit(tool_names=self.tool_names)
            bb.diagnostic_tool_audit = audit
            return audit

        profile_score: Dict[str, float] = {}
        profile_refs: Dict[str, List[str]] = {}
        if bb.observation_profile:
            for node in bb.observation_profile.nodes:
                profile_score[node.node_ref] = node.fused_score
                profile_refs[node.node_ref] = node.evidence_refs

        by_node: Dict[str, List[Evidence]] = {}
        for ev in bb.evidence.values():
            if ev.node_ref:
                by_node.setdefault(ev.node_ref, []).append(ev)

        evidence_times = [
            self._event_time(ev)
            for evs in by_node.values()
            for ev in evs
            if ev.kind in (EvidenceKind.ALARM, EvidenceKind.KPI, EvidenceKind.LOG)
        ]
        first_global = min(evidence_times) if evidence_times else 0
        candidate_nodes = set(bb.tacg.candidate_roots())
        candidate_nodes.update(by_node)
        candidate_nodes.update(profile_score)

        candidates: List[DiagnosticToolCandidate] = []
        for node in candidate_nodes:
            evidence = by_node.get(node, [])
            if not evidence and node not in profile_score:
                continue
            refs = []
            explained = bb.tacg.explained_symptoms(node)
            for ev in bb.evidence.values():
                if ev.node_ref == node or ev.node_ref in explained:
                    if ev.id not in refs:
                        refs.append(ev.id)
            for ref in profile_refs.get(node, []):
                if ref not in refs:
                    refs.append(ref)

            direct = self._direct_signal(evidence)
            first_node = min(
                (self._event_time(ev) for ev in evidence),
                default=10**6,
            )
            temporal = (
                max(0.0, 1.0 - 0.08 * max(0, first_node - first_global))
                if first_node < 10**6 else 0.0
            )
            coverage = bb.tacg.coverage(node)
            specificity = bb.tacg.specificity(node)
            profile = profile_score.get(node, 0.0)
            root_score = (
                0.30 * direct
                + 0.20 * profile
                + 0.20 * coverage
                + 0.15 * specificity
                + 0.15 * temporal
            )
            root_score = max(0.0, min(1.0, root_score))

            fault_hint, fault_score, fault_reason = self._fault_hint_from_metrics(
                evidence
            )
            fault_class = "unknown_fault"
            candidate_text = " ".join(ev.summary for ev in evidence[:8])
            sop_ref, sop_score = self._sop_match(bb, candidate_text, fault_hint)
            downstream_count = len(bb.tacg.topology.downstream(node))
            counterfactual_support = (
                0.45 * direct
                + 0.35 * coverage
                + 0.20 * (1.0 / math.sqrt(max(1, downstream_count)))
            )
            rationale = (
                f"root_localizer direct={direct:.2f}, profile={profile:.2f}, "
                f"coverage={coverage:.2f}, specificity={specificity:.2f}, "
                f"temporal={temporal:.2f}; fault_hint={fault_hint}:{fault_reason}; "
                f"sop_match={sop_ref or 'none'}"
            )
            candidates.append(
                DiagnosticToolCandidate(
                    node_ref=node,
                    root_score=round(root_score, 4),
                    fault_class=fault_class,
                    fault_score=round(fault_score, 4),
                    sop_ref=sop_ref or None,
                    sop_score=round(sop_score, 4),
                    causal_coverage=round(coverage, 4),
                    specificity=round(specificity, 4),
                    counterfactual_support=round(
                        max(0.0, min(1.0, counterfactual_support)),
                        4,
                    ),
                    evidence_refs=refs[:12],
                    rationale=rationale,
                )
            )

        candidates.sort(
            key=lambda item: (
                -item.root_score,
                -item.fault_score,
                -item.sop_score,
                item.node_ref,
            )
        )
        audit = DiagnosticToolAudit(
            candidates=candidates[:top_k],
            tool_names=self.tool_names,
        )
        bb.diagnostic_tool_audit = audit
        bb.log(
            "DIAGNOSIS",
            self.name,
            f"Diagnostic tool audit generated {len(audit.candidates)} candidates",
            top=[
                {
                    "node": candidate.node_ref,
                    "root_score": candidate.root_score,
                    "fault": candidate.fault_class,
                    "sop": candidate.sop_ref,
                }
                for candidate in audit.candidates[:5]
            ],
        )
        return audit
