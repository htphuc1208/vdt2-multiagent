"""Evidence-Weighted Adversarial Consensus (EWAC).

The Judge scores each hypothesis with:

  C(H) = w1*E + w2*S + w3*G + w4*P + w5*T + w6*K
         - w7*R - w8*(1-V) - w9*U

  E = evidence strength (verified > retrieved > asserted), normalized
  S = cross-source corroboration (independent telemetry modalities)
  G = causal consistency (TACG coverage of symptoms)
  P = historical prior (similarity to resolved tickets)
  T = temporal precedence
  K = counterfactual propagation consistency
  R = unrefuted rebuttal penalty
  V = LLM-bounded verification gate
  U = explicit uncertainty from missing/ambiguous observations
  D = direct root evidence (alarm/log telemetry or persistent metric shift)
  LA = validated LLM arbitration advice (optional, never bypasses gates)
  LC = validated LLM self-consistency support across multiple samples
       (optional, never bypasses gates)

Decision: accept top iff verified, U <= U_MAX, C_top >= TAU, and
(C_top - C_2nd) >= DELTA.
Otherwise iterate or escalate. This is evidence-weighted, not vote-counting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (EvidenceKind, Hypothesis,
                                      RootCauseComponent, RootCauseSet, Verdict)
from telco_marco.data.knowledge import KnowledgeBase


@dataclass
class EWACConfig:
    w_evidence: float = 0.30
    w_corroboration: float = 0.20
    w_causal: float = 0.35
    w_prior: float = 0.10
    w_precedence: float = 0.20
    w_counterfactual: float = 0.15
    w_rebuttal: float = 0.20
    w_verify: float = 0.35
    w_uncertainty: float = 0.25
    w_direct: float = 0.25
    w_llm_advice: float = 0.10
    w_llm_consistency: float = 0.08
    # Profile-EWAC weights for metric-only/public traces. Kept separate from
    # full EWAC because metric profiles are diagnostic but not conclusive
    # without independent alarm/log evidence.
    w_profile_direct: float = 0.50
    w_profile_causal_profile: float = 0.25
    w_profile_causal: float = 0.10
    w_profile_counterfactual: float = 0.05
    w_profile_precedence: float = 0.05
    w_profile_evidence: float = 0.10
    w_profile_rebuttal: float = 0.10
    w_profile_uncertainty: float = 0.15
    # Metric-only verification is a weak diagnostic penalty because the system
    # remains inconclusive without an independent alarm/log modality.
    w_profile_verify: float = 0.05
    score_normalizer: float = 1.55  # sum of positive full-model weights
    tau: float = 0.55          # acceptance threshold
    delta: float = 0.10        # margin over runner-up
    max_uncertainty: float = 0.35
    require_verification: bool = True
    require_uncertainty_gate: bool = True
    require_agent_chain_gate: bool = True
    min_agent_chain_support: float = 0.60
    min_agent_chain_participation: float = 0.50
    detect_multi_root: bool = True
    multi_root_tau: float = 0.50
    policy_path: Optional[str] = None
    calibrated_policy: Optional[Dict[str, Any]] = None
    policy_id: str = "default-ewac-u-v1"
    policy_source: str = "default_interpretable"
    policy_error: str = ""


class JudgeAgent:
    name = "judge"

    def __init__(self, kb: KnowledgeBase, cfg: EWACConfig = None):
        self.kb = kb
        self.cfg = cfg or EWACConfig()
        if self.cfg.policy_path or self.cfg.calibrated_policy:
            try:
                from telco_marco.ewac_policy import apply_policy_to_config
                apply_policy_to_config(
                    self.cfg,
                    self.cfg.calibrated_policy or self.cfg.policy_path,
                )
            except Exception as exc:
                self.cfg.policy_id = "default-ewac-u-v1"
                self.cfg.policy_source = "default_interpretable"
                self.cfg.policy_error = str(exc)

    def _precedence_score(self, bb, h, ev) -> float:
        """1.0 if the root owns the globally-earliest critical/major alarm,
        decaying for later onset; 0 if the root has no critical/major alarm."""
        from telco_marco.core.schemas import EvidenceKind
        crit_times = {}
        for e in bb.evidence.values():
            if e.kind == EvidenceKind.ALARM and e.payload.get("severity") in ("critical", "major"):
                t = e.payload.get("t", 10**6)
                crit_times.setdefault(e.node_ref, 10**6)
                crit_times[e.node_ref] = min(crit_times[e.node_ref], t)
        if not crit_times:
            profile_onsets = {}
            for evidence in bb.evidence.values():
                if evidence.kind != EvidenceKind.KPI or not evidence.node_ref:
                    continue
                score = float(evidence.payload.get("anomaly_score", 0.0))
                persistence = float(evidence.payload.get("persistence", 0.0))
                if score < 3.0 or persistence < 0.10:
                    continue
                onset = evidence.payload.get("t", 10**6)
                profile_onsets[evidence.node_ref] = min(
                    profile_onsets.get(evidence.node_ref, 10**6), onset
                )
            if not profile_onsets:
                return 0.0
            global_first = min(profile_onsets.values())
            root_t = profile_onsets.get(h.root_node)
            if root_t is None:
                return 0.0
            return max(0.0, 1.0 - 0.15 * (root_t - global_first))
        global_first = min(crit_times.values())
        root_t = crit_times.get(h.root_node)
        if root_t is None:
            return 0.0
        # earliest -> 1.0, each later step decays
        return max(0.0, 1.0 - 0.15 * (root_t - global_first))

    def _score(self, bb: Blackboard, h: Hypothesis) -> float:
        ev = bb.evidence_for(h.evidence_refs)
        # E: normalized mean evidence strength
        E = (sum(e.strength_score for e in ev) / len(ev)) if ev else 0.0
        # S: corroboration across independent telemetry modalities. Telecom
        # domains (RAN/CORE/...) are causal locations, not independent sources.
        modalities = {
            e.kind for e in ev
            if e.kind in (EvidenceKind.ALARM, EvidenceKind.KPI, EvidenceKind.LOG)
        }
        S = min(len(modalities), 3) / 3.0
        # G: causal consistency on TACG = coverage blended with parsimony
        #    (specificity). A root that explains symptoms tightly is preferred
        #    over an over-broad upstream node that merely topologically reaches them.
        cov = bb.tacg.coverage(h.root_node)
        spec = getattr(bb.tacg, "specificity", lambda r: 1.0)(h.root_node)
        G = 0.5 * cov + 0.5 * spec
        # P: historical prior from ticket retrieval
        query = h.statement + " " + " ".join(e.summary for e in ev[:6])
        hits = self.kb.search_tickets(query, fault_class=h.fault_class, k=1)
        self.kb.attach_last_audit(bb, self.name)
        tickets = [(hit.score, hit.document) for hit in hits]
        P = min(tickets[0][0], 1.0) if tickets else 0.0
        # T: temporal precedence - reward the node owning the EARLIEST
        #    critical/major alarm (the originating fault fires before its effects).
        T = self._precedence_score(bb, h, ev)
        # K: counterfactual consistency of the expected cause->effect pattern.
        K = float(h.verification_details.get("propagation_consistency", 0.0))
        # R: rebuttal penalty (fraction of max 3 rebuttals)
        R = min(len(h.rebuttals), 3) / 3.0
        # V: verification gate - unverified hypotheses are strongly penalized
        #    (a root cause must have a confirmed root-level fault signal)
        V = 1.0 if h.verified else 0.0
        U = max(0.0, min(1.0, h.uncertainty))
        LA = 0.0
        if bb.llm_arbitration_advice:
            for advice in bb.llm_arbitration_advice.rankings:
                if advice.hypothesis_id == h.id:
                    rank_bonus = 1.0 / max(1, advice.rank)
                    LA = max(
                        0.0,
                        min(1.0, 0.7 * advice.confidence + 0.3 * rank_bonus),
                    )
                    break
        LC = 0.0
        if getattr(bb, "llm_self_consistency", None):
            for branch in bb.llm_self_consistency.branches:
                if (
                    branch.root_node == h.root_node
                    and branch.fault_class == h.fault_class
                ):
                    LC = max(
                        0.0,
                        min(
                            1.0,
                            0.65 * branch.sample_support_rate
                            + 0.35 * branch.mean_confidence,
                        ),
                    )
                    break
        direct_alarm_or_log = any(
            evidence.node_ref == h.root_node
            and (
                (
                    evidence.kind == EvidenceKind.ALARM
                    and evidence.payload.get("severity") in ("critical", "major")
                )
                or (
                    evidence.kind == EvidenceKind.LOG
                    and evidence.payload.get("severity") == "ERROR"
                )
            )
            for evidence in ev
        )
        profile_direct = 0.0
        profile_strength = 0.0
        global_profile_strength = 0.0
        profile_by_node_family: Dict[str, Dict[str, float]] = {}
        for evidence in bb.evidence.values():
            if evidence.kind != EvidenceKind.KPI:
                continue
            score = max(
                0.0, float(evidence.payload.get("anomaly_score", 0.0))
            )
            persistence = max(
                0.0, min(1.0, float(evidence.payload.get("persistence", 0.0)))
            )
            strength = score * (0.5 + 0.5 * persistence)
            global_profile_strength = max(global_profile_strength, strength)
            family = str(evidence.payload.get("metric_family", ""))
            if evidence.node_ref and family:
                by_family = profile_by_node_family.setdefault(
                    evidence.node_ref, {}
                )
                by_family[family] = by_family.get(family, 0.0) + strength
            if evidence.node_ref == h.root_node:
                profile_strength = max(profile_strength, strength)
        for evidence in ev:
            if evidence.node_ref != h.root_node or evidence.kind != EvidenceKind.KPI:
                continue
            anomaly_score = max(
                0.0, float(evidence.payload.get("anomaly_score", 0.0))
            )
            persistence = max(
                0.0, min(1.0, float(evidence.payload.get("persistence", 0.0)))
            )
            if anomaly_score > 0.0:
                magnitude = min(
                    1.0,
                    math.log1p(anomaly_score) / math.log1p(20.0),
                )
                profile_direct = max(
                    profile_direct,
                    magnitude * (0.5 + 0.5 * persistence),
                )
        D = max(float(direct_alarm_or_log), profile_direct)
        profile_based = bool(
            h.verification_details.get("profile_based")
        )
        causal_profile = 0.0
        if profile_based and global_profile_strength > 0.0:
            # Preserve relative anomaly magnitude instead of saturating every
            # large z-score to one. This is the profile analogue of direct
            # signature specificity: the strongest persistent shift should not
            # lose to a broad downstream node merely due to topology coverage.
            D = min(1.0, profile_strength / global_profile_strength)
            # Metric-only traces often show the largest shift on a downstream
            # service rather than the injected dependency. Reward a candidate
            # when its own root metric plus reachable downstream metrics of the
            # same family form the strongest topology-consistent explanation.
            # The root metric receives a small bonus so a broad upstream node
            # cannot win on downstream blast radius alone.
            profile_family = (
                h.fault_class
                if h.fault_class and h.fault_class != "unknown_fault"
                else str(h.verification_details.get("root_metric_family", ""))
            )

            def causal_support(node: str) -> float:
                if not profile_family:
                    return 0.0
                reach = {node}
                if bb.tacg and bb.tacg.topology:
                    reach |= set(bb.tacg.topology.downstream(node))
                own = profile_by_node_family.get(node, {}).get(
                    profile_family, 0.0
                )
                # Do not let a broad upstream service win solely by collecting
                # downstream symptoms; a candidate must own a minimum root-level
                # shift in the same metric family.
                if own < 3.0:
                    return 0.0
                downstream = sum(
                    profile_by_node_family.get(descendant, {}).get(
                        profile_family, 0.0
                    )
                    for descendant in reach
                    if descendant != node
                )
                observed = {
                    node_id for node_id, families
                    in profile_by_node_family.items()
                    if families
                }
                specificity = (
                    len(reach & observed) / len(reach)
                    if reach else 0.0
                )
                return (1.5 * own + downstream) * math.sqrt(specificity)

            if profile_family and bb.tacg and bb.tacg.topology:
                support = causal_support(h.root_node)
                best_support = max(
                    (
                        causal_support(node)
                        for node in bb.tacg.topology.elements
                    ),
                    default=0.0,
                )
                if best_support > 0.0:
                    causal_profile = min(1.0, support / best_support)

        c = self.cfg
        if profile_based:
            # Profile-EWAC: direct distribution shift dominates, while causal
            # coverage remains a regularizer rather than overwhelming the
            # observed root metric. Metric-only evidence is diagnostic but not
            # automatically actionable (enforced in adjudicate()).
            raw_score = (
                c.w_profile_direct * D
                + c.w_profile_causal_profile * causal_profile
                + c.w_profile_causal * G
                + c.w_profile_counterfactual * K
                + c.w_profile_precedence * T
                + c.w_profile_evidence * E
                + c.w_llm_advice * LA
                + c.w_llm_consistency * LC
                - c.w_profile_rebuttal * R
                - c.w_profile_uncertainty * U
                - c.w_profile_verify * (1.0 - V)
            )
            normalizer = (
                1.0
                + (c.w_llm_advice if LA > 0.0 else 0.0)
                + (c.w_llm_consistency if LC > 0.0 else 0.0)
            )
            score = raw_score / normalizer
        else:
            raw_score = (
                c.w_evidence * E + c.w_corroboration * S + c.w_causal * G
                + c.w_prior * P + c.w_precedence * T
                + c.w_counterfactual * K + c.w_direct * D
                + c.w_llm_advice * LA + c.w_llm_consistency * LC
                - c.w_rebuttal * R
                - c.w_verify * (1.0 - V) - c.w_uncertainty * U
            )
            normalizer = c.score_normalizer + (
                c.w_llm_advice if LA > 0.0 else 0.0
            ) + (
                c.w_llm_consistency if LC > 0.0 else 0.0
            )
            score = raw_score / max(normalizer, 1e-9)
        score = max(0.0, min(1.0, score))
        calibrated = score
        if c.calibrated_policy:
            try:
                from telco_marco.ewac_policy import calibrate_score
                calibrated = calibrate_score(
                    score,
                    c.calibrated_policy.get("calibrator"),
                )
            except Exception:
                calibrated = score
        h.confidence = round(score, 4)
        h.raw_confidence = round(score, 4)
        h.calibrated_confidence = round(calibrated, 4)
        h.policy_id = c.policy_id
        h.policy_source = c.policy_source
        h.components = {"E": round(E, 3), "S": round(S, 3), "G": round(G, 3),
                        "P": round(P, 3), "T": round(T, 3), "K": round(K, 3),
                        "D": round(D, 3), "CP": round(causal_profile, 3),
                        "LA": round(LA, 3), "LC": round(LC, 3),
                        "R": round(R, 3),
                        "V": round(V, 3), "U": round(U, 3)}
        return score

    def _independent_roots(self, bb: Blackboard, left: str, right: str) -> bool:
        if not bb.tacg or not bb.tacg.topology:
            return left != right
        left_downstream = set(bb.tacg.topology.downstream(left))
        right_downstream = set(bb.tacg.topology.downstream(right))
        # If one candidate is downstream of the other, it is likely an effect
        # competing with its cause. Independent verified candidates indicate
        # possible concurrent faults.
        return right not in left_downstream and left not in right_downstream

    def _multi_root_candidates(self, bb: Blackboard, ranked: List[Hypothesis]) -> List[Hypothesis]:
        c = self.cfg
        viable = [
            h for h in ranked
            if h.verified
            and h.uncertainty <= c.max_uncertainty
            and h.confidence >= c.multi_root_tau
        ]
        # Simultaneous metric shifts in a dependency graph are correlated
        # observations, not independent proof of concurrent faults. Multi-root
        # decomposition remains enabled for signature/cross-modal incidents.
        if viable and all(
            h.verification_details.get("profile_based") for h in viable
        ):
            return []
        selected = []
        for h in viable:
            if all(self._independent_roots(bb, h.root_node, s.root_node)
                   for s in selected):
                selected.append(h)
        return selected

    def adjudicate(self, bb: Blackboard) -> Verdict:
        bb.root_cause_set = None
        bb.log(
            "GROUNDED_ARBITRATION",
            self.name,
            f"EWAC policy source: {self.cfg.policy_source}",
            policy_id=self.cfg.policy_id,
            warning=self.cfg.policy_error,
        )
        for h in bb.hypotheses.values():
            self._score(bb, h)
        ranked = bb.ranked_hypotheses()
        ranking = [{"hypothesis_id": h.id, "root_node": h.root_node,
                    "fault_class": h.fault_class, "confidence": h.confidence,
                    "raw_confidence": h.raw_confidence,
                    "calibrated_confidence": h.calibrated_confidence,
                    "policy_id": h.policy_id,
                    "policy_source": h.policy_source,
                    "components": h.components, "verified": h.verified}
                   for h in ranked]
        if not ranked:
            v = Verdict(
                None,
                0.0,
                0.0,
                False,
                "no hypotheses",
                ranking,
                raw_confidence=0.0,
                calibrated_confidence=0.0,
                policy_id=self.cfg.policy_id,
                policy_source=self.cfg.policy_source,
            )
            bb.verdict = v
            return v
        top = ranked[0]
        second = ranked[1].confidence if len(ranked) > 1 else 0.0
        margin = top.confidence - second
        from telco_marco.agents.agent_chain import build_agent_chain_audit
        agent_chain = build_agent_chain_audit(
            bb,
            ranked,
            margin=margin,
            tau=self.cfg.tau,
            delta=self.cfg.delta,
            support_threshold=self.cfg.min_agent_chain_support,
            min_participation=self.cfg.min_agent_chain_participation,
        )
        multi_root = (
            self._multi_root_candidates(bb, ranked)
            if self.cfg.detect_multi_root else []
        )
        accepted = (
            len(multi_root) < 2
            and
            (bool(top.verified) or not self.cfg.require_verification)
            and (
                top.uncertainty <= self.cfg.max_uncertainty
                or not self.cfg.require_uncertainty_gate
            )
            and margin >= self.cfg.delta
            and top.confidence >= self.cfg.tau
            and (
                not self.cfg.require_agent_chain_gate
                or (agent_chain is not None and agent_chain.passed)
            )
            and (
                not top.verification_details.get("profile_based")
                or top.verification_details.get("automation_eligible", False)
            )
        )
        if len(multi_root) >= 2:
            components = [
                RootCauseComponent(
                    hypothesis_id=h.id,
                    root_node=h.root_node,
                    fault_class=h.fault_class,
                    confidence=h.confidence,
                    uncertainty=h.uncertainty,
                    evidence_refs=list(h.evidence_refs),
                    affected_nodes=sorted(
                        set(bb.tacg.topology.downstream(h.root_node))
                    ),
                )
                for h in multi_root
            ]
            roots = ", ".join(
                f"{h.root_node}/{h.fault_class}"
                for h in multi_root
            )
            reason = (
                "inconclusive: multi-root suspected; multiple independent "
                f"verified hypotheses found ({roots}). Escalate or split the "
                "incident for operator handoff."
            )
            bb.root_cause_set = RootCauseSet(
                components=components,
                status="suspected",
                rationale=reason,
            )
            bb.log(
                "GROUNDED_ARBITRATION",
                self.name,
                f"Decomposed concurrent incident into {len(components)} "
                "independent verified root-cause branches",
                roots=[component.root_node for component in components],
            )
        elif accepted:
            reason = (
                "accepted: grounded root evidence verified with low uncertainty and "
                "sufficient margin over alternatives "
                f"(conf={top.confidence:.2f}, margin={margin:.2f}, "
                f"uncertainty={top.uncertainty:.2f}, "
                f"agent_support={agent_chain.support_rate:.2f})"
            )
        elif (
            top.verification_details.get("profile_based")
            and not top.verification_details.get("automation_eligible", False)
        ):
            reason = (
                "inconclusive: profile-based metric diagnosis "
                f"ranks {top.root_node}, but an independent alarm/log modality "
                "is required before conclusive triage."
            )
        else:
            agent_reason = ""
            if (
                self.cfg.require_agent_chain_gate
                and agent_chain is not None
                and not agent_chain.passed
            ):
                agent_reason = (
                    f", agent_chain_support={agent_chain.support_rate:.2f} "
                    f"(min={self.cfg.min_agent_chain_support})"
                )
            reason = (f"inconclusive: conf={top.confidence:.2f} "
                      f"(tau={self.cfg.tau}), margin={margin:.2f} "
                      f"(delta={self.cfg.delta}), verified={top.verified}, "
                      f"uncertainty={top.uncertainty:.2f} "
                      f"(max={self.cfg.max_uncertainty}){agent_reason}")
        v = Verdict(
            top.id,
            top.confidence,
            round(margin, 4),
            accepted,
            reason,
            ranking,
            raw_confidence=top.raw_confidence,
            calibrated_confidence=top.calibrated_confidence,
            policy_id=self.cfg.policy_id,
            policy_source=self.cfg.policy_source,
        )
        bb.verdict = v
        bb.log("GROUNDED_ARBITRATION", self.name,
               f"Verdict: {'ACCEPT' if accepted else 'ITERATE/ESCALATE'} "
               f"{top.root_node} conf={top.confidence:.2f} margin={margin:.2f}")
        return v
