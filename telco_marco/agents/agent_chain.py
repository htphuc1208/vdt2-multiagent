"""Weighted agent-chain audit for TELCO-MARCO consensus.

This module implements a small, deterministic analogue of mABC-style
blockchain-inspired voting. It does **not** replace EWAC-U. Instead, it emits a
consensus certificate over the current top hypothesis using the same grounded
components already computed by EWAC/GVL, so the final decision can be audited
as "which specialist agents supported this hypothesis and why?".
"""
from __future__ import annotations

from typing import Iterable, List, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (AgentChainAudit, AgentVote,
                                      ConsensusPerturbation,
                                      ConsensusRobustnessAudit, Hypothesis)


def _refs(h: Hypothesis, limit: int = 4) -> List[str]:
    return list(h.evidence_refs[:limit])


def _vote_for_component(
    value: float,
    *,
    agent: str,
    weight: float,
    positive: float,
    negative: float,
    positive_text: str,
    negative_text: str,
    neutral_text: str,
    evidence_refs: Optional[Iterable[str]] = None,
) -> AgentVote:
    if value >= positive:
        vote = "for"
        rationale = positive_text
    elif value <= negative:
        vote = "against"
        rationale = negative_text
    else:
        vote = "abstain"
        rationale = neutral_text
    return AgentVote(
        agent=agent,
        vote=vote,
        weight=weight,
        rationale=rationale,
        evidence_refs=list(evidence_refs or []),
    )


def build_agent_chain_audit(
    bb: Blackboard,
    ranked: List[Hypothesis],
    *,
    margin: float,
    tau: float,
    delta: float,
    support_threshold: float = 0.60,
    min_participation: float = 0.50,
) -> Optional[AgentChainAudit]:
    """Build a weighted consensus certificate for the current top hypothesis."""
    if not ranked:
        bb.agent_chain_audit = None
        return None
    top = ranked[0]
    comp = top.components or {}
    evidence_refs = _refs(top)

    votes: List[AgentVote] = [
        _vote_for_component(
            max(comp.get("E", 0.0), comp.get("S", 0.0), comp.get("D", 0.0)),
            agent="data_detective",
            weight=0.16,
            positive=0.50,
            negative=0.15,
            positive_text="root hypothesis has strong direct/corroborating telemetry",
            negative_text="little direct or corroborating telemetry supports the root",
            neutral_text="telemetry is informative but not decisive",
            evidence_refs=evidence_refs,
        ),
        _vote_for_component(
            max(comp.get("G", 0.0), comp.get("K", 0.0), comp.get("T", 0.0)),
            agent="dependency_explorer",
            weight=0.16,
            positive=0.50,
            negative=0.20,
            positive_text="topology/temporal/propagation checks support causality",
            negative_text="causal path or temporal precedence is weak",
            neutral_text="causal evidence is mixed",
            evidence_refs=evidence_refs,
        ),
        _vote_for_component(
            max(comp.get("D", 0.0), comp.get("CP", 0.0)),
            agent="fault_mapper",
            weight=0.14,
            positive=0.45,
            negative=0.15,
            positive_text="fault signature/profile maps to the proposed root",
            negative_text="fault signature/profile does not clearly map to this root",
            neutral_text="fault mapping is partial",
            evidence_refs=evidence_refs,
        ),
        AgentVote(
            agent="verifier",
            vote=(
                "for"
                if top.verified and top.uncertainty <= 0.35
                else "against"
            ),
            weight=0.22,
            rationale=(
                "GVL verified the hypothesis with low uncertainty"
                if top.verified and top.uncertainty <= 0.35
                else "GVL verification or uncertainty gate is not satisfied"
            ),
            evidence_refs=evidence_refs,
        ),
        _vote_for_component(
            1.0 - comp.get("R", 0.0),
            agent="defender",
            weight=0.12,
            positive=0.67,
            negative=0.34,
            positive_text="few unresolved rebuttals remain",
            negative_text="strong rebuttals remain unresolved",
            neutral_text="rebuttal evidence is not decisive",
            evidence_refs=evidence_refs,
        ),
        _vote_for_component(
            comp.get("P", 0.0),
            agent="ticket_historian",
            weight=0.08,
            positive=0.20,
            negative=-0.01,
            positive_text="similar historical ticket/SOP prior supports the root",
            negative_text="no useful historical prior found",
            neutral_text="historical prior is weak",
            evidence_refs=[],
        ),
        AgentVote(
            agent="judge",
            vote=(
                "for"
                if top.confidence >= tau and margin >= delta
                else "against"
            ),
            weight=0.12,
            rationale=(
                "EWAC confidence and margin satisfy acceptance thresholds"
                if top.confidence >= tau and margin >= delta
                else "EWAC confidence or margin is below acceptance threshold"
            ),
            evidence_refs=evidence_refs,
        ),
    ]

    total_weight = sum(v.weight for v in votes)
    participating = sum(v.weight for v in votes if v.vote != "abstain")
    support = sum(v.weight for v in votes if v.vote == "for")
    support_rate = support / participating if participating else 0.0
    participation_rate = participating / total_weight if total_weight else 0.0
    passed = (
        support_rate >= support_threshold
        and participation_rate >= min_participation
    )
    audit = AgentChainAudit(
        hypothesis_id=top.id,
        root_node=top.root_node,
        fault_class=top.fault_class,
        support_rate=round(support_rate, 4),
        participation_rate=round(participation_rate, 4),
        passed=passed,
        threshold=support_threshold,
        min_participation=min_participation,
        votes=votes,
    )
    bb.agent_chain_audit = audit
    bb.log(
        "GROUNDED_ARBITRATION",
        "agent_chain_audit",
        (
            f"Agent-chain audit {'passed' if passed else 'failed'} for "
            f"{top.root_node}: support={audit.support_rate:.2f}, "
            f"participation={audit.participation_rate:.2f}"
        ),
        votes=[{"agent": v.agent, "vote": v.vote, "weight": v.weight}
               for v in votes],
    )
    build_consensus_robustness_audit(bb, audit)
    return audit


def _rates(
    votes: List[AgentVote],
    *,
    support_threshold: float,
    min_participation: float,
) -> ConsensusPerturbation:
    total_weight = sum(vote.weight for vote in votes)
    participating = sum(vote.weight for vote in votes if vote.vote != "abstain")
    support = sum(vote.weight for vote in votes if vote.vote == "for")
    support_rate = support / participating if participating else 0.0
    participation_rate = participating / total_weight if total_weight else 0.0
    return ConsensusPerturbation(
        mode="",
        agent="",
        support_rate=round(support_rate, 4),
        participation_rate=round(participation_rate, 4),
        passed=(
            support_rate >= support_threshold
            and participation_rate >= min_participation
        ),
    )


def _flipped(vote: AgentVote) -> AgentVote:
    if vote.vote == "for":
        new_vote = "against"
    elif vote.vote == "against":
        new_vote = "for"
    else:
        # An abstaining Byzantine/buggy specialist contributes active doubt.
        new_vote = "against"
    return AgentVote(
        agent=vote.agent,
        vote=new_vote,
        weight=vote.weight,
        rationale=f"robustness perturbation: {vote.vote} -> {new_vote}",
        evidence_refs=list(vote.evidence_refs),
    )


def build_consensus_robustness_audit(
    bb: Blackboard,
    audit: Optional[AgentChainAudit],
) -> Optional[ConsensusRobustnessAudit]:
    """Stress-test one-agent drop/flip perturbations over AgentChainAudit."""
    if audit is None:
        bb.consensus_robustness_audit = None
        return None

    perturbations: List[ConsensusPerturbation] = []
    for vote in audit.votes:
        remaining = [v for v in audit.votes if v.agent != vote.agent]
        result = _rates(
            remaining,
            support_threshold=audit.threshold,
            min_participation=audit.min_participation,
        )
        result.mode = "drop"
        result.agent = vote.agent
        perturbations.append(result)

        flipped_votes = [
            _flipped(v) if v.agent == vote.agent else v
            for v in audit.votes
        ]
        result = _rates(
            flipped_votes,
            support_threshold=audit.threshold,
            min_participation=audit.min_participation,
        )
        result.mode = "flip"
        result.agent = vote.agent
        perturbations.append(result)

    drop_results = [p for p in perturbations if p.mode == "drop"]
    flip_results = [p for p in perturbations if p.mode == "flip"]
    worst_support = min((p.support_rate for p in perturbations), default=0.0)
    worst_participation = min(
        (p.participation_rate for p in perturbations),
        default=0.0,
    )
    robustness = ConsensusRobustnessAudit(
        hypothesis_id=audit.hypothesis_id,
        stable_under_single_drop=all(p.passed for p in drop_results),
        stable_under_single_flip=all(p.passed for p in flip_results),
        worst_support_rate=round(worst_support, 4),
        worst_participation_rate=round(worst_participation, 4),
        support_threshold=audit.threshold,
        min_participation=audit.min_participation,
        perturbations=perturbations,
    )
    bb.consensus_robustness_audit = robustness
    bb.log(
        "GROUNDED_ARBITRATION",
        "consensus_robustness_auditor",
        (
            "Consensus robustness audit generated: "
            f"drop_stable={robustness.stable_under_single_drop}, "
            f"flip_stable={robustness.stable_under_single_flip}, "
            f"worst_support={robustness.worst_support_rate:.2f}"
        ),
    )
    return robustness
