"""Runtime SOTA-facing alignment audit.

This card does not change RCA or remediation decisions. It makes the research
claim auditable by checking whether a given EDGAR run actually produced the
artifacts that correspond to TAMO, mABC, MAS-SLM and Flow-of-Action directions.
"""
from __future__ import annotations

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import SOTAAlignmentCard, SOTAAlignmentItem


def _score(status: str) -> float:
    return {"present": 1.0, "partial": 0.5, "missing": 0.0}.get(status, 0.0)


def build_sota_alignment_card(bb: Blackboard) -> SOTAAlignmentCard:
    items = []

    profile = bb.observation_profile
    modality_count = len(profile.modality_set) if profile else 0
    llm_interp = bb.llm_observation_interpretation
    diagnostic_tools = bb.diagnostic_tool_audit
    tamo_status = (
        "present"
        if profile and modality_count >= 2 and bb.tacg and diagnostic_tools
        else "partial" if profile or diagnostic_tools else "missing"
    )
    items.append(
        SOTAAlignmentItem(
            direction="TAMO-style multimodal perception",
            status=tamo_status,
            mechanism="TimeAlignedObservationProfile + DiagnosticToolAudit + LLMObservationFusion + TACG/Profile-EWAC",
            evidence=[
                f"modalities={','.join(profile.modality_set)}" if profile else "no observation profile",
                f"nodes={len(profile.nodes)}" if profile else "nodes=0",
                f"tacg={'yes' if bb.tacg else 'no'}",
                f"llm_interpretation={'yes' if llm_interp else 'fallback'}",
                (
                    f"diagnostic_tools={','.join(diagnostic_tools.tool_names)}"
                    if diagnostic_tools else "diagnostic_tools=missing"
                ),
                (
                    f"tool_candidates={len(diagnostic_tools.candidates)}"
                    if diagnostic_tools else "tool_candidates=0"
                ),
            ],
            caveat=(
                "Runtime profile is synthetic/adapter-derived; public RE2/RE3 "
                "multi-source validation remains future work."
            ),
        )
    )

    audit = bb.agent_chain_audit
    robustness = bb.consensus_robustness_audit
    mabc_status = (
        "present" if audit and audit.passed and robustness
        else "partial" if audit else "missing"
    )
    items.append(
        SOTAAlignmentItem(
            direction="mABC-style multi-agent consensus",
            status=mabc_status,
            mechanism="EWAC-U + AgentChainAudit weighted votes + single-agent perturbation robustness audit",
            evidence=[
                f"support={audit.support_rate:.3f}" if audit else "support=n/a",
                f"participation={audit.participation_rate:.3f}" if audit else "participation=n/a",
                f"votes={len(audit.votes)}" if audit else "votes=0",
                (
                    f"drop_stable={robustness.stable_under_single_drop}"
                    if robustness else "drop_stable=n/a"
                ),
                (
                    f"flip_stable={robustness.stable_under_single_flip}"
                    if robustness else "flip_stable=n/a"
                ),
                (
                    f"worst_support={robustness.worst_support_rate:.3f}"
                    if robustness else "worst_support=n/a"
                ),
                (
                    "llm_self_consistency=yes"
                    if bb.llm_self_consistency else "llm_self_consistency=fallback"
                ),
                (
                    "llm_counterfactual_audit=yes"
                    if bb.llm_counterfactual_audit
                    else "llm_counterfactual_audit=fallback"
                ),
            ],
            caveat="Consensus advice is bounded by evidence/GVL gates, not blockchain finality.",
        )
    )

    mas_ready = bool(bb.plan and bb.procedure_flow and bb.execution_trace)
    mas_status = "present" if mas_ready else "partial" if bb.plan else "missing"
    items.append(
        SOTAAlignmentItem(
            direction="MAS-SLM telecom troubleshooting workflow",
            status=mas_status,
            mechanism="LLM/SOP planner + LLM risk review + HITL + sandbox executor + SFT/RFT exporter",
            evidence=[
                f"plan={'yes' if bb.plan else 'no'}",
                f"flow={'yes' if bb.procedure_flow else 'no'}",
                f"execution={bb.execution_trace.status if bb.execution_trace else 'missing'}",
                f"validation={'yes' if bb.validation else 'no'}",
                f"llm_risk_review={'yes' if bb.llm_risk_review else 'fallback'}",
                (
                    "pre_action_counterfactual_audit=yes"
                    if bb.llm_counterfactual_audit
                    else "pre_action_counterfactual_audit=fallback"
                ),
            ],
            caveat="Executor is sandboxed in the prototype; live OSS/NMS tools are not invoked.",
        )
    )

    flow = bb.procedure_flow
    flow_status = (
        "present" if flow and (flow.executable or (bb.plan and bb.plan.provisional))
        else "partial" if flow else "missing"
    )
    items.append(
        SOTAAlignmentItem(
            direction="Flow-of-Action SOP constraint",
            status=flow_status,
            mechanism="ProcedureFlow preconditions + rollback/HITL + SOP-DRAFT fallback",
            evidence=[
                f"sop={flow.sop_ref if flow else 'n/a'}",
                f"executable={flow.executable if flow else False}",
                f"precondition_coverage={flow.precondition_coverage:.3f}" if flow else "precondition_coverage=0.000",
                f"provisional={bb.plan.provisional if bb.plan else False}",
            ],
            caveat="SOP-DRAFT is intentionally non-executable until engineer approval.",
        )
    )

    readiness = sum(_score(item.status) for item in items) / len(items)
    card = SOTAAlignmentCard(
        items=items,
        readiness_score=round(readiness, 4),
    )
    bb.sota_alignment_card = card
    bb.log(
        "REPORT",
        "sota_alignment_auditor",
        f"SOTA alignment card generated: readiness={card.readiness_score:.2f}",
    )
    return card
