"""Runtime LLM usage/governance audit."""
from __future__ import annotations

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import LLMUsageAudit, LLMUsageItem


def _trace_has(bb: Blackboard, agent: str) -> bool:
    return any(event.agent == agent for event in bb.trace)


def _item(agent: str, role: str, active: bool, artifact: str,
          guardrail: str, applicable: bool = True) -> LLMUsageItem:
    status = "active" if applicable and active else "not_applicable"
    return LLMUsageItem(
        agent=agent,
        role=role,
        status=status,
        artifact=artifact,
        guardrail=guardrail,
    )


def _meter_totals(backend) -> dict:
    meter = getattr(backend, "meter", None)
    if meter is None:
        return {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0.0,
            "estimated_cost_usd": 0.0,
        }
    if hasattr(meter, "as_dict"):
        return meter.as_dict()
    return {
        "calls": int(getattr(meter, "calls", 0) or 0),
        "prompt_tokens": int(getattr(meter, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(meter, "completion_tokens", 0) or 0),
        "latency_ms": float(getattr(meter, "latency_ms", 0.0) or 0.0),
        "estimated_cost_usd": float(
            getattr(meter, "estimated_cost_usd", 0.0) or 0.0
        ),
    }


def _rejection_counts(bb: Blackboard) -> dict:
    llm_hypotheses = [
        h for h in bb.hypotheses.values()
        if h.source_agent.startswith("llm_")
        or h.verification_details.get("llm_consistency_support")
    ]
    gvl_submitted = len(llm_hypotheses)
    gvl_rejected = sum(h.verified is False for h in llm_hypotheses)
    guardrail_rejected = sum(
        1 for event in bb.trace
        if str(event.agent).lower().startswith("llm")
        and "rejected" in str(event.message).lower()
    )
    return {
        "gvl_submitted": gvl_submitted,
        "gvl_rejected": gvl_rejected,
        "guardrail_rejected": guardrail_rejected,
    }


def build_llm_usage_audit(bb: Blackboard, backend=None) -> LLMUsageAudit:
    """Build a compact audit of LLM-first call sites.

    The audit records active LLM artifacts and guardrail rejections. It is a
    governance/reporting artifact only; it does not alter RCA, consensus or
    the final human handoff.
    """
    hypotheses = list(bb.hypotheses.values())
    items = [
        _item(
            "LLMObservationFusionAgent",
            "semantic interpretation of fused alarm/KPI/log/topology profile",
            bb.llm_observation_interpretation is not None,
            "LLMObservationInterpretation",
            "validated node/evidence IDs; can only nudge profile roles/scores",
            applicable=bb.observation_profile is not None,
        ),
        _item(
            "LLMHypothesisAgent",
            "primary root/fault hypothesis generation",
            any(h.source_agent == "llm_hypothesis_agent" for h in hypotheses),
            "Hypothesis(source_agent=llm_hypothesis_agent)",
            "root node must exist and cite >=2 real evidence IDs; GVL/EWAC still decide",
        ),
        _item(
            "LLMVerifierAgent",
            "bounded grounded verification of candidate hypotheses",
            any(h.verification_details.get("llm_based") for h in hypotheses),
            "Hypothesis.verification_details(llm_based=True)",
            "validated schema/evidence IDs; verified=True requires cited direct root telemetry",
            applicable=bool(hypotheses),
        ),
        _item(
            "LLMSelfConsistencySampler",
            "multi-sample diagnosis agreement check",
            bb.llm_self_consistency is not None,
            "LLMSelfConsistencyVote",
            "validated root/fault/evidence IDs; EWAC component LC only; cannot bypass gates",
            applicable=any(h.source_agent == "llm_hypothesis_agent" for h in hypotheses),
        ),
        _item(
            "LLMStructuredCriticAgent",
            "falsification-oriented arbitration critique",
            any(arg.source_agent == "llm_structured_critic" for arg in bb.arguments),
            "Argument(source_agent=llm_structured_critic)",
            "validated hypothesis/evidence IDs; can add rebuttals, cannot accept verdict",
        ),
        _item(
            "LLMArbitrationAdvisorAgent",
            "bounded consensus-side ranking advice",
            bb.llm_arbitration_advice is not None,
            "LLMArbitrationAdvice",
            "EWAC component LA only; cannot bypass verification/uncertainty/margin gates",
        ),
        _item(
            "LLMCounterfactualAuditAgent",
            "pre-handoff counterfactual stress-test",
            bb.llm_counterfactual_audit is not None,
            "LLMCounterfactualAudit",
            "tightening-only: may add rebuttals, uncertainty and telemetry requests; never approves",
            applicable=bb.verdict.accepted if bb.verdict else False,
        ),
        _item(
            "LLMEvidencePlannerAgent",
            "active telemetry request planning",
            _trace_has(bb, "llm_evidence_planner"),
            "InformationRequest",
            "validated node IDs and evidence kinds; observations only",
            applicable=bool(bb.information_requests),
        ),
        _item(
            "SOPRecommendation",
            "retrieve approved SOPs for human NOC review",
            bool(bb.sop_recommendations),
            "Blackboard.sop_recommendations",
            "recommendation only; no network tool or change interface exists",
            applicable=bb.triage_status == "conclusive_triage",
        ),
        _item(
            "DebateModerator",
            "grounded prosecutor/defender/judge transcript",
            bool(bb.debate_transcript),
            "debate_transcript",
            "natural-language rendering of blackboard artifacts only",
        ),
        _item(
            "LLMIncidentBriefAgent",
            "operator-facing NOC handoff brief",
            bool(bb.operator_brief),
            "operator_brief",
            "cited evidence and SOP IDs are validated; cannot change verdict",
        ),
    ]
    active = sum(1 for item in items if item.status == "active")
    totals = _meter_totals(backend)
    rejections = _rejection_counts(bb)
    audit = LLMUsageAudit(
        items=items,
        active_count=active,
        **totals,
        **rejections,
    )
    bb.llm_usage_audit = audit
    bb.log(
        "REPORT",
        "llm_usage_auditor",
        (
            f"LLM usage audit generated: active={active}, "
            f"calls={audit.calls}, "
            f"gvl_rejected={audit.gvl_rejected}/{audit.gvl_submitted}"
        ),
    )
    return audit
