"""LLM-generated operator brief for telecom incident handling.

The brief is a human-facing NOC handoff, not an extra decision channel. It is
generated only from blackboard artifacts that already survived the EDGAR loop:
evidence, hypotheses, verdict, missing-telemetry requests, remediation plan,
HITL state, sandbox execution trace, and validation result.

With MockLLM the agent is a no-op so tests and offline demos stay deterministic.
With a real backend, the LLM produces a compact JSON brief that must cite real
evidence IDs. Invalid or ungrounded briefs are rejected.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from telco_marco.agents.action import ApprovalState
from telco_marco.core.blackboard import Blackboard
from telco_marco.llm.backend import LLMBackend, MockLLM


SYSTEM_PROMPT = """\
You are a telecom NOC incident commander preparing a handoff brief.
Use ONLY the supplied EDGAR blackboard JSON. Return exactly one JSON object:
{
  "status": "accepted|abstained|blocked|validated",
  "diagnosis": "one sentence",
  "confidence": 0.0,
  "evidence_refs": ["ev-..."],
  "missing_data": ["short item"],
  "recommended_next_steps": ["short step"],
  "hitl_required": true,
  "execution": "short execution status",
  "validation": "short status"
}

Rules:
- Cite only evidence IDs that appear in the input.
- Do not invent alarms, KPIs, logs, nodes, vendors, commands, or ticket history.
- If the verdict is not accepted, recommended_next_steps must focus on telemetry
  acquisition / escalation, not remediation.
- If high-risk remediation is pending approval, mark hitl_required=true.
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
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, ValueError):
        return {}


def _build_context(bb: Blackboard) -> str:
    top = bb.ranked_hypotheses()[:3]
    evidence = [
        {
            "id": ev.id,
            "kind": ev.kind.value,
            "node": ev.node_ref,
            "domain": ev.domain.value,
            "summary": ev.summary,
            "source_agent": ev.source_agent,
        }
        for ev in list(bb.evidence.values())[:40]
    ]
    verdict = None
    if bb.verdict:
        chosen = bb.hypotheses.get(bb.verdict.chosen_hypothesis_id or "")
        verdict = {
            "accepted": bb.verdict.accepted,
            "confidence": bb.verdict.confidence,
            "margin": bb.verdict.margin,
            "reason": bb.verdict.reason,
            "chosen_root": chosen.root_node if chosen else "",
            "chosen_fault_class": chosen.fault_class if chosen else "",
            "chosen_evidence_refs": chosen.evidence_refs if chosen else [],
        }
    plan = None
    if bb.plan:
        plan = {
            "overall_risk": bb.plan.overall_risk,
            "steps": [
                {
                    "description": step.description,
                    "risk": step.risk,
                    "requires_approval": step.requires_approval,
                    "approval_state": str(step.approval_state),
                    "rollback": step.rollback,
                }
                for step in bb.plan.steps
            ],
        }
    requests = [
        {
            "node": r.node_ref,
            "evidence_kinds": [kind.value for kind in r.evidence_kinds],
            "priority": r.priority,
            "expected_information_gain": r.expected_information_gain,
            "rationale": r.rationale,
            "status": r.status,
        }
        for r in bb.information_requests[:10]
    ]
    validation = None
    if bb.validation:
        validation = {
            "success": bb.validation.success,
            "note": bb.validation.note,
            "recovered_kpis": bb.validation.recovered_kpis[:10],
            "cleared_alarms": bb.validation.cleared_alarms[:10],
        }
    execution = None
    if bb.execution_trace:
        execution = {
            "status": bb.execution_trace.status,
            "blockers": bb.execution_trace.blockers[:10],
            "steps": [
                {
                    "index": result.action_step_index,
                    "tool": result.tool,
                    "status": result.status,
                    "output": result.output,
                }
                for result in bb.execution_trace.results[:10]
            ],
        }
    arbitration_advice = None
    if bb.llm_arbitration_advice:
        arbitration_advice = [
            {
                "hypothesis_id": rank.hypothesis_id,
                "rank": rank.rank,
                "confidence": rank.confidence,
                "rationale": rank.rationale,
                "risk_notes": rank.risk_notes,
                "evidence_refs": rank.evidence_refs,
            }
            for rank in bb.llm_arbitration_advice.rankings[:5]
        ]
    ctx = {
        "incident_id": bb.incident_id,
        "iteration": bb.iteration,
        "evidence": evidence,
        "top_hypotheses": [
            {
                "id": h.id,
                "root_node": h.root_node,
                "fault_class": h.fault_class,
                "confidence": h.confidence,
                "uncertainty": h.uncertainty,
                "verified": h.verified,
                "evidence_refs": h.evidence_refs,
                "rebuttals": h.rebuttals,
                "missing_evidence": h.missing_evidence,
            }
            for h in top
        ],
        "verdict": verdict,
        "information_requests": requests,
        "remediation_plan": plan,
        "llm_arbitration_advice": arbitration_advice,
        "execution": execution,
        "validation": validation,
    }
    return json.dumps(ctx, ensure_ascii=False)


def _normalize_brief(obj: Dict[str, Any], bb: Blackboard) -> Dict[str, Any]:
    valid_evidence = set(bb.evidence)
    refs = obj.get("evidence_refs", [])
    valid_refs = [
        ref for ref in refs
        if isinstance(ref, str) and ref in valid_evidence
    ]
    if not valid_refs and bb.verdict and bb.verdict.chosen_hypothesis_id:
        chosen = bb.hypotheses.get(bb.verdict.chosen_hypothesis_id)
        valid_refs = [ref for ref in (chosen.evidence_refs if chosen else [])
                      if ref in valid_evidence][:5]

    high_risk_pending = False
    if bb.plan:
        high_risk_pending = any(
            step.requires_approval
            and step.approval_state in {ApprovalState.PENDING, ApprovalState.REJECTED}
            for step in bb.plan.steps
        )

    accepted = bool(bb.verdict and bb.verdict.accepted)
    status = str(obj.get("status") or ("accepted" if accepted else "abstained"))
    if bb.validation and bb.validation.success:
        status = "validated"
    elif high_risk_pending:
        status = "blocked"
    elif not accepted:
        status = "abstained"

    confidence = obj.get("confidence")
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = bb.verdict.confidence if bb.verdict else 0.0

    def _list_of_str(value):
        if not isinstance(value, list):
            return []
        return [str(item)[:240] for item in value if str(item).strip()]

    return {
        "status": status,
        "diagnosis": str(obj.get("diagnosis", "")).strip()[:500],
        "confidence": confidence,
        "evidence_refs": valid_refs[:8],
        "missing_data": _list_of_str(obj.get("missing_data"))[:8],
        "recommended_next_steps": _list_of_str(obj.get("recommended_next_steps"))[:8],
        "hitl_required": bool(obj.get("hitl_required")) or high_risk_pending,
        "execution": str(obj.get("execution", "")).strip()[:500],
        "validation": str(obj.get("validation", "")).strip()[:500],
    }


class LLMIncidentBriefAgent:
    """Generate a grounded NOC handoff brief from EDGAR artifacts."""

    name = "llm_incident_brief"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def generate(self, bb: Blackboard, raise_on_error: bool = False) -> bool:
        if self.backend is None or isinstance(self.backend, MockLLM):
            return False

        try:
            raw = self.backend.complete(
                SYSTEM_PROMPT,
                _build_context(bb),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("ACTION", self.name, f"LLM operator brief failed: {exc}")
            if raise_on_error:
                raise
            return False

        obj = _json_object(raw)
        if not obj:
            bb.log("ACTION", self.name,
                   "LLM operator brief skipped: invalid JSON response")
            return False

        brief = _normalize_brief(obj, bb)
        bb.operator_brief = json.dumps(brief, ensure_ascii=False, indent=2)
        bb.log("ACTION", self.name,
               "Generated grounded operator brief for NOC handoff",
               evidence_refs=len(brief["evidence_refs"]),
               status=brief["status"])
        return True
