"""Grounded operator handoff brief for the diagnostic copilot.

The brief is a human-facing NOC handoff, not an extra decision channel. It is
generated only from evidence, hypotheses, the verdict, telemetry requests and
approved SOP recommendations. The LLM produces a compact JSON brief that must
cite real evidence IDs. Invalid output falls back to a deterministic brief.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.llm.backend import (LLMBackend, LLMConfigurationError,
                                     LLMRequestError)


SYSTEM_PROMPT = """\
You are a telecom NOC incident commander preparing a handoff brief.
Use ONLY the supplied EDGAR blackboard JSON. Return exactly one JSON object:
{
  "status": "conclusive_triage|inconclusive",
  "diagnosis": "one sentence",
  "confidence": 0.0,
  "evidence_refs": ["ev-..."],
  "missing_data": ["short item"],
  "recommended_next_steps": ["short step"],
  "recommended_sop_ids": ["SOP-..."]
}

Rules:
- Cite only evidence IDs that appear in the input.
- Do not invent alarms, KPIs, logs, nodes, vendors, commands, or ticket history.
- For inconclusive triage, focus on missing telemetry, manual inspection, field
  dispatch, or domain-owner escalation.
- SOPs are recommendations for the NOC. Never claim that a command was run,
  recovery was validated, or a network change was authorized.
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
        "triage_status": bb.triage_status,
        "information_requests": requests,
        "sop_recommendations": bb.sop_recommendations,
        "llm_arbitration_advice": arbitration_advice,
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

    accepted = bb.triage_status == "conclusive_triage"
    status = "conclusive_triage" if accepted else "inconclusive"

    confidence = obj.get("confidence")
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = bb.verdict.confidence if bb.verdict else 0.0

    def _list_of_str(value):
        if not isinstance(value, list):
            return []
        return [str(item)[:240] for item in value if str(item).strip()]

    missing_data = _list_of_str(obj.get("missing_data"))[:8]
    if not missing_data:
        unavailable = [
            f"{request.node_ref}: "
            + "/".join(kind.value for kind in request.evidence_kinds)
            for request in bb.information_requests
            if request.status != "fulfilled"
        ]
        chosen = (
            bb.hypotheses.get(bb.verdict.chosen_hypothesis_id or "")
            if bb.verdict else None
        )
        missing_data = list(dict.fromkeys(
            [*(chosen.missing_evidence if chosen else []), *unavailable]
        ))[:8]

    next_steps = _list_of_str(obj.get("recommended_next_steps"))[:8]
    if not next_steps:
        if accepted and bb.sop_recommendations:
            next_steps = [
                f"NOC review {item['sop_id']}: {item['title']}"
                for item in bb.sop_recommendations[:3]
            ]
        else:
            next_steps = [
                "Collect the missing telemetry or inspect the affected node manually",
                "Escalate to the responsible domain owner if telemetry remains unavailable",
            ]

    allowed_sops = {item["sop_id"] for item in bb.sop_recommendations}
    requested_sops = _list_of_str(obj.get("recommended_sop_ids"))
    recommended_sops = [item for item in requested_sops if item in allowed_sops]
    if accepted and not recommended_sops:
        recommended_sops = [
            item["sop_id"] for item in bb.sop_recommendations[:3]
        ]

    diagnosis = str(obj.get("diagnosis", "")).strip()[:500]
    if not diagnosis:
        chosen = (
            bb.hypotheses.get(bb.verdict.chosen_hypothesis_id or "")
            if bb.verdict else None
        )
        diagnosis = (
            f"Likely root {chosen.root_node} with {chosen.fault_class}."
            if accepted and chosen else
            "Evidence is insufficient for a conclusive root-cause diagnosis."
        )

    return {
        "status": status,
        "diagnosis": diagnosis,
        "confidence": confidence,
        "evidence_refs": valid_refs[:8],
        "missing_data": missing_data,
        "recommended_next_steps": next_steps,
        "recommended_sop_ids": recommended_sops,
    }


class LLMIncidentBriefAgent:
    """Generate a grounded NOC handoff brief from EDGAR artifacts."""

    name = "llm_incident_brief"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def generate(self, bb: Blackboard, raise_on_error: bool = False) -> bool:
        if self.backend is None:
            raise LLMConfigurationError("LLMIncidentBriefAgent requires an LLM backend")

        try:
            raw = self.backend.complete(
                SYSTEM_PROMPT,
                _build_context(bb),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("HANDOFF", self.name, f"LLM brief fallback: {exc}")
            raw = "{}"

        obj = _json_object(raw)
        if not obj:
            bb.log("HANDOFF", self.name,
                   "Invalid LLM brief; using deterministic handoff")
            obj = {}

        brief = _normalize_brief(obj, bb)
        bb.operator_brief = json.dumps(brief, ensure_ascii=False, indent=2)
        bb.log("HANDOFF", self.name,
               "Generated grounded operator brief for NOC handoff",
               evidence_refs=len(brief["evidence_refs"]),
               status=brief["status"])
        return True
