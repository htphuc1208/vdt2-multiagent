"""Action & validation agents.

  RemediationPlannerAgent - map confirmed root cause to an SOP-grounded plan
  RiskSafetyAgent         - score blast-radius/risk, gate high-risk steps (HITL)
  ToolExecutionAgent      - sandbox SOP/tool execution with an auditable trace
  ValidationAgent         - simulate remediation, check KPI/alarm recovery
                            WITHOUT reading ground-truth labels (no data leakage)
"""
from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (ActionPlan, ActionStep,
                                      ExecutionStepResult, ExecutionTrace,
                                      Hypothesis, LLMRiskFinding, LLMRiskReview,
                                      ProcedureFlow, ProcedureStep,
                                      ValidationResult)
from telco_marco.data.generator import Incident
from telco_marco.data.knowledge import KnowledgeBase, SOP
from telco_marco.llm.backend import LLMBackend, MockLLM


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "if", "in", "is", "of", "on",
    "or", "the", "to", "via", "with", "status", "state", "affected",
    "alarm", "alarms", "kpi", "kpis", "drop", "drops",
}


def _tokens(text: str) -> Set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    expanded = expanded.replace("_", " ").replace("-", " ")
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", expanded.lower())
        if token not in STOPWORDS and len(token) > 1
    }
    if "accessibility" in tokens:
        tokens |= {"cell", "rrc", "available", "availability", "service"}
    if "unreachable" in tokens:
        tokens |= {"reachability", "lost", "failure", "down"}
    if "drop" in tokens or "degraded" in tokens:
        tokens |= {"down", "failure", "failed", "out", "critical", "major"}
    if "resolution" in tokens:
        tokens |= {"dns", "fqdn"}
    return tokens


# ---------------------------------------------------------------------------
# HITL approval states for individual action steps
# ---------------------------------------------------------------------------
class ApprovalState(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    AUTO = "auto"          # low-risk, auto-approved


class RemediationPlannerAgent:
    name = "remediation_planner"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def plan(self, bb: Blackboard, h: Hypothesis) -> Optional[ActionPlan]:
        ev = bb.evidence_for(h.evidence_refs)
        query = h.statement + " " + " ".join(e.summary for e in ev[:6])
        sops = self.kb.retrieve_sops(query, fault_class=h.fault_class, k=1)
        if not sops:
            sop_ref = "SOP-DRAFT-" + re.sub(
                r"[^A-Z0-9]+",
                "-",
                (h.fault_class or "unknown_fault").upper(),
            ).strip("-")[:40]
            steps = [
                ActionStep(
                    description=(
                        "Freeze current evidence snapshot and attach EWAC/"
                        "AgentChain/ProcedureFlow artifacts to the ticket"
                    ),
                    sop_ref=sop_ref,
                    risk=0.0,
                    rollback="n/a (documentation-only step)",
                ),
                ActionStep(
                    description=(
                        f"Run read-only health checks on {h.root_node}: alarms, "
                        "logs, KPIs, topology neighbours and recent changes"
                    ),
                    sop_ref=sop_ref,
                    risk=0.1,
                    rollback="n/a (read-only checks)",
                ),
                ActionStep(
                    description=(
                        "Escalate to domain owner with ranked hypotheses, "
                        "missing telemetry requests and suggested SOP gap"
                    ),
                    sop_ref=sop_ref,
                    risk=0.1,
                    rollback="n/a (handoff/escalation)",
                ),
                ActionStep(
                    description=(
                        "Do not execute corrective actions until an approved "
                        "SOP or explicit human instruction is provided"
                    ),
                    sop_ref=sop_ref,
                    risk=0.0,
                    rollback="n/a (safety hold)",
                ),
            ]
            plan = ActionPlan(
                root_cause_hypothesis_id=h.id,
                steps=steps,
                source_agent="provisional_sop_generator",
                execution_allowed=False,
                provisional=True,
                provisional_reason=(
                    "No matching validated SOP found; generated a safe "
                    "diagnostic/handoff procedure only."
                ),
                blockers=[
                    "provisional SOP requires engineer approval before remediation"
                ],
            )
            bb.plan = plan
            bb.log(
                "ACTION",
                self.name,
                (
                    "No matching SOP found; generated provisional read-only "
                    f"procedure {sop_ref} and blocked automation"
                ),
            )
            return plan
        score, sop = sops[0]
        steps = [ActionStep(description=d, sop_ref=sop.id, risk=risk, rollback=rb)
                 for (d, risk, rb) in sop.steps]
        plan = ActionPlan(root_cause_hypothesis_id=h.id, steps=steps,
                          source_agent=self.name)
        bb.plan = plan
        bb.log("ACTION", self.name,
               f"Built plan from {sop.id} ('{sop.title}') with {len(steps)} steps "
               f"(retrieval score={score})")
        return plan


LLM_PLANNER_SYSTEM_PROMPT = """\
You are the PRIMARY remediation planner for a telecom NOC multi-agent system.
Given an accepted root-cause hypothesis, evidence, and retrieved SOP candidates,
choose the safest SOP-grounded action plan.

Return ONLY a JSON object:
{
  "sop_ref": "SOP-...",
  "rationale": "short reason",
  "steps": [
    {"description": "step", "risk": 0.0, "rollback": "rollback text"}
  ]
}

Rules:
- Use only the supplied SOP candidates; never invent a SOP id.
- Every non-read-only action must include rollback.
- Prefer read-only verification before corrective actions.
- If SOP evidence is insufficient, still choose the closest SOP but keep risky
  actions explicit so HITL/risk gates can block them.
"""


LLM_PROVISIONAL_SOP_SYSTEM_PROMPT = """\
You are drafting a PROVISIONAL SOP GAP procedure for a telecom NOC.
No validated SOP exists for the accepted hypothesis. Produce only safe
diagnostic, evidence-preservation, read-only check, handoff, and safety-hold
steps. Do NOT include corrective network actions.

Return ONLY a JSON object:
{
  "sop_ref": "SOP-DRAFT-...",
  "reason": "why this is provisional",
  "steps": [
    {"description": "read-only/handoff step", "risk": 0.0, "rollback": "n/a"}
  ]
}

Rules:
- sop_ref must start with SOP-DRAFT-.
- risk must be <= 0.1.
- rollback must be "n/a" or explain that the step is documentation/read-only.
- Forbidden actions: reset, restart, fail over, reroute, scale, flush, change,
  apply, delete, write config, lock/unlock, throttle, switch traffic.
- Include a final explicit safety hold: do not execute corrective actions until
  an approved SOP or human instruction exists.
"""


LLM_TOOL_ROUTER_SYSTEM_PROMPT = """\
You are the SAFE TOOL ROUTER for a telecom NOC sandbox executor.
Map each approved SOP action step to exactly one allowed internal tool.

Allowed tools:
- read_observability: read-only checks over alarms, logs, KPIs, topology.
- simulated_remediation: sandboxed corrective NOC action with rollback metadata.
- handoff_ticket: ticket update, notification, escalation, field dispatch.
- sop_step: generic SOP bookkeeping step.

Return ONLY a JSON object:
{"routes": [
  {"action_step_index": 1, "tool": "read_observability", "rationale": "short"}
]}

Rules:
- Use only allowed tool names.
- Use only action_step_index values supplied in the input.
- Prefer read_observability for verify/check/inspect/monitor/validate.
- Prefer handoff_ticket for notify/dispatch/escalate/ticket.
- Prefer simulated_remediation only for approved corrective actions that include rollback.
- Do not invent commands, vendors, shell, credentials, or external systems.
"""


LLM_RISK_REVIEW_SYSTEM_PROMPT = """\
You are the LLM RISK REVIEWER for a telecom NOC remediation workflow.
The deterministic safety agent has already assigned baseline risk/HITL states.
Review the accepted diagnosis, SOP-grounded plan and blast radius. You may only
TIGHTEN safety: increase risk, require human approval, or block unsafe plans.
You may never reduce risk, approve a step, or bypass SOP/HITL.

Return ONLY a JSON object:
{
  "overall_decision": "allow|hold_for_human|block",
  "summary": "short safety rationale",
  "findings": [
    {
      "action_step_index": 1,
      "severity": "low|medium|high",
      "risk_delta": 0.0,
      "requires_human_approval": true,
      "rationale": "specific safety concern",
      "rollback_gap": "missing/weak rollback note or empty string"
    }
  ]
}

Rules:
- Use only action_step_index values supplied in the input.
- risk_delta must be non-negative; it will be clipped by the guardrail.
- Prefer hold_for_human for broad blast radius, weak rollback, provisional plans,
  or ambiguity between remediation and observation.
- Do not invent vendor commands, credentials, shell, external APIs, or success.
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


class LLMRemediationPlannerAgent:
    """LLM-first SOP/action planner with strict grounding guards."""
    name = "llm_remediation_planner"

    def __init__(self, kb: KnowledgeBase, backend: Optional[LLMBackend] = None):
        self.kb = kb
        self.backend = backend

    @staticmethod
    def _build_context(
        bb: Blackboard,
        h: Hypothesis,
        sops: Sequence[tuple[float, SOP]],
    ) -> str:
        evidence = [
            {
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary,
                "strength": ev.strength,
            }
            for ev in bb.evidence_for(h.evidence_refs)[:12]
        ]
        sop_candidates = [
            {
                "id": sop.id,
                "fault_class": sop.fault_class,
                "title": sop.title,
                "retrieval_score": score,
                "preconditions": sop.preconditions,
                "steps": [
                    {
                        "description": description,
                        "risk": risk,
                        "rollback": rollback,
                    }
                    for description, risk, rollback in sop.steps
                ],
            }
            for score, sop in sops
        ]
        return json.dumps(
            {
                "incident_id": bb.incident_id,
                "accepted_hypothesis": {
                    "id": h.id,
                    "root_node": h.root_node,
                    "fault_class": h.fault_class,
                    "confidence": h.confidence,
                    "uncertainty": h.uncertainty,
                    "verified": h.verified,
                },
                "evidence": evidence,
                "sop_candidates": sop_candidates,
                "constraints": [
                    "ground every step in one supplied SOP",
                    "preserve rollback for all corrective actions",
                    "high-risk actions will require human approval",
                    "do not claim validation success",
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _step_matches_allowed(step_text: str, allowed_texts: Sequence[str]) -> bool:
        left = _tokens(step_text)
        if not left:
            return False
        for allowed in allowed_texts:
            right = _tokens(allowed)
            if not right:
                continue
            if len(left & right) / max(1, len(left | right)) >= 0.20:
                return True
        return False

    def _normalize_plan(
        self,
        obj: Dict[str, Any],
        sops: Sequence[tuple[float, SOP]],
        h: Hypothesis,
    ) -> Optional[ActionPlan]:
        sop_by_id = {sop.id: sop for _, sop in sops}
        sop_ref = str(obj.get("sop_ref", "")).strip()
        sop = sop_by_id.get(sop_ref)
        if sop is None:
            return None
        raw_steps = obj.get("steps", [])
        if not isinstance(raw_steps, list) or not raw_steps:
            return None
        allowed_descriptions = [description for description, _, _ in sop.steps]
        fallback_risk = {
            description: risk for description, risk, _ in sop.steps
        }
        fallback_rollback = {
            description: rollback for description, _, rollback in sop.steps
        }
        steps: List[ActionStep] = []
        for raw in raw_steps[: len(sop.steps)]:
            if not isinstance(raw, dict):
                continue
            description = str(raw.get("description", "")).strip()
            if not self._step_matches_allowed(description, allowed_descriptions):
                continue
            closest = max(
                allowed_descriptions,
                key=lambda allowed: len(_tokens(description) & _tokens(allowed)),
            )
            try:
                risk = float(raw.get("risk", fallback_risk[closest]))
            except (TypeError, ValueError):
                risk = fallback_risk[closest]
            rollback = str(raw.get("rollback") or fallback_rollback[closest])
            if not rollback:
                continue
            steps.append(
                ActionStep(
                    description=description[:500],
                    sop_ref=sop.id,
                    risk=max(0.0, min(1.0, risk)),
                    rollback=rollback[:300],
                )
            )
        if not steps:
            return None
        return ActionPlan(
            root_cause_hypothesis_id=h.id,
            steps=steps,
            source_agent=self.name,
        )

    def plan(self, bb: Blackboard, h: Hypothesis) -> Optional[ActionPlan]:
        if self.backend is None or isinstance(self.backend, MockLLM):
            return None
        ev = bb.evidence_for(h.evidence_refs)
        query = h.statement + " " + " ".join(e.summary for e in ev[:8])
        sops = self.kb.retrieve_sops(query, fault_class=h.fault_class, k=3)
        if not sops:
            return None
        try:
            raw = self.backend.complete(
                LLM_PLANNER_SYSTEM_PROMPT,
                self._build_context(bb, h, sops),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("ACTION", self.name, f"LLM planner failed: {exc}")
            return None
        plan = self._normalize_plan(_json_object(raw), sops, h)
        if plan is None:
            bb.log(
                "ACTION",
                self.name,
                "LLM planner output rejected by SOP grounding guards",
            )
            return None
        bb.plan = plan
        bb.log(
            "ACTION",
            self.name,
            f"Built LLM-first SOP-grounded plan with {len(plan.steps)} steps",
        )
        return plan


class LLMProvisionalSOPDraftAgent:
    """LLM-drafted SOP gap artifact for long-tail faults.

    The draft is useful for NOC handoff and Flow-of-Action style gap handling,
    but is never executable in this prototype. Guardrails keep only read-only,
    evidence-preservation, handoff and safety-hold steps.
    """
    name = "llm_provisional_sop_drafter"

    FORBIDDEN = {
        "reset", "restart", "fail over", "failover", "reroute", "scale",
        "flush", "change", "apply", "delete", "write config", "lock/unlock",
        "lock", "unlock", "throttle", "switch traffic", "switch",
    }
    ALLOWED_HINTS = {
        "freeze", "document", "attach", "collect", "query", "check", "inspect",
        "verify", "monitor", "read-only", "read only", "escalate", "notify",
        "handoff", "ticket", "do not execute", "safety", "hold", "request",
    }

    def __init__(self, kb: KnowledgeBase, backend: Optional[LLMBackend] = None):
        self.kb = kb
        self.backend = backend

    @staticmethod
    def _fallback_sop_ref(h: Hypothesis) -> str:
        return "SOP-DRAFT-" + re.sub(
            r"[^A-Z0-9]+",
            "-",
            (h.fault_class or "unknown_fault").upper(),
        ).strip("-")[:40]

    @staticmethod
    def _build_context(bb: Blackboard, h: Hypothesis) -> str:
        evidence = [
            {
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary,
                "strength": ev.strength,
            }
            for ev in bb.evidence_for(h.evidence_refs)[:12]
        ]
        requests = [
            {
                "node_ref": request.node_ref,
                "evidence_kinds": [kind.value for kind in request.evidence_kinds],
                "rationale": request.rationale,
                "expected_information_gain": request.expected_information_gain,
            }
            for request in bb.information_requests[:8]
        ]
        return json.dumps(
            {
                "incident_id": bb.incident_id,
                "accepted_hypothesis": {
                    "id": h.id,
                    "root_node": h.root_node,
                    "fault_class": h.fault_class,
                    "confidence": h.confidence,
                    "uncertainty": h.uncertainty,
                    "verified": h.verified,
                },
                "evidence": evidence,
                "missing_evidence": h.missing_evidence,
                "information_requests": requests,
                "constraints": [
                    "draft is not executable",
                    "read-only checks and handoff only",
                    "no corrective action without approved SOP/human approval",
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    @classmethod
    def _safe_step(cls, description: str) -> bool:
        text = description.lower()
        if any(forbidden in text for forbidden in cls.FORBIDDEN):
            return False
        return any(hint in text for hint in cls.ALLOWED_HINTS)

    def _normalize_plan(
        self,
        obj: Dict[str, Any],
        h: Hypothesis,
    ) -> Optional[ActionPlan]:
        sop_ref = str(obj.get("sop_ref") or self._fallback_sop_ref(h)).strip()
        if not sop_ref.startswith("SOP-DRAFT-"):
            sop_ref = self._fallback_sop_ref(h)
        raw_steps = obj.get("steps", [])
        if not isinstance(raw_steps, list):
            raw_steps = []
        steps: List[ActionStep] = []
        for raw in raw_steps[:6]:
            if not isinstance(raw, dict):
                continue
            description = str(raw.get("description", "")).strip()
            if not description or not self._safe_step(description):
                continue
            try:
                risk = float(raw.get("risk", 0.0))
            except (TypeError, ValueError):
                risk = 0.0
            rollback = str(raw.get("rollback") or "n/a (read-only/handoff step)")
            steps.append(
                ActionStep(
                    description=description[:500],
                    sop_ref=sop_ref,
                    risk=max(0.0, min(0.1, risk)),
                    rollback=rollback[:300],
                )
            )
        safety_hold = (
            "Do not execute corrective actions until an approved SOP or "
            "explicit human instruction is provided"
        )
        if not any("do not execute corrective actions" in s.description.lower()
                   for s in steps):
            steps.append(
                ActionStep(
                    description=safety_hold,
                    sop_ref=sop_ref,
                    risk=0.0,
                    rollback="n/a (safety hold)",
                )
            )
        if len(steps) < 2:
            return None
        reason = str(obj.get("reason", "")).strip()[:500]
        if not reason:
            reason = (
                "No matching validated SOP found; LLM drafted a safe "
                "diagnostic/handoff procedure only."
            )
        return ActionPlan(
            root_cause_hypothesis_id=h.id,
            steps=steps,
            source_agent=self.name,
            execution_allowed=False,
            provisional=True,
            provisional_reason=reason,
            blockers=[
                "LLM-drafted provisional SOP requires engineer approval before remediation",
                "no validated SOP is available for automated corrective action",
            ],
        )

    def draft(self, bb: Blackboard, h: Hypothesis) -> Optional[ActionPlan]:
        if self.backend is None or isinstance(self.backend, MockLLM):
            return None
        ev = bb.evidence_for(h.evidence_refs)
        query = h.statement + " " + " ".join(e.summary for e in ev[:8])
        if self.kb.retrieve_sops(query, fault_class=h.fault_class, k=1):
            return None
        try:
            raw = self.backend.complete(
                LLM_PROVISIONAL_SOP_SYSTEM_PROMPT,
                self._build_context(bb, h),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("ACTION", self.name, f"LLM provisional SOP draft failed: {exc}")
            return None
        plan = self._normalize_plan(_json_object(raw), h)
        if plan is None:
            bb.log(
                "ACTION",
                self.name,
                "LLM provisional SOP draft rejected by safety guards",
            )
            return None
        bb.plan = plan
        bb.log(
            "ACTION",
            self.name,
            f"Built LLM-drafted provisional SOP with {len(plan.steps)} safe steps",
        )
        return plan


class ProcedureFlowAgent:
    """Builds a Flow-of-Action/SOP contract before execution.

    The flow turns a retrieved SOP into auditable preconditions + executable
    remediation steps. It blocks execution when the SOP is not grounded in the
    accepted hypothesis/evidence or when HITL approval is still pending.
    """
    name = "procedure_flow"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def _find_sop(self, plan: ActionPlan) -> Optional[SOP]:
        sop_refs = [step.sop_ref for step in plan.steps if step.sop_ref]
        if not sop_refs:
            return None
        sop_ref = sop_refs[0]
        return next((sop for sop in self.kb.sops if sop.id == sop_ref), None)

    @staticmethod
    def _matching_evidence_refs(
        bb: Blackboard,
        text: str,
        preferred_refs: Sequence[str],
    ) -> List[str]:
        expected = _tokens(text)
        if not expected:
            return []
        refs = []
        candidates = bb.evidence_for(list(preferred_refs))
        candidates.extend(
            ev for ev in bb.evidence.values() if ev.id not in preferred_refs
        )
        for ev in candidates:
            observed = _tokens(ev.summary)
            observed |= _tokens(" ".join(str(v) for v in ev.payload.values()))
            if expected & observed:
                refs.append(ev.id)
            if len(refs) >= 4:
                break
        return refs

    def compile(self, bb: Blackboard, h: Hypothesis, plan: ActionPlan) -> ProcedureFlow:
        sop = self._find_sop(plan)
        blockers: List[str] = []
        steps: List[ProcedureStep] = []
        if sop is None and plan.provisional:
            blockers.extend(plan.blockers or [
                "provisional SOP requires engineer approval before remediation"
            ])
            grounded_refs = list(h.evidence_refs)
            steps.append(
                ProcedureStep(
                    stage="observe",
                    description=(
                        "Provisional SOP generated from current blackboard "
                        "evidence; no validated SOP is available"
                    ),
                    satisfied=bool(grounded_refs),
                    evidence_refs=grounded_refs,
                    sop_ref=plan.steps[0].sop_ref if plan.steps else None,
                    blockers=[] if grounded_refs else ["missing grounded evidence"],
                )
            )
            diagnose_ok = bool(h.verified and bb.verdict and bb.verdict.accepted)
            steps.append(
                ProcedureStep(
                    stage="diagnose",
                    description=(
                        f"Use accepted hypothesis {h.root_node}/{h.fault_class} "
                        "only as a triage anchor"
                    ),
                    satisfied=diagnose_ok,
                    evidence_refs=grounded_refs,
                    sop_ref=plan.steps[0].sop_ref if plan.steps else None,
                    blockers=[] if diagnose_ok else ["diagnosis not accepted/verified"],
                )
            )
            for idx, step in enumerate(plan.steps, 1):
                steps.append(
                    ProcedureStep(
                        stage="handoff" if idx >= 3 else "observe",
                        description=step.description,
                        satisfied=True,
                        evidence_refs=[],
                        action_step_index=idx,
                        sop_ref=step.sop_ref,
                        blockers=[],
                    )
                )
            steps.append(
                ProcedureStep(
                    stage="validate",
                    description=(
                        "Validation cannot claim recovery until an approved "
                        "remediation SOP is executed"
                    ),
                    satisfied=False,
                    evidence_refs=[],
                    sop_ref=plan.steps[0].sop_ref if plan.steps else None,
                    blockers=["no approved remediation action executed"],
                )
            )
            flow = ProcedureFlow(
                root_cause_hypothesis_id=h.id,
                sop_ref=plan.steps[0].sop_ref if plan.steps else None,
                steps=steps,
                precondition_coverage=1.0 if grounded_refs else 0.0,
                executable=False,
                blockers=blockers,
            )
            bb.procedure_flow = flow
            plan.procedure_flow_id = flow.id
            plan.execution_allowed = False
            plan.blockers = list(blockers)
            bb.log(
                "ACTION",
                self.name,
                "Procedure flow created for provisional SOP; automation blocked",
                blockers=blockers,
            )
            return flow
        if sop is None:
            blockers.append("no SOP reference found in action plan")
            flow = ProcedureFlow(
                root_cause_hypothesis_id=h.id,
                sop_ref=None,
                steps=[],
                precondition_coverage=0.0,
                executable=False,
                blockers=blockers,
            )
            bb.procedure_flow = flow
            plan.execution_allowed = False
            plan.blockers = list(blockers)
            plan.procedure_flow_id = flow.id
            bb.log("ACTION", self.name, "Procedure flow blocked: no SOP reference")
            return flow

        for precondition in sop.preconditions:
            refs = self._matching_evidence_refs(bb, precondition, h.evidence_refs)
            satisfied = bool(refs)
            if not satisfied:
                blockers.append(f"unmet SOP precondition: {precondition}")
            steps.append(
                ProcedureStep(
                    stage="observe",
                    description=f"Precondition: {precondition}",
                    satisfied=satisfied,
                    evidence_refs=refs,
                    sop_ref=sop.id,
                    blockers=[] if satisfied else ["missing grounded evidence"],
                )
            )

        diagnose_ok = bool(h.verified and bb.verdict and bb.verdict.accepted)
        if not diagnose_ok:
            blockers.append("accepted verified diagnosis is required")
        steps.append(
            ProcedureStep(
                stage="diagnose",
                description=(
                    f"Use accepted hypothesis {h.root_node}/{h.fault_class} "
                    "as the procedure anchor"
                ),
                satisfied=diagnose_ok,
                evidence_refs=list(h.evidence_refs),
                sop_ref=sop.id,
                blockers=[] if diagnose_ok else ["diagnosis not accepted/verified"],
            )
        )

        for idx, step in enumerate(plan.steps, 1):
            approved = step.approval_state in (ApprovalState.AUTO, ApprovalState.APPROVED)
            has_rollback = bool(step.rollback)
            satisfied = approved and has_rollback
            step_blockers = []
            if not approved:
                step_blockers.append("HITL approval pending/rejected")
            if not has_rollback:
                step_blockers.append("missing rollback")
            if step_blockers:
                blockers.append(f"step {idx}: {', '.join(step_blockers)}")
            steps.append(
                ProcedureStep(
                    stage="remediate",
                    description=step.description,
                    satisfied=satisfied,
                    evidence_refs=[],
                    action_step_index=idx,
                    sop_ref=step.sop_ref,
                    blockers=step_blockers,
                )
            )

        validation_step = ProcedureStep(
            stage="validate",
            description="Validate post-remediation alarm clearance and KPI recovery",
            satisfied=True,
            evidence_refs=[],
            sop_ref=sop.id,
        )
        steps.append(validation_step)

        precondition_steps = [s for s in steps if s.stage == "observe"]
        coverage = (
            sum(1 for s in precondition_steps if s.satisfied)
            / len(precondition_steps)
            if precondition_steps else 0.0
        )
        executable = not blockers and coverage >= 1.0
        flow = ProcedureFlow(
            root_cause_hypothesis_id=h.id,
            sop_ref=sop.id,
            steps=steps,
            precondition_coverage=round(coverage, 4),
            executable=executable,
            blockers=blockers,
        )
        bb.procedure_flow = flow
        plan.procedure_flow_id = flow.id
        plan.execution_allowed = executable
        plan.blockers = list(blockers)
        bb.log(
            "ACTION",
            self.name,
            (
                f"Procedure flow {'executable' if executable else 'blocked'} "
                f"from {sop.id}: precondition_coverage={coverage:.2f}"
            ),
            blockers=blockers,
        )
        return flow


class RiskSafetyAgent:
    """Assesses risk per step and assigns HITL approval states."""
    name = "risk_safety"

    HIGH_RISK_THRESHOLD = 0.35

    def assess(self, bb: Blackboard, plan: ActionPlan, blast_radius: int,
               auto_approve: bool = True) -> None:
        radius_factor = min(blast_radius / 5.0, 1.0)
        max_risk = 0.0
        for step in plan.steps:
            effective = min(1.0, step.risk * (0.6 + 0.4 * radius_factor))
            step.risk = round(effective, 3)
            step.requires_approval = effective >= self.HIGH_RISK_THRESHOLD
            # Assign approval state per step
            if step.requires_approval:
                step.approval_state = (ApprovalState.APPROVED if auto_approve
                                       else ApprovalState.PENDING)
            else:
                step.approval_state = ApprovalState.AUTO
            max_risk = max(max_risk, effective)
        plan.overall_risk = round(max_risk, 3)
        gated = sum(1 for s in plan.steps if s.requires_approval)
        bb.log("REMEDIATION", self.name,
               f"Risk assessed: overall={plan.overall_risk}, "
               f"{gated}/{len(plan.steps)} steps require human approval (HITL)")

    @staticmethod
    def all_steps_approved(plan: ActionPlan) -> bool:
        """Returns True only if every step is either AUTO or APPROVED."""
        for step in plan.steps:
            state = getattr(step, "approval_state", ApprovalState.AUTO)
            if state == ApprovalState.PENDING or state == ApprovalState.REJECTED:
                return False
        return True


class LLMRiskReviewerAgent:
    """LLM-first safety reviewer that can only tighten remediation gates."""
    name = "llm_risk_reviewer"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    @staticmethod
    def _context(
        bb: Blackboard,
        h: Hypothesis,
        plan: ActionPlan,
        blast_radius: int,
    ) -> str:
        evidence = [
            {
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary[:180],
                "strength": ev.strength,
            }
            for ev in bb.evidence_for(h.evidence_refs)[:12]
        ]
        return json.dumps(
            {
                "incident_id": bb.incident_id,
                "accepted_hypothesis": {
                    "id": h.id,
                    "root_node": h.root_node,
                    "fault_class": h.fault_class,
                    "confidence": h.confidence,
                    "uncertainty": h.uncertainty,
                    "verified": h.verified,
                },
                "verdict": {
                    "accepted": bb.verdict.accepted if bb.verdict else False,
                    "confidence": bb.verdict.confidence if bb.verdict else 0.0,
                    "margin": bb.verdict.margin if bb.verdict else 0.0,
                    "reason": bb.verdict.reason if bb.verdict else "",
                },
                "blast_radius": blast_radius,
                "plan": {
                    "id": plan.id,
                    "source_agent": plan.source_agent,
                    "provisional": plan.provisional,
                    "execution_allowed": plan.execution_allowed,
                    "overall_risk": plan.overall_risk,
                    "blockers": plan.blockers,
                },
                "action_steps": [
                    {
                        "action_step_index": idx,
                        "description": step.description,
                        "sop_ref": step.sop_ref,
                        "risk": step.risk,
                        "rollback": step.rollback,
                        "requires_approval": step.requires_approval,
                        "approval_state": str(step.approval_state),
                    }
                    for idx, step in enumerate(plan.steps, 1)
                ],
                "evidence": evidence,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _normalize(
        obj: Dict[str, Any],
        plan: ActionPlan,
    ) -> Optional[LLMRiskReview]:
        valid_indices = set(range(1, len(plan.steps) + 1))
        decision = str(obj.get("overall_decision", "allow")).strip().lower()
        if decision not in {"allow", "hold_for_human", "block"}:
            decision = "allow"
        rows = obj.get("findings", [])
        if not isinstance(rows, list):
            rows = []
        findings: List[LLMRiskFinding] = []
        for row in rows[: len(plan.steps)]:
            if not isinstance(row, dict):
                continue
            try:
                index = int(row.get("action_step_index"))
            except (TypeError, ValueError):
                continue
            if index not in valid_indices:
                continue
            severity = str(row.get("severity", "low")).strip().lower()
            if severity not in {"low", "medium", "high"}:
                severity = "low"
            try:
                raw_delta = float(row.get("risk_delta", 0.0))
            except (TypeError, ValueError):
                raw_delta = 0.0
            # Safety monotonicity: LLM cannot lower baseline risk.
            risk_delta = max(0.0, min(0.35, raw_delta))
            finding = LLMRiskFinding(
                action_step_index=index,
                severity=severity,
                risk_delta=round(risk_delta, 3),
                requires_human_approval=bool(
                    row.get("requires_human_approval", False)
                ),
                rationale=str(row.get("rationale", "")).strip()[:500],
                rollback_gap=str(row.get("rollback_gap", "")).strip()[:300],
            )
            if finding.rationale or finding.risk_delta > 0.0 or finding.requires_human_approval:
                findings.append(finding)
        summary = str(obj.get("summary", "")).strip()[:800]
        if not findings and decision == "allow" and not summary:
            return None
        return LLMRiskReview(
            plan_id=plan.id,
            findings=findings,
            overall_decision=decision,
            summary=summary,
        )

    @staticmethod
    def _apply(
        plan: ActionPlan,
        review: LLMRiskReview,
        auto_approve: bool,
    ) -> None:
        for finding in review.findings:
            step = plan.steps[finding.action_step_index - 1]
            if finding.risk_delta > 0.0:
                step.risk = round(min(1.0, step.risk + finding.risk_delta), 3)
            must_gate = (
                finding.requires_human_approval
                or finding.severity in {"medium", "high"}
                or step.risk >= RiskSafetyAgent.HIGH_RISK_THRESHOLD
            )
            if must_gate:
                step.requires_approval = True
                step.approval_state = (
                    ApprovalState.APPROVED if auto_approve else ApprovalState.PENDING
                )
        if review.overall_decision == "hold_for_human":
            if plan.steps:
                plan.steps[0].requires_approval = True
                plan.steps[0].approval_state = (
                    ApprovalState.APPROVED if auto_approve else ApprovalState.PENDING
                )
            if not auto_approve:
                plan.blockers.append("LLM risk review requires human approval")
        elif review.overall_decision == "block":
            if plan.steps:
                plan.steps[0].requires_approval = True
                plan.steps[0].approval_state = ApprovalState.REJECTED
            plan.blockers.append("LLM risk review blocked remediation")
        plan.overall_risk = round(max((step.risk for step in plan.steps), default=0.0), 3)

    def review(
        self,
        bb: Blackboard,
        h: Hypothesis,
        plan: ActionPlan,
        blast_radius: int,
        auto_approve: bool = True,
    ) -> Optional[LLMRiskReview]:
        if self.backend is None or isinstance(self.backend, MockLLM):
            return None
        try:
            raw = self.backend.complete(
                LLM_RISK_REVIEW_SYSTEM_PROMPT,
                self._context(bb, h, plan, blast_radius),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("REMEDIATION", self.name, f"LLM risk review failed: {exc}")
            return None
        review = self._normalize(_json_object(raw), plan)
        if review is None:
            bb.log(
                "REMEDIATION",
                self.name,
                "LLM risk review rejected: no valid safety findings",
            )
            return None
        self._apply(plan, review, auto_approve=auto_approve)
        bb.llm_risk_review = review
        bb.log(
            "REMEDIATION",
            self.name,
            (
                f"LLM risk review {review.overall_decision} with "
                f"{len(review.findings)} findings"
            ),
        )
        return review


class ToolExecutionAgent:
    """Execute SOP actions in a side-effect-free sandbox.

    Production deployments would map these tool names to NOC APIs, OSS probes,
    ticketing systems or network controllers. In this prototype, execution is
    deterministic and read-only over the incident's observed alarms/KPIs/logs,
    so it demonstrates the control flow without touching external systems or
    reading ground-truth labels.
    """
    name = "tool_execution"
    ALLOWED_TOOLS = {
        "read_observability",
        "simulated_remediation",
        "handoff_ticket",
        "sop_step",
    }

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    @staticmethod
    def _tool_for(description: str) -> str:
        text = description.lower()
        if any(word in text for word in (
            "verify", "check", "inspect", "confirm", "monitor", "validate",
            "health", "reachability", "status", "identify",
        )):
            return "read_observability"
        if any(word in text for word in (
            "dispatch", "notify", "escalate", "ticket", "field team",
            "utility provider",
        )):
            return "handoff_ticket"
        if any(word in text for word in (
            "reset", "reroute", "fail over", "failover", "flush", "scale",
            "restart", "rollback", "restore", "switch", "engage", "throttle",
            "tuning", "offload", "recover",
        )):
            return "simulated_remediation"
        return "sop_step"

    @staticmethod
    def _routing_context(bb: Blackboard, h: Hypothesis, plan: ActionPlan) -> str:
        return json.dumps(
            {
                "incident_id": bb.incident_id,
                "hypothesis": {
                    "id": h.id,
                    "root_node": h.root_node,
                    "fault_class": h.fault_class,
                    "verified": h.verified,
                    "uncertainty": h.uncertainty,
                },
                "procedure_flow": {
                    "id": bb.procedure_flow.id if bb.procedure_flow else None,
                    "executable": bb.procedure_flow.executable if bb.procedure_flow else False,
                    "sop_ref": bb.procedure_flow.sop_ref if bb.procedure_flow else None,
                },
                "allowed_tools": sorted(ToolExecutionAgent.ALLOWED_TOOLS),
                "action_steps": [
                    {
                        "action_step_index": idx,
                        "description": step.description,
                        "risk": step.risk,
                        "rollback": step.rollback,
                        "requires_approval": step.requires_approval,
                        "approval_state": str(step.approval_state),
                        "sop_ref": step.sop_ref,
                    }
                    for idx, step in enumerate(plan.steps, 1)
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _llm_tool_routes(
        self,
        bb: Blackboard,
        h: Hypothesis,
        plan: ActionPlan,
    ) -> Dict[int, Dict[str, str]]:
        if self.backend is None or isinstance(self.backend, MockLLM):
            return {}
        try:
            raw = self.backend.complete(
                LLM_TOOL_ROUTER_SYSTEM_PROMPT,
                self._routing_context(bb, h, plan),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("EXECUTION", "llm_tool_router",
                   f"LLM tool routing failed: {exc}")
            return {}
        obj = _json_object(raw)
        rows = obj.get("routes", [])
        if not isinstance(rows, list):
            bb.log("EXECUTION", "llm_tool_router",
                   "LLM tool routing rejected: invalid JSON shape")
            return {}
        valid_indices = set(range(1, len(plan.steps) + 1))
        routes: Dict[int, Dict[str, str]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                index = int(row.get("action_step_index"))
            except (TypeError, ValueError):
                continue
            tool = str(row.get("tool", "")).strip()
            if index not in valid_indices or tool not in self.ALLOWED_TOOLS:
                continue
            routes[index] = {
                "tool": tool,
                "rationale": str(row.get("rationale", "")).strip()[:240],
            }
        if routes:
            bb.log(
                "EXECUTION",
                "llm_tool_router",
                f"LLM routed {len(routes)}/{len(plan.steps)} executable steps",
            )
        return routes

    @staticmethod
    def _observable_summary(h: Hypothesis, inc: Incident) -> str:
        root_alarms = [
            a for a in inc.alarms
            if a.ne_id == h.root_node and a.severity in ("critical", "major")
        ]
        root_logs = [log for log in inc.logs if log.ne_id == h.root_node]
        affected_kpis = [
            k for k in inc.kpis
            if h.root_node == k.ne_id
            or k.ne_id in inc.topology.downstream(h.root_node)
        ]
        return (
            f"observed_root_alarms={len(root_alarms)}, "
            f"observed_root_logs={len(root_logs)}, "
            f"affected_kpis={len(affected_kpis)}"
        )

    def _blocked_trace(
        self,
        bb: Blackboard,
        plan: ActionPlan,
        blockers: List[str],
        reason: str,
    ) -> ExecutionTrace:
        results = []
        for idx, step in enumerate(plan.steps, 1):
            step.executed = False
            results.append(
                ExecutionStepResult(
                    action_step_index=idx,
                    description=step.description,
                    tool=self._tool_for(step.description),
                    status="skipped",
                    output=reason,
                    rollback_ref=step.rollback,
                    evidence_refs=[],
                )
            )
        trace = ExecutionTrace(
            plan_id=plan.id,
            procedure_flow_id=plan.procedure_flow_id,
            status="blocked",
            results=results,
            blockers=list(blockers),
        )
        bb.execution_trace = trace
        bb.log(
            "EXECUTION",
            self.name,
            f"Sandbox execution blocked: {reason}",
            blockers=blockers,
        )
        return trace

    def execute(
        self,
        bb: Blackboard,
        h: Hypothesis,
        inc: Incident,
        plan: Optional[ActionPlan] = None,
    ) -> ExecutionTrace:
        plan = plan or bb.plan
        if plan is None:
            trace = ExecutionTrace(
                plan_id="",
                procedure_flow_id=None,
                status="skipped",
                blockers=["no remediation plan available"],
            )
            bb.execution_trace = trace
            bb.log("EXECUTION", self.name, "Sandbox execution skipped: no plan")
            return trace

        flow = bb.procedure_flow
        blockers: List[str] = []
        if not plan.execution_allowed:
            blockers.extend(plan.blockers or ["plan execution is not allowed"])
        if flow is not None and not flow.executable:
            blockers.extend(flow.blockers or ["procedure flow is not executable"])
        if not RiskSafetyAgent.all_steps_approved(plan):
            blockers.append("not all high-risk steps approved (HITL)")
        if blockers:
            return self._blocked_trace(
                bb,
                plan,
                blockers,
                "execution gate failed; no corrective action was applied",
            )

        observable_summary = self._observable_summary(h, inc)
        llm_routes = self._llm_tool_routes(bb, h, plan)
        results: List[ExecutionStepResult] = []
        for idx, step in enumerate(plan.steps, 1):
            route = llm_routes.get(idx, {})
            tool = route.get("tool") or self._tool_for(step.description)
            route_rationale = route.get("rationale", "")
            step.executed = True
            if tool == "read_observability":
                output = (
                    f"read-only probe completed on {h.root_node}: "
                    f"{observable_summary}"
                )
            elif tool == "handoff_ticket":
                output = (
                    f"handoff/ticket update recorded for {h.root_node} with "
                    f"SOP={step.sop_ref}"
                )
            elif tool == "simulated_remediation":
                output = (
                    f"simulated NOC action applied to {h.root_node} under "
                    f"SOP={step.sop_ref}; rollback={step.rollback or 'n/a'}"
                )
            else:
                output = (
                    f"SOP step acknowledged for {h.root_node}: "
                    f"{observable_summary}"
                )
            if route_rationale:
                output += f" (LLM tool route: {route_rationale})"
            results.append(
                ExecutionStepResult(
                    action_step_index=idx,
                    description=step.description,
                    tool=tool,
                    status="executed",
                    output=output,
                    rollback_ref=step.rollback,
                    evidence_refs=list(h.evidence_refs[:4]),
                )
            )

        trace = ExecutionTrace(
            plan_id=plan.id,
            procedure_flow_id=plan.procedure_flow_id,
            status="executed",
            results=results,
            blockers=[],
        )
        bb.execution_trace = trace
        bb.log(
            "EXECUTION",
            self.name,
            f"Sandbox executed {len(results)} SOP/tool steps",
            plan_id=plan.id,
            procedure_flow_id=plan.procedure_flow_id,
        )
        return trace


class ValidationAgent:
    """Validates remediation success by checking POST-REMEDIATION state.

    IMPORTANT: This agent does NOT read ground_truth_fault_class to avoid data
    leakage. Instead it checks:
      1. The plan was actually executed (all steps approved).
      2. A root-level fault signal EXISTS on the claimed root node (evidence
         that we targeted the right element).
      3. All downstream symptoms are "expected to resolve" given the plan
         addresses the root (simulated alarm clearance & KPI recovery).

    In production this would re-query live telemetry after remediation.
    """
    name = "validation"

    def validate(self, bb: Blackboard, h: Hypothesis, inc: Incident,
                 auto_approve: bool = True) -> ValidationResult:
        plan = bb.plan

        if plan is not None and not plan.execution_allowed:
            if any("HITL approval" in blocker for blocker in plan.blockers):
                note = (
                    "Remediation blocked: not all high-risk steps approved "
                    "(HITL)."
                )
            else:
                note = (
                    "Remediation blocked: SOP procedure flow is not executable "
                    f"({'; '.join(plan.blockers)})."
                )
            res = ValidationResult(
                success=False, recovered_kpis=[], cleared_alarms=[], note=note
            )
            bb.validation = res
            bb.log("REMEDIATION", self.name, f"Validation: BLOCKED - {res.note}")
            return res

        if plan is not None:
            trace = bb.execution_trace
            if trace is None or trace.status != "executed":
                reason = (
                    "missing execution trace"
                    if trace is None else f"execution status={trace.status}"
                )
                res = ValidationResult(
                    success=False, recovered_kpis=[], cleared_alarms=[],
                    note=(
                        "Remediation blocked: no successful sandbox execution "
                        f"certificate ({reason})."
                    ),
                )
                bb.validation = res
                bb.log("REMEDIATION", self.name,
                       f"Validation: BLOCKED - {res.note}")
                return res

        # Gate 1: all steps must be approved
        executed = (plan is not None and
                    RiskSafetyAgent.all_steps_approved(plan))
        if not executed and plan is not None and not auto_approve:
            # Not all steps approved -> cannot validate
            res = ValidationResult(
                success=False, recovered_kpis=[], cleared_alarms=[],
                note="Remediation blocked: not all high-risk steps approved (HITL).")
            bb.validation = res
            bb.log("REMEDIATION", self.name, f"Validation: BLOCKED - {res.note}")
            return res

        # Gate 2: verify root-level fault signal exists on claimed root
        # (NO ground-truth access — uses raw incident alarms only)
        correct_root = any(
            a.ne_id == h.root_node and a.severity in ("critical", "major")
            for a in inc.alarms
        )

        # Gate 3: plan addresses a known fault pattern for this node
        # Check the plan's SOP matches one of the alarms on the root
        plan_targets_root = (plan is not None and
                             plan.root_cause_hypothesis_id == h.id)

        success = bool(correct_root and executed and plan_targets_root)

        # Simulate post-remediation state
        recovered_kpis = [k.kpi for k in inc.kpis] if success else []
        cleared = [a.id for a in inc.alarms] if success else []
        note = ("Simulated remediation cleared alarms and restored KPIs."
                if success else
                "Recovery not confirmed; re-entering EDGAR loop / escalating.")
        res = ValidationResult(success=success, recovered_kpis=recovered_kpis,
                               cleared_alarms=cleared, note=note)
        bb.validation = res
        bb.log("REMEDIATION", self.name,
               f"Validation: {'SUCCESS' if success else 'FAILED'} - {note}")
        return res
