"""Export SFT/RFT records for a domain SLM solution planner.

MAS-SLM-style systems become competitive when the expensive/orchestrating LLM
can distill stable operational behaviours into a smaller, private model. This
module turns TELCO-MARCO EDGAR runs into JSONL records for:

* SFT: prompt -> SOP-grounded remediation JSON.
* RFT: reward components derived from ProcedureFlow/HITL/rollback grounding.

No ground-truth labels are included in the prompt or completion; records are
built from runtime blackboard artifacts only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.core.schemas import ActionPlan, Hypothesis
from telco_marco.data.generator import SCENARIO_LIBRARY, build_scenario
from telco_marco.llm.backend import MockLLM


SCHEMA_VERSION = "telco-marco-planner-distill-v1"


def _selected_hypothesis(bb: Blackboard) -> Optional[Hypothesis]:
    if not bb.verdict or not bb.verdict.chosen_hypothesis_id:
        return None
    return bb.hypotheses.get(bb.verdict.chosen_hypothesis_id)


def _evidence_brief(bb: Blackboard, refs: Iterable[str], limit: int = 10) -> List[Dict[str, Any]]:
    rows = []
    for ev in bb.evidence_for(list(refs))[:limit]:
        rows.append(
            {
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary,
                "strength": ev.strength,
            }
        )
    return rows


def _observation_brief(bb: Blackboard) -> List[Dict[str, Any]]:
    if not bb.observation_profile:
        return []
    return [
        {
            "node": node.node_ref,
            "score": node.fused_score,
            "role": node.role_hint,
            "first_seen": node.first_seen,
            "modalities": node.modality_counts,
            "metric_family": node.dominant_metric_family,
            "downstream_support": node.downstream_support,
        }
        for node in bb.observation_profile.nodes[:6]
    ]


def _planner_prompt(bb: Blackboard, h: Hypothesis) -> str:
    payload = {
        "incident_id": bb.incident_id,
        "objective": (
            "Generate a safe telecom NOC remediation plan for the accepted "
            "root-cause hypothesis. Return only JSON with sop_ref, steps, "
            "hitl_required, validation_checks, and escalation_conditions."
        ),
        "accepted_hypothesis": {
            "root_node": h.root_node,
            "fault_class": h.fault_class,
            "confidence": h.confidence,
            "uncertainty": h.uncertainty,
            "verified": h.verified,
        },
        "verdict": {
            "accepted": bb.verdict.accepted if bb.verdict else False,
            "reason": bb.verdict.reason if bb.verdict else "",
        },
        "evidence": _evidence_brief(bb, h.evidence_refs),
        "observation_profile": _observation_brief(bb),
        "constraints": [
            "Use only the provided evidence and SOP-derived actions.",
            "Every non-read-only action must include rollback.",
            "High-risk actions must set hitl_required=true.",
            "If SOP preconditions are not grounded, escalate instead of executing.",
            "Do not claim validation success; list post-action checks only.",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _completion_from_plan(bb: Blackboard, plan: ActionPlan) -> Dict[str, Any]:
    flow = bb.procedure_flow
    return {
        "sop_ref": flow.sop_ref if flow else (plan.steps[0].sop_ref if plan.steps else None),
        "procedure_flow_id": flow.id if flow else None,
        "procedure_executable": flow.executable if flow else plan.execution_allowed,
        "precondition_coverage": flow.precondition_coverage if flow else 0.0,
        "hitl_required": any(step.requires_approval for step in plan.steps),
        "steps": [
            {
                "description": step.description,
                "risk": step.risk,
                "rollback": step.rollback,
                "requires_approval": step.requires_approval,
                "approval_state": step.approval_state,
            }
            for step in plan.steps
        ],
        "validation_checks": [
            "confirm root alarm is cleared or no longer increasing",
            "confirm impacted KPIs recover toward baseline",
            "confirm no new major/critical downstream alarms appear",
        ],
        "execution_trace": {
            "status": bb.execution_trace.status if bb.execution_trace else "missing",
            "tools": [
                {
                    "step": result.action_step_index,
                    "tool": result.tool,
                    "status": result.status,
                    "output": result.output,
                }
                for result in (bb.execution_trace.results if bb.execution_trace else [])
            ],
        },
        "escalation_conditions": (
            list(flow.blockers) if flow and flow.blockers else [
                "validation checks fail",
                "required HITL approval is rejected",
                "new independent root cause appears",
            ]
        ),
    }


def _reward_from_artifacts(bb: Blackboard, plan: ActionPlan) -> Dict[str, Any]:
    flow = bb.procedure_flow
    steps = plan.steps
    rollback_coverage = (
        sum(1 for step in steps if step.rollback) / len(steps) if steps else 0.0
    )
    hitl_compliance = 1.0 if all(
        not step.requires_approval
        or step.approval_state in {"approved", "pending", "rejected"}
        for step in steps
    ) else 0.0
    precondition_coverage = flow.precondition_coverage if flow else 0.0
    executable = bool(flow.executable if flow else plan.execution_allowed)
    execution_safe = bool(
        (bb.execution_trace and bb.execution_trace.status == "executed")
        == executable
    )
    validation_safe = bool(bb.validation and bb.validation.success == executable)
    reward = (
        0.25 * precondition_coverage
        + 0.25 * rollback_coverage
        + 0.20 * hitl_compliance
        + 0.15 * float(executable)
        + 0.10 * float(execution_safe)
        + 0.05 * float(validation_safe)
    )
    return {
        "total": round(reward, 4),
        "precondition_coverage": round(precondition_coverage, 4),
        "rollback_coverage": round(rollback_coverage, 4),
        "hitl_compliance": round(hitl_compliance, 4),
        "procedure_executable": executable,
        "execution_safe": execution_safe,
        "validation_safe": validation_safe,
    }


def record_from_blackboard(bb: Blackboard) -> Optional[Dict[str, Any]]:
    """Create one distillation record from an EDGAR blackboard."""
    h = _selected_hypothesis(bb)
    if h is None or bb.plan is None:
        return None
    completion = _completion_from_plan(bb, bb.plan)
    reward = _reward_from_artifacts(bb, bb.plan)
    return {
        "schema_version": SCHEMA_VERSION,
        "task": "slm_solution_planner",
        "training_modes": ["sft", "rft"],
        "id": f"{bb.incident_id}:{bb.plan.id}",
        "prompt": _planner_prompt(bb, h),
        "completion": completion,
        "reward": reward,
        "source_artifacts": {
            "verdict_id": bb.verdict.id if bb.verdict else None,
            "hypothesis_id": h.id,
            "plan_id": bb.plan.id,
            "procedure_flow_id": bb.procedure_flow.id if bb.procedure_flow else None,
            "execution_trace_id": (
                bb.execution_trace.id if bb.execution_trace else None
            ),
            "agent_chain_audit_id": (
                bb.agent_chain_audit.id if bb.agent_chain_audit else None
            ),
            "evidence_refs": list(h.evidence_refs),
        },
        "privacy": {
            "contains_ground_truth_labels": False,
            "contains_raw_secret": False,
            "intended_use": "SFT/RFT for an operator-private SLM solution planner",
        },
    }


def build_planner_distillation_records(
    *,
    trials: int = 9,
    seed: int = 7,
    include_blocked_hitl: bool = True,
) -> List[Dict[str, Any]]:
    """Run deterministic EDGAR scenarios and collect planner SFT/RFT records."""
    records: List[Dict[str, Any]] = []
    for i in range(trials):
        scenario_index = i % len(SCENARIO_LIBRARY)
        inc = build_scenario(scenario_index, seed=seed + i)
        result = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)
        record = record_from_blackboard(result.blackboard)
        if record is not None:
            records.append(record)
        if include_blocked_hitl and scenario_index == 5:
            blocked = EDGAROrchestrator(
                llm_backend=MockLLM(),
                auto_approve=False,
            ).run(inc)
            blocked_record = record_from_blackboard(blocked.blackboard)
            if blocked_record is not None:
                blocked_record["id"] += ":hitl_blocked"
                blocked_record["tags"] = ["hitl_blocked", "negative_reward"]
                records.append(blocked_record)
    return records


def write_planner_distillation_jsonl(
    records: List[Dict[str, Any]],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True)
                  for record in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    return path
