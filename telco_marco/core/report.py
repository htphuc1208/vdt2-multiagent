"""Render an auditable troubleshooting report from a blackboard."""
from __future__ import annotations

from telco_marco.core.blackboard import Blackboard


def render_trace(bb: Blackboard) -> str:
    lines = []
    for ev in bb.trace:
        lines.append(f"  [{ev.phase:<20}] {ev.agent:<20} {ev.message}")
    return "\n".join(lines)


def render_report(bb: Blackboard, inc=None) -> str:
    out = []
    out.append("=" * 72)
    out.append(f"TELCO-MARCO REPORT  ·  incident {bb.incident_id}")
    out.append("=" * 72)
    if inc is not None:
        out.append(f"Title           : {inc.title}")
        if inc.ground_truth_root or inc.ground_truth_fault_class:
            roots = inc.ground_truth_roots or [inc.ground_truth_root]
            out.append(f"Ground truth    : roots={','.join(roots)} "
                       f"class={inc.ground_truth_fault_class}")
    out.append(f"Iterations      : {bb.iteration}")
    out.append(f"Evidence items  : {len(bb.evidence)}")
    out.append("")
    out.append("--- AGENT TRACE (EDGAR loop) ---")
    out.append(render_trace(bb))
    out.append("")
    out.append("--- HYPOTHESIS RANKING (EWAC) ---")
    for i, h in enumerate(bb.ranked_hypotheses(), 1):
        comp = " ".join(f"{k}={v}" for k, v in h.components.items())
        out.append(f"  {i}. {h.root_node:<10} [{h.fault_class}] "
                   f"conf={h.confidence:.3f}  ({comp})  verified={h.verified} "
                   f"uncertainty={h.uncertainty:.3f}")
        if h.rebuttals:
            out.append(f"       rebuttals: {'; '.join(h.rebuttals)}")
        if h.missing_evidence:
            out.append(f"       missing: {'; '.join(h.missing_evidence)}")
    out.append("")
    if bb.verdict:
        v = bb.verdict
        out.append("--- VERDICT ---")
        out.append(f"  accepted={v.accepted}  conf={v.confidence:.3f}  "
                   f"margin={v.margin:.3f}")
        out.append(f"  reason : {v.reason}")
    if bb.root_cause_set:
        out.append("")
        out.append("--- MULTI-ROOT DECOMPOSITION ---")
        out.append(
            f"  status={bb.root_cause_set.status} · "
            f"branches={len(bb.root_cause_set.components)}"
        )
        for i, component in enumerate(bb.root_cause_set.components, 1):
            affected = ",".join(component.affected_nodes) or "root-only"
            out.append(
                f"  {i}. {component.root_node} [{component.fault_class}] "
                f"conf={component.confidence:.3f} "
                f"U={component.uncertainty:.3f}"
            )
            out.append(
                f"       evidence={len(component.evidence_refs)} · "
                f"affected={affected}"
            )
    if bb.information_requests:
        out.append("")
        out.append("--- ACTIVE EVIDENCE REQUESTS ---")
        for request in bb.information_requests:
            kinds = "/".join(kind.value for kind in request.evidence_kinds)
            out.append(
                f"  P{request.priority} {request.node_ref:<12} [{kinds}] "
                f"IG={request.expected_information_gain:.3f} · "
                f"{request.rationale}"
            )
    if bb.plan:
        out.append("")
        out.append("--- REMEDIATION PLAN (SOP-grounded) ---")
        for j, s in enumerate(bb.plan.steps, 1):
            gate = " [HITL APPROVAL]" if s.requires_approval else ""
            out.append(f"  {j}. ({s.sop_ref}) {s.description} "
                       f"[risk={s.risk}]{gate}")
            out.append(f"       rollback: {s.rollback}")
        out.append(f"  overall risk: {bb.plan.overall_risk}")
    if bb.validation:
        out.append("")
        out.append("--- VALIDATION ---")
        out.append(f"  success={bb.validation.success} · {bb.validation.note}")
    out.append("=" * 72)
    return "\n".join(out)
