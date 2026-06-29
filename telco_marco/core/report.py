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
    if bb.observation_profile:
        out.append("")
        out.append("--- TIME-ALIGNED OBSERVATION PROFILE ---")
        profile = bb.observation_profile
        span = profile.time_span or ["?", "?"]
        out.append(
            f"  modalities={','.join(profile.modality_set)} "
            f"time_span={span[0]}..{span[1]}"
        )
        for node in profile.nodes[:8]:
            modalities = ",".join(
                f"{kind}:{count}"
                for kind, count in node.modality_counts.items()
            )
            out.append(
                f"  {node.node_ref:<12} score={node.fused_score:.3f} "
                f"role={node.role_hint:<9} t={node.first_seen}..{node.last_seen} "
                f"modalities={modalities} "
                f"metric={node.dominant_metric_family or '-'} "
                f"downstream={node.downstream_support:.3f}"
            )
    if bb.llm_observation_interpretation:
        out.append("")
        out.append("--- LLM OBSERVATION INTERPRETATION (bounded) ---")
        interp = bb.llm_observation_interpretation
        if interp.narrative:
            out.append(f"  {interp.narrative}")
        for item in interp.candidates[:8]:
            refs = ",".join(item.evidence_refs) if item.evidence_refs else "-"
            out.append(
                f"  {item.node_ref:<12} role={item.role_hint:<9} "
                f"conf={item.confidence:.3f} evidence={refs}"
            )
            if item.rationale:
                out.append(f"       {item.rationale}")
            if item.risk_notes:
                out.append(f"       risk: {'; '.join(item.risk_notes)}")
    if bb.diagnostic_tool_audit:
        out.append("")
        out.append("--- DIAGNOSTIC TOOL AUDIT (TAMO/FoA-style) ---")
        audit = bb.diagnostic_tool_audit
        out.append(f"  tools={','.join(audit.tool_names)}")
        for candidate in audit.candidates[:8]:
            refs = ",".join(candidate.evidence_refs[:6]) if candidate.evidence_refs else "-"
            out.append(
                f"  {candidate.node_ref:<12} root={candidate.root_score:.3f} "
                f"fault={candidate.fault_class}:{candidate.fault_score:.3f} "
                f"sop={candidate.sop_ref or '-'}:{candidate.sop_score:.3f} "
                f"cov={candidate.causal_coverage:.3f} "
                f"spec={candidate.specificity:.3f} "
                f"cf={candidate.counterfactual_support:.3f} evidence={refs}"
            )
            out.append(f"       {candidate.rationale}")
    if bb.llm_self_consistency:
        out.append("")
        out.append("--- LLM SELF-CONSISTENCY VOTE (bounded) ---")
        vote = bb.llm_self_consistency
        out.append(
            f"  samples_valid={vote.samples_valid}/{vote.samples_requested}"
        )
        for branch in vote.branches[:6]:
            refs = ",".join(branch.evidence_refs[:6]) if branch.evidence_refs else "-"
            out.append(
                f"  {branch.root_node:<12} [{branch.fault_class}] "
                f"votes={branch.vote_count} "
                f"support={branch.sample_support_rate:.3f} "
                f"mean_conf={branch.mean_confidence:.3f} evidence={refs}"
            )
            if branch.rationales:
                out.append(f"       {branch.rationales[0]}")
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
    if bb.llm_arbitration_advice:
        out.append("")
        out.append("--- LLM ARBITRATION ADVICE (bounded) ---")
        for rank in bb.llm_arbitration_advice.rankings:
            h = bb.hypotheses.get(rank.hypothesis_id)
            root = h.root_node if h else rank.hypothesis_id
            fault = h.fault_class if h else "-"
            refs = ",".join(rank.evidence_refs) if rank.evidence_refs else "-"
            out.append(
                f"  #{rank.rank} {root} [{fault}] "
                f"conf={rank.confidence:.3f} evidence={refs}"
            )
            out.append(f"       {rank.rationale}")
            if rank.risk_notes:
                out.append(f"       risk: {'; '.join(rank.risk_notes)}")
    if bb.llm_counterfactual_audit:
        out.append("")
        out.append("--- LLM COUNTERFACTUAL AUDIT (tightening-only) ---")
        audit = bb.llm_counterfactual_audit
        out.append(
            f"  risk={audit.overall_risk:.3f} "
            f"robustness={audit.robustness_score:.3f} · {audit.summary}"
        )
        for check in audit.checks:
            h = bb.hypotheses.get(check.hypothesis_id)
            label = (
                f"{h.root_node} [{h.fault_class}]"
                if h else check.hypothesis_id
            )
            refs = ",".join(check.evidence_refs) if check.evidence_refs else "-"
            reqs = (
                ",".join(check.information_request_ids)
                if check.information_request_ids else "-"
            )
            out.append(
                f"  {check.status:<14} {label} "
                f"ΔU={check.uncertainty_delta:.3f} evidence={refs} "
                f"requests={reqs}"
            )
            out.append(f"       {check.claim}")
            out.append(f"       {check.rationale}")
    llm_critiques = [
        argument for argument in bb.arguments
        if argument.source_agent == "llm_structured_critic"
    ]
    if llm_critiques:
        out.append("")
        out.append("--- LLM STRUCTURED CRITIQUE (grounded) ---")
        for argument in llm_critiques:
            refs = ",".join(argument.evidence_refs) if argument.evidence_refs else "-"
            out.append(
                f"  [{argument.stance:<9}] {argument.hypothesis_id} "
                f"evidence={refs}"
            )
            out.append(f"       {argument.text}")
    if bb.agent_chain_audit:
        out.append("")
        out.append("--- AGENT-CHAIN CONSENSUS AUDIT ---")
        audit = bb.agent_chain_audit
        out.append(
            f"  root={audit.root_node} [{audit.fault_class}] "
            f"support={audit.support_rate:.3f} "
            f"participation={audit.participation_rate:.3f} "
            f"passed={audit.passed}"
        )
        for vote in audit.votes:
            out.append(
                f"  - {vote.agent:<20} {vote.vote:<7} "
                f"w={vote.weight:.2f} · {vote.rationale}"
            )
    if bb.consensus_robustness_audit:
        out.append("")
        out.append("--- CONSENSUS ROBUSTNESS AUDIT (single-agent stress) ---")
        audit = bb.consensus_robustness_audit
        out.append(
            f"  drop_stable={audit.stable_under_single_drop} "
            f"flip_stable={audit.stable_under_single_flip} "
            f"worst_support={audit.worst_support_rate:.3f} "
            f"worst_participation={audit.worst_participation_rate:.3f}"
        )
        for p in audit.perturbations[:8]:
            out.append(
                f"  - {p.mode:<4} {p.agent:<20} "
                f"support={p.support_rate:.3f} "
                f"participation={p.participation_rate:.3f} "
                f"passed={p.passed}"
            )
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
        if bb.plan.provisional:
            out.append(
                f"  PROVISIONAL: {bb.plan.provisional_reason}"
            )
        for j, s in enumerate(bb.plan.steps, 1):
            gate = " [HITL APPROVAL]" if s.requires_approval else ""
            out.append(f"  {j}. ({s.sop_ref}) {s.description} "
                       f"[risk={s.risk}]{gate}")
            out.append(f"       rollback: {s.rollback}")
        out.append(f"  overall risk: {bb.plan.overall_risk}")
    if bb.llm_risk_review:
        out.append("")
        out.append("--- LLM RISK REVIEW (tightening-only) ---")
        review = bb.llm_risk_review
        out.append(
            f"  decision={review.overall_decision} "
            f"findings={len(review.findings)} · {review.summary}"
        )
        for finding in review.findings:
            out.append(
                f"  step {finding.action_step_index}: {finding.severity} "
                f"+risk={finding.risk_delta:.3f} "
                f"HITL={finding.requires_human_approval}"
            )
            out.append(f"       {finding.rationale}")
            if finding.rollback_gap:
                out.append(f"       rollback gap: {finding.rollback_gap}")
    if bb.procedure_flow:
        out.append("")
        out.append("--- PROCEDURE FLOW (SOP-constrained) ---")
        flow = bb.procedure_flow
        out.append(
            f"  sop={flow.sop_ref} executable={flow.executable} "
            f"precondition_coverage={flow.precondition_coverage:.3f}"
        )
        if flow.blockers:
            out.append(f"  blockers: {'; '.join(flow.blockers)}")
        for step in flow.steps:
            refs = ",".join(step.evidence_refs) if step.evidence_refs else "-"
            status = "OK" if step.satisfied else "BLOCKED"
            out.append(
                f"  [{step.stage:<9}] {status:<7} {step.description} "
                f"(evidence={refs})"
            )
    if bb.execution_trace:
        out.append("")
        out.append("--- EXECUTION TRACE (sandboxed) ---")
        trace = bb.execution_trace
        out.append(
            f"  status={trace.status} plan={trace.plan_id or '-'} "
            f"flow={trace.procedure_flow_id or '-'}"
        )
        if trace.blockers:
            out.append(f"  blockers: {'; '.join(trace.blockers)}")
        for result in trace.results:
            refs = ",".join(result.evidence_refs) if result.evidence_refs else "-"
            out.append(
                f"  {result.action_step_index}. {result.status:<8} "
                f"tool={result.tool:<22} evidence={refs}"
            )
            out.append(f"       {result.output}")
    if bb.validation:
        out.append("")
        out.append("--- VALIDATION ---")
        out.append(f"  success={bb.validation.success} · {bb.validation.note}")
    if bb.llm_usage_audit:
        out.append("")
        out.append("--- LLM USAGE AUDIT ---")
        out.append(
            f"  active={bb.llm_usage_audit.active_count} "
            f"fallback={bb.llm_usage_audit.fallback_count} "
            f"calls={bb.llm_usage_audit.calls} "
            f"tokens={bb.llm_usage_audit.prompt_tokens}+"
            f"{bb.llm_usage_audit.completion_tokens} "
            f"cost=${bb.llm_usage_audit.estimated_cost_usd:.6f}"
        )
        out.append(
            f"  GVL rejected={bb.llm_usage_audit.gvl_rejected}/"
            f"{bb.llm_usage_audit.gvl_submitted} "
            f"guardrail rejected={bb.llm_usage_audit.guardrail_rejected}"
        )
        for item in bb.llm_usage_audit.items:
            out.append(
                f"  - {item.agent}: {item.status.upper()} · {item.role}"
            )
            out.append(f"      artifact: {item.artifact or '-'}")
            out.append(f"      guardrail: {item.guardrail}")
    if bb.sota_alignment_card:
        out.append("")
        out.append("--- SOTA ALIGNMENT CARD ---")
        out.append(f"  readiness={bb.sota_alignment_card.readiness_score:.3f}")
        for item in bb.sota_alignment_card.items:
            out.append(
                f"  - {item.direction}: {item.status.upper()} · "
                f"{item.mechanism}"
            )
            if item.evidence:
                out.append(f"      evidence: {'; '.join(item.evidence)}")
            if item.caveat:
                out.append(f"      caveat: {item.caveat}")
    if bb.operator_brief:
        out.append("")
        out.append("--- LLM OPERATOR BRIEF (grounded) ---")
        for line in bb.operator_brief.splitlines():
            out.append(f"  {line}")
    out.append("=" * 72)
    return "\n".join(out)
