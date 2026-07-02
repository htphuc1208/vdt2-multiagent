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
    if bb.knowledge_retrieval_audits:
        out.append("")
        out.append("--- KNOWLEDGE RETRIEVAL AUDIT (SOP/TICKET RAG) ---")
        for audit in bb.knowledge_retrieval_audits[-20:]:
            candidates = ",".join(
                f"{item.document_id}:{item.score:.3f}"
                for item in audit.candidates[:5]
            ) or "-"
            out.append(
                f"  {audit.document_type:<6} mode={audit.mode:<12} "
                f"latency={audit.latency_ms:.2f}ms redacted={audit.redacted} "
                f"source={audit.source_agent} candidates={candidates}"
            )
            if audit.fallback_reason:
                out.append(f"       fallback: {audit.fallback_reason}")
            if audit.reranker_reason:
                out.append(f"       reranker: {audit.reranker_reason}")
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
        out.append("--- TRIAGE VERDICT ---")
        out.append(f"  status={bb.triage_status}  conf={v.confidence:.3f}  "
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
                f"status={request.status} · "
                f"IG={request.expected_information_gain:.3f} · "
                f"{request.rationale}"
            )
    if bb.sop_recommendations:
        out.append("")
        out.append("--- SOP RECOMMENDATIONS (NOC review) ---")
        for item in bb.sop_recommendations:
            out.append(
                f"  {item['sop_id']} v{item['version']} "
                f"score={item['score']:.3f} · {item['title']}"
            )
            for step in item["recommended_steps"][:5]:
                out.append(f"       - {step}")
    if bb.llm_usage_audit:
        out.append("")
        out.append("--- LLM USAGE AUDIT ---")
        out.append(
            f"  active={bb.llm_usage_audit.active_count} "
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
        out.append("--- OPERATOR HANDOFF BRIEF (grounded) ---")
        for line in bb.operator_brief.splitlines():
            out.append(f"  {line}")
    out.append("=" * 72)
    return "\n".join(out)
