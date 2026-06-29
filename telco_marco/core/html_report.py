"""Pure-stdlib HTML report exporter (no external deps).

Produces a self-contained, shareable HTML artifact of an EDGAR run, so the demo
is viewable in any browser even when Streamlit is not installed.
"""
from __future__ import annotations

import html

from telco_marco.core.blackboard import Blackboard


_CSS = """
body{font-family:system-ui,Arial,sans-serif;margin:24px;background:#0f1419;color:#e6e6e6}
h1{color:#4ec9b0} h2{color:#dcdcaa;border-bottom:1px solid #333;padding-bottom:4px}
.card{background:#1b2027;border:1px solid #2a2f3a;border-radius:8px;padding:12px;margin:8px 0}
.trace{font-family:monospace;font-size:13px;white-space:pre;line-height:1.5}
.ok{color:#4ec9b0} .bad{color:#f48771} .warn{color:#dcdcaa}
.pill{display:inline-block;padding:2px 8px;border-radius:10px;background:#2a2f3a;margin:2px}
table{border-collapse:collapse;width:100%} td,th{border:1px solid #2a2f3a;padding:6px;text-align:left}
.gold{background:#2d2a1b}
"""


def _esc(x) -> str:
    return html.escape(str(x))


def render_html(bb: Blackboard, inc=None) -> str:
    p = ['<!doctype html><html><head><meta charset="utf-8">',
         f"<title>TELCO-MARCO {bb.incident_id}</title><style>{_CSS}</style></head><body>"]
    p.append(f"<h1>🛰️ TELCO-MARCO · {bb.incident_id}</h1>")
    if inc is not None:
        details = f'<div class="card"><b>{_esc(inc.title)}</b>'
        if inc.ground_truth_root or inc.ground_truth_fault_class:
            roots = inc.ground_truth_roots or [inc.ground_truth_root]
            details += (
                f"<br>Ground truth: roots=<code>{_esc(', '.join(roots))}</code> "
                f"class=<code>{_esc(inc.ground_truth_fault_class)}</code>"
            )
        p.append(details + "</div>")

    # Embedded TACG visualization (inline SVG, dependency-free)
    try:
        from telco_marco.core.visualize import tacg_to_svg
        if bb.tacg is not None:
            p.append("<h2>Topology-Aware Causal Graph</h2>")
            p.append(f'<div class="card">{tacg_to_svg(bb)}</div>')
    except Exception:
        pass

    p.append("<h2>EDGAR agent trace</h2><div class='card trace'>")
    for ev in bb.trace:
        p.append(f"[{_esc(ev.phase):<20}] {_esc(ev.agent):<22} {_esc(ev.message)}\n")
    p.append("</div>")

    if getattr(bb, "observation_profile", None):
        profile = bb.observation_profile
        span = profile.time_span or ["?", "?"]
        p.append("<h2>Time-aligned observation profile</h2>")
        p.append(
            f"<div class='card'>modalities={_esc(', '.join(profile.modality_set))} · "
            f"time span={_esc(span[0])}..{_esc(span[1])}</div>"
        )
        p.append("<table><tr><th>Node</th><th>Score</th><th>Role</th>"
                 "<th>Time</th><th>Modalities</th><th>Metric family</th>"
                 "<th>Downstream support</th></tr>")
        for node in profile.nodes[:8]:
            modalities = ", ".join(
                f"{kind}:{count}"
                for kind, count in node.modality_counts.items()
            )
            p.append(
                f"<tr><td><code>{_esc(node.node_ref)}</code></td>"
                f"<td>{node.fused_score:.3f}</td>"
                f"<td>{_esc(node.role_hint)}</td>"
                f"<td>{node.first_seen}..{node.last_seen}</td>"
                f"<td>{_esc(modalities)}</td>"
                f"<td>{_esc(node.dominant_metric_family or '-')}</td>"
                f"<td>{node.downstream_support:.3f}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "llm_observation_interpretation", None):
        interp = bb.llm_observation_interpretation
        p.append("<h2>LLM observation interpretation (bounded)</h2>")
        if interp.narrative:
            p.append(f"<div class='card'>{_esc(interp.narrative)}</div>")
        p.append("<table><tr><th>Node</th><th>Role</th><th>Confidence</th>"
                 "<th>Evidence</th><th>Rationale</th><th>Risk notes</th></tr>")
        for item in interp.candidates[:8]:
            refs = ", ".join(item.evidence_refs) if item.evidence_refs else "-"
            notes = "; ".join(item.risk_notes) if item.risk_notes else "-"
            p.append(
                f"<tr><td><code>{_esc(item.node_ref)}</code></td>"
                f"<td>{_esc(item.role_hint)}</td>"
                f"<td>{item.confidence:.3f}</td>"
                f"<td>{_esc(refs)}</td>"
                f"<td>{_esc(item.rationale)}</td>"
                f"<td>{_esc(notes)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "diagnostic_tool_audit", None):
        audit = bb.diagnostic_tool_audit
        p.append("<h2>Diagnostic tool audit (TAMO/FoA-style)</h2>")
        p.append(
            f"<div class='card'>tools={_esc(', '.join(audit.tool_names))}</div>"
        )
        p.append("<table><tr><th>Node</th><th>Root score</th>"
                 "<th>Fault class</th><th>Fault score</th><th>SOP</th>"
                 "<th>Coverage</th><th>Specificity</th><th>CF support</th>"
                 "<th>Evidence</th><th>Rationale</th></tr>")
        for candidate in audit.candidates[:8]:
            refs = ", ".join(candidate.evidence_refs[:6]) if candidate.evidence_refs else "-"
            sop = (
                f"{candidate.sop_ref}:{candidate.sop_score:.3f}"
                if candidate.sop_ref else "-"
            )
            p.append(
                f"<tr><td><code>{_esc(candidate.node_ref)}</code></td>"
                f"<td>{candidate.root_score:.3f}</td>"
                f"<td>{_esc(candidate.fault_class)}</td>"
                f"<td>{candidate.fault_score:.3f}</td>"
                f"<td>{_esc(sop)}</td>"
                f"<td>{candidate.causal_coverage:.3f}</td>"
                f"<td>{candidate.specificity:.3f}</td>"
                f"<td>{candidate.counterfactual_support:.3f}</td>"
                f"<td>{_esc(refs)}</td>"
                f"<td>{_esc(candidate.rationale)}</td></tr>"
            )
        p.append("</table>")

    p.append("<h2>Hypothesis ranking (EWAC)</h2><table>"
             "<tr><th>#</th><th>Root</th><th>Fault class</th><th>Conf</th>"
             "<th>Uncertainty</th><th>Components</th><th>Verified</th>"
             "<th>Rebuttals / missing evidence</th></tr>")
    for i, h in enumerate(bb.ranked_hypotheses(), 1):
        cls = "gold" if i == 1 else ""
        comp = " ".join(f"{k}={v}" for k, v in h.components.items())
        ver = '<span class="ok">yes</span>' if h.verified else '<span class="bad">no</span>'
        issues = list(h.rebuttals) + [f"Missing: {x}" for x in h.missing_evidence]
        reb = "<br>".join(_esc(r) for r in issues) or "—"
        p.append(f"<tr class='{cls}'><td>{i}</td><td><code>{_esc(h.root_node)}</code></td>"
                 f"<td>{_esc(h.fault_class)}</td><td>{h.confidence:.3f}</td>"
                 f"<td>{h.uncertainty:.3f}</td><td>{_esc(comp)}</td>"
                 f"<td>{ver}</td><td>{reb}</td></tr>")
    p.append("</table>")

    if getattr(bb, "debate_transcript", None):
        p.append("<h2>LLM Debate Transcript (grounded)</h2>")
        p.append(f'<div class="card trace">{_esc(bb.debate_transcript)}</div>')

    if getattr(bb, "llm_self_consistency", None):
        vote = bb.llm_self_consistency
        p.append("<h2>LLM self-consistency vote (bounded)</h2>")
        p.append(
            f"<div class='card'>samples valid="
            f"<b>{vote.samples_valid}/{vote.samples_requested}</b></div>"
        )
        p.append("<table><tr><th>Root</th><th>Fault class</th>"
                 "<th>Votes</th><th>Support</th><th>Mean confidence</th>"
                 "<th>Evidence</th><th>Rationale</th></tr>")
        for branch in vote.branches[:6]:
            refs = ", ".join(branch.evidence_refs[:6]) if branch.evidence_refs else "-"
            rationale = branch.rationales[0] if branch.rationales else ""
            p.append(
                f"<tr><td><code>{_esc(branch.root_node)}</code></td>"
                f"<td>{_esc(branch.fault_class)}</td>"
                f"<td>{branch.vote_count}</td>"
                f"<td>{branch.sample_support_rate:.3f}</td>"
                f"<td>{branch.mean_confidence:.3f}</td>"
                f"<td>{_esc(refs)}</td>"
                f"<td>{_esc(rationale)}</td></tr>"
            )
        p.append("</table>")

    if bb.verdict:
        v = bb.verdict
        cls = "ok" if v.accepted else "warn"
        p.append(f"<h2>Verdict</h2><div class='card'><span class='{cls}'>"
                 f"{'ACCEPTED' if v.accepted else 'INCONCLUSIVE/ESCALATED'}</span> · "
                 f"conf={v.confidence:.3f} margin={v.margin:.3f}<br>{_esc(v.reason)}</div>")

    if getattr(bb, "llm_arbitration_advice", None):
        p.append("<h2>LLM arbitration advice (bounded)</h2>")
        p.append("<table><tr><th>Rank</th><th>Hypothesis</th>"
                 "<th>Confidence</th><th>Evidence</th><th>Rationale</th>"
                 "<th>Risk notes</th></tr>")
        for rank in bb.llm_arbitration_advice.rankings:
            h = bb.hypotheses.get(rank.hypothesis_id)
            label = (
                f"{h.root_node} [{h.fault_class}]"
                if h else rank.hypothesis_id
            )
            refs = ", ".join(rank.evidence_refs) if rank.evidence_refs else "-"
            risks = "; ".join(rank.risk_notes) if rank.risk_notes else "-"
            p.append(
                f"<tr><td>#{rank.rank}</td><td>{_esc(label)}</td>"
                f"<td>{rank.confidence:.3f}</td><td>{_esc(refs)}</td>"
                f"<td>{_esc(rank.rationale)}</td><td>{_esc(risks)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "llm_counterfactual_audit", None):
        audit = bb.llm_counterfactual_audit
        p.append("<h2>LLM counterfactual audit (tightening-only)</h2>")
        p.append(
            f"<div class='card'>risk=<b>{audit.overall_risk:.2f}</b> · "
            f"robustness=<b>{audit.robustness_score:.2f}</b><br>"
            f"{_esc(audit.summary)}</div>"
        )
        p.append("<table><tr><th>Status</th><th>Hypothesis</th>"
                 "<th>ΔU</th><th>Evidence</th><th>Requests</th>"
                 "<th>Claim</th><th>Rationale</th></tr>")
        for check in audit.checks:
            h = bb.hypotheses.get(check.hypothesis_id)
            label = (
                f"{h.root_node} [{h.fault_class}]"
                if h else check.hypothesis_id
            )
            refs = ", ".join(check.evidence_refs) if check.evidence_refs else "-"
            reqs = (
                ", ".join(check.information_request_ids)
                if check.information_request_ids else "-"
            )
            cls = (
                "ok" if check.status == "passed"
                else "bad" if check.status == "contradicted"
                else "warn"
            )
            p.append(
                f"<tr><td><span class='{cls}'>{_esc(check.status)}</span></td>"
                f"<td>{_esc(label)}</td>"
                f"<td>{check.uncertainty_delta:.3f}</td>"
                f"<td>{_esc(refs)}</td>"
                f"<td>{_esc(reqs)}</td>"
                f"<td>{_esc(check.claim)}</td>"
                f"<td>{_esc(check.rationale)}</td></tr>"
            )
        p.append("</table>")

    llm_critiques = [
        argument for argument in bb.arguments
        if argument.source_agent == "llm_structured_critic"
    ]
    if llm_critiques:
        p.append("<h2>LLM structured critique (grounded)</h2>")
        p.append("<table><tr><th>Hypothesis</th><th>Stance</th>"
                 "<th>Evidence</th><th>Argument</th></tr>")
        for argument in llm_critiques:
            refs = ", ".join(argument.evidence_refs) if argument.evidence_refs else "-"
            p.append(
                f"<tr><td><code>{_esc(argument.hypothesis_id)}</code></td>"
                f"<td>{_esc(argument.stance)}</td>"
                f"<td>{_esc(refs)}</td>"
                f"<td>{_esc(argument.text)}</td></tr>"
            )
        p.append("</table>")

    if bb.root_cause_set:
        p.append("<h2>Multi-root decomposition</h2><table>"
                 "<tr><th>#</th><th>Root</th><th>Fault class</th>"
                 "<th>Confidence</th><th>Uncertainty</th><th>Evidence</th>"
                 "<th>Affected branch</th></tr>")
        for i, component in enumerate(bb.root_cause_set.components, 1):
            affected = ", ".join(component.affected_nodes) or "root-only"
            p.append(
                f"<tr><td>{i}</td><td><code>{_esc(component.root_node)}</code></td>"
                f"<td>{_esc(component.fault_class)}</td>"
                f"<td>{component.confidence:.3f}</td>"
                f"<td>{component.uncertainty:.3f}</td>"
                f"<td>{len(component.evidence_refs)}</td>"
                f"<td>{_esc(affected)}</td></tr>"
            )
        p.append("</table>")

    if bb.information_requests:
        p.append("<h2>Active evidence requests</h2><table>"
                 "<tr><th>Priority</th><th>Node</th><th>Modalities</th>"
                 "<th>Information gain</th><th>Rationale</th></tr>")
        for r in bb.information_requests:
            kinds = " / ".join(k.value for k in r.evidence_kinds)
            p.append(
                f"<tr><td>P{r.priority}</td><td><code>{_esc(r.node_ref)}</code></td>"
                f"<td>{_esc(kinds)}</td><td>{r.expected_information_gain:.3f}</td>"
                f"<td>{_esc(r.rationale)}</td></tr>"
            )
        p.append("</table>")

    if bb.plan:
        p.append("<h2>Remediation plan (SOP-grounded)</h2>")
        if bb.plan.provisional:
            p.append(
                f"<div class='card warn'><b>PROVISIONAL:</b> "
                f"{_esc(bb.plan.provisional_reason)}</div>"
            )
        p.append("<table>"
                 "<tr><th>#</th><th>Step</th><th>SOP</th><th>Risk</th><th>Rollback</th></tr>")
        for j, s in enumerate(bb.plan.steps, 1):
            gate = " 🔒HITL" if s.requires_approval else ""
            p.append(f"<tr><td>{j}</td><td>{_esc(s.description)}{gate}</td>"
                     f"<td>{_esc(s.sop_ref)}</td><td>{s.risk}</td>"
                     f"<td>{_esc(s.rollback)}</td></tr>")
        p.append(f"</table><p>Overall risk: <b>{bb.plan.overall_risk}</b></p>")

    if getattr(bb, "llm_risk_review", None):
        review = bb.llm_risk_review
        status = "ok" if review.overall_decision == "allow" else "warn" if review.overall_decision == "hold_for_human" else "bad"
        p.append("<h2>LLM risk review (tightening-only)</h2>")
        p.append(
            f"<div class='card'><span class='{status}'>"
            f"{_esc(review.overall_decision.upper())}</span> · "
            f"findings={len(review.findings)}<br>{_esc(review.summary)}</div>"
        )
        p.append("<table><tr><th>Step</th><th>Severity</th><th>Risk delta</th>"
                 "<th>HITL</th><th>Rationale</th><th>Rollback gap</th></tr>")
        for finding in review.findings:
            p.append(
                f"<tr><td>{finding.action_step_index}</td>"
                f"<td>{_esc(finding.severity)}</td>"
                f"<td>{finding.risk_delta:.3f}</td>"
                f"<td>{_esc(finding.requires_human_approval)}</td>"
                f"<td>{_esc(finding.rationale)}</td>"
                f"<td>{_esc(finding.rollback_gap or '-')}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "procedure_flow", None):
        flow = bb.procedure_flow
        status = "ok" if flow.executable else "bad"
        p.append("<h2>Procedure flow (SOP-constrained)</h2>")
        p.append(
            f"<div class='card'><span class='{status}'>"
            f"{'EXECUTABLE' if flow.executable else 'BLOCKED'}</span> · "
            f"SOP={_esc(flow.sop_ref)} · "
            f"precondition coverage={flow.precondition_coverage:.2f}</div>"
        )
        if flow.blockers:
            p.append(f"<p><b>Blockers:</b> {_esc('; '.join(flow.blockers))}</p>")
        p.append("<table><tr><th>Stage</th><th>Status</th><th>Description</th><th>Evidence</th></tr>")
        for step in flow.steps:
            status = "OK" if step.satisfied else "BLOCKED"
            refs = ", ".join(step.evidence_refs) if step.evidence_refs else "-"
            p.append(
                f"<tr><td>{_esc(step.stage)}</td><td>{status}</td>"
                f"<td>{_esc(step.description)}</td><td>{_esc(refs)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "execution_trace", None):
        trace = bb.execution_trace
        status = "ok" if trace.status == "executed" else "bad"
        p.append("<h2>Execution trace (sandboxed)</h2>")
        p.append(
            f"<div class='card'><span class='{status}'>"
            f"{_esc(trace.status.upper())}</span> · "
            f"plan=<code>{_esc(trace.plan_id or '-')}</code> · "
            f"flow=<code>{_esc(trace.procedure_flow_id or '-')}</code></div>"
        )
        if trace.blockers:
            p.append(f"<p><b>Blockers:</b> {_esc('; '.join(trace.blockers))}</p>")
        p.append("<table><tr><th>#</th><th>Status</th><th>Tool</th>"
                 "<th>Description</th><th>Output</th><th>Evidence</th></tr>")
        for result in trace.results:
            refs = ", ".join(result.evidence_refs) if result.evidence_refs else "-"
            p.append(
                f"<tr><td>{result.action_step_index}</td>"
                f"<td>{_esc(result.status)}</td>"
                f"<td>{_esc(result.tool)}</td>"
                f"<td>{_esc(result.description)}</td>"
                f"<td>{_esc(result.output)}</td>"
                f"<td>{_esc(refs)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "agent_chain_audit", None):
        audit = bb.agent_chain_audit
        status = "ok" if audit.passed else "bad"
        p.append("<h2>Agent-chain consensus audit</h2>")
        p.append(
            f"<div class='card'><span class='{status}'>"
            f"{'PASSED' if audit.passed else 'FAILED'}</span> · "
            f"{_esc(audit.root_node)} [{_esc(audit.fault_class)}] · "
            f"support={audit.support_rate:.2f} · "
            f"participation={audit.participation_rate:.2f}</div>"
        )
        p.append("<table><tr><th>Agent</th><th>Vote</th><th>Weight</th><th>Rationale</th></tr>")
        for vote in audit.votes:
            p.append(
                f"<tr><td>{_esc(vote.agent)}</td><td>{_esc(vote.vote)}</td>"
                f"<td>{vote.weight:.2f}</td><td>{_esc(vote.rationale)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "consensus_robustness_audit", None):
        audit = bb.consensus_robustness_audit
        status = "ok" if audit.stable_under_single_drop else "warn"
        p.append("<h2>Consensus robustness audit</h2>")
        p.append(
            f"<div class='card'><span class='{status}'>"
            f"single-drop stable={_esc(audit.stable_under_single_drop)}</span> · "
            f"single-flip stable={_esc(audit.stable_under_single_flip)} · "
            f"worst support={audit.worst_support_rate:.2f} · "
            f"worst participation={audit.worst_participation_rate:.2f}</div>"
        )
        p.append("<table><tr><th>Mode</th><th>Agent</th>"
                 "<th>Support</th><th>Participation</th><th>Passed</th></tr>")
        for perturbation in audit.perturbations[:12]:
            cls = "ok" if perturbation.passed else "warn"
            p.append(
                f"<tr><td>{_esc(perturbation.mode)}</td>"
                f"<td>{_esc(perturbation.agent)}</td>"
                f"<td>{perturbation.support_rate:.3f}</td>"
                f"<td>{perturbation.participation_rate:.3f}</td>"
                f"<td><span class='{cls}'>{_esc(perturbation.passed)}</span></td></tr>"
            )
        p.append("</table>")

    if bb.validation:
        cls = "ok" if bb.validation.success else "bad"
        p.append(f"<h2>Validation</h2><div class='card'><span class='{cls}'>"
                 f"{'SUCCESS' if bb.validation.success else 'FAILED'}</span> · "
                 f"{_esc(bb.validation.note)}</div>")

    if getattr(bb, "llm_usage_audit", None):
        audit = bb.llm_usage_audit
        p.append("<h2>LLM usage audit</h2>")
        p.append(
            f"<div class='card'>active=<b>{audit.active_count}</b> · "
            f"fallback=<b>{audit.fallback_count}</b> · "
            f"calls=<b>{audit.calls}</b><br>"
            f"tokens={audit.prompt_tokens}+{audit.completion_tokens} · "
            f"cost=${audit.estimated_cost_usd:.6f}<br>"
            f"GVL rejected={audit.gvl_rejected}/{audit.gvl_submitted} · "
            f"guardrail rejected={audit.guardrail_rejected}</div>"
        )
        p.append("<table><tr><th>Agent</th><th>Status</th><th>Role</th>"
                 "<th>Artifact</th><th>Guardrail</th></tr>")
        for item in audit.items:
            cls = "ok" if item.status == "active" else "warn" if item.status == "fallback" else ""
            p.append(
                f"<tr><td>{_esc(item.agent)}</td>"
                f"<td><span class='{cls}'>{_esc(item.status.upper())}</span></td>"
                f"<td>{_esc(item.role)}</td>"
                f"<td>{_esc(item.artifact or '-')}</td>"
                f"<td>{_esc(item.guardrail)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "sota_alignment_card", None):
        card = bb.sota_alignment_card
        p.append("<h2>SOTA alignment card</h2>")
        p.append(
            f"<div class='card'>readiness="
            f"<b>{card.readiness_score:.2f}</b></div>"
        )
        p.append("<table><tr><th>Direction</th><th>Status</th>"
                 "<th>Mechanism</th><th>Evidence</th><th>Caveat</th></tr>")
        for item in card.items:
            cls = "ok" if item.status == "present" else "warn" if item.status == "partial" else "bad"
            p.append(
                f"<tr><td>{_esc(item.direction)}</td>"
                f"<td><span class='{cls}'>{_esc(item.status.upper())}</span></td>"
                f"<td>{_esc(item.mechanism)}</td>"
                f"<td>{_esc('; '.join(item.evidence))}</td>"
                f"<td>{_esc(item.caveat)}</td></tr>"
            )
        p.append("</table>")

    if getattr(bb, "operator_brief", None):
        p.append("<h2>LLM Operator Brief (grounded)</h2>")
        p.append(f'<div class="card trace">{_esc(bb.operator_brief)}</div>')

    p.append("</body></html>")
    return "".join(p)


def write_html(bb: Blackboard, path: str, inc=None) -> str:
    with open(path, "w") as f:
        f.write(render_html(bb, inc))
    return path
