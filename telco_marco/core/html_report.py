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

    if bb.verdict:
        v = bb.verdict
        cls = "ok" if v.accepted else "warn"
        p.append(f"<h2>Verdict</h2><div class='card'><span class='{cls}'>"
                 f"{'ACCEPTED' if v.accepted else 'INCONCLUSIVE/ESCALATED'}</span> · "
                 f"conf={v.confidence:.3f} margin={v.margin:.3f}<br>{_esc(v.reason)}</div>")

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
        p.append("<h2>Remediation plan (SOP-grounded)</h2><table>"
                 "<tr><th>#</th><th>Step</th><th>SOP</th><th>Risk</th><th>Rollback</th></tr>")
        for j, s in enumerate(bb.plan.steps, 1):
            gate = " 🔒HITL" if s.requires_approval else ""
            p.append(f"<tr><td>{j}</td><td>{_esc(s.description)}{gate}</td>"
                     f"<td>{_esc(s.sop_ref)}</td><td>{s.risk}</td>"
                     f"<td>{_esc(s.rollback)}</td></tr>")
        p.append(f"</table><p>Overall risk: <b>{bb.plan.overall_risk}</b></p>")

    if bb.validation:
        cls = "ok" if bb.validation.success else "bad"
        p.append(f"<h2>Validation</h2><div class='card'><span class='{cls}'>"
                 f"{'SUCCESS' if bb.validation.success else 'FAILED'}</span> · "
                 f"{_esc(bb.validation.note)}</div>")

    p.append("</body></html>")
    return "".join(p)


def write_html(bb: Blackboard, path: str, inc=None) -> str:
    with open(path, "w") as f:
        f.write(render_html(bb, inc))
    return path
