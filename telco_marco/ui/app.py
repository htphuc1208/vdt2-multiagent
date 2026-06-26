"""TELCO-MARCO Streamlit demo UI.

Run with:
    streamlit run telco_marco/ui/app.py

Shows: incident selection -> EDGAR agent trace -> TACG symptom map -> hypothesis
debate & ranking (EWAC) -> SOP-grounded remediation plan + risk gating -> validation.
"""
from __future__ import annotations

import streamlit as st

from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.generator import SCENARIO_LIBRARY, IncidentGenerator

st.set_page_config(page_title="TELCO-MARCO", page_icon="🛰️", layout="wide")
st.title("🛰️ TELCO-MARCO")
st.caption("Telecom Multi-Agent Reasoning & Consensus Orchestration for Incident Troubleshooting")

# --- sidebar: scenario + controls -------------------------------------------
with st.sidebar:
    st.header("Incident")
    idx = st.selectbox(
        "Scenario", range(len(SCENARIO_LIBRARY)),
        format_func=lambda i: f"[{i}] {SCENARIO_LIBRARY[i][2]}")
    seed = st.slider("Random seed", 0, 999, 42)
    noise = st.slider("Distractor noise", 0, 6, 2)
    max_iter = st.slider("Max EDGAR iterations", 1, 4, 2)
    auto = st.checkbox("Auto-approve low-risk actions", value=True)
    run_btn = st.button("▶ Run EDGAR troubleshooting", type="primary")

st.markdown("""
**EDGAR loop:** Evidence → Diagnosis → Grounded Arbitration → Remediation & Validation
""")

if not run_btn and "result" not in st.session_state:
    st.info("Select an incident and press **Run**.")
    st.stop()

if run_btn:
    root, fclass, title = SCENARIO_LIBRARY[idx]
    inc = IncidentGenerator(seed=seed).generate(root, fclass, title=title, noise=noise)
    res = EDGAROrchestrator(max_iterations=max_iter, auto_approve=auto).run(inc)
    st.session_state["inc"] = inc
    st.session_state["result"] = res

inc = st.session_state["inc"]
res = st.session_state["result"]
bb = res.blackboard

# --- header -----------------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Incident", inc.incident_id)
c2.metric("Ground-truth root", inc.ground_truth_root)
c3.metric("Correct?", "✅" if res.correct_root else "❌",
          delta=f"fault: {'✅' if res.correct_fault_class else '❌'}")

# --- agent trace ------------------------------------------------------------
st.subheader("1 · Agent trace (EDGAR loop)")
phases = {}
for ev in bb.trace:
    color = {"EVIDENCE": "🟦", "DIAGNOSIS": "🟨",
             "GROUNDED_ARBITRATION": "🟧",
             "ACTION": "🟩", "REMEDIATION": "🟪",
             "START": "⬛"}.get(ev.phase, "⬜")
    st.text(f"{color} [{ev.phase:<20}] {ev.agent:<22} {ev.message}")

# --- evidence / data inventory ----------------------------------------------
st.subheader("2 · Collected evidence")
cols = st.columns(3)
with cols[0]:
    st.markdown("**Alarms**")
    for a in inc.alarms:
        sev = {"critical": "🔴", "major": "🟠", "minor": "🟡"}.get(a.severity, "⚪")
        st.text(f"{sev} {a.ne_id:<12} {a.alarm_type:<24} t={a.t}")
with cols[1]:
    st.markdown("**KPI anomalies**")
    for k in inc.kpis:
        if abs(k.deviation) > 0.2:
            st.text(f"📉 {k.ne_id:<12} {k.kpi:<24} {k.deviation:+.0%}")
with cols[2]:
    st.markdown("**Log signatures**")
    for lg in inc.logs:
        st.text(f"📝 {lg.ne_id:<12} {lg.severity:<6} {lg.template[:36]}")

# --- topology / TACG --------------------------------------------------------
st.subheader("3 · Topology & symptom anchoring (TACG)")
try:
    from telco_marco.core.visualize import tacg_to_svg
    if bb.tacg is not None:
        st.markdown(tacg_to_svg(bb), unsafe_allow_html=True)
except Exception as _e:
    st.caption(f"(graph render unavailable: {_e})")
ne_ids = list(inc.topology.elements)
sym = bb.tacg.symptom_nodes() if bb.tacg else set()
g = st.columns(len(ne_ids))
for col, nid in zip(g, ne_ids):
    ne = inc.topology.elements[nid]
    is_sym = nid in sym
    is_root = bb.verdict and bb.verdict.chosen_hypothesis_id and \
        bb.hypotheses[bb.verdict.chosen_hypothesis_id].root_node == nid
    label = ("🎯 " if is_root else ("⚠️ " if is_sym else "")) + nid
    col.markdown(f"**{label}**\n\n_{ne.domain}_{ne.ne_type}")
    if is_sym:
        for s in bb.tacg.symptoms.get(nid, [])[:2]:
            col.caption(s[:34])

# --- hypothesis debate & ranking --------------------------------------------
st.subheader("4 · Hypothesis debate & ranking (EWAC)")
for h in bb.ranked_hypotheses():
    rank = bb.ranked_hypotheses().index(h) + 1
    top = "🥇" if rank == 1 else f"#{rank}"
    v = "✅ verified" if h.verified else "⛔ unverified"
    with st.expander(f"{top}  {h.root_node}  ·  {h.fault_class}  ·  "
                     f"conf={h.confidence:.2f}  ·  U={h.uncertainty:.2f} · {v}"):
        st.markdown(f"_{h.statement}_")
        st.json(h.components)
        if h.rebuttals:
            st.markdown("**Defender rebuttals:**")
            for r in h.rebuttals:
                st.markdown(f"- ⚔️ {r}")
        if h.missing_evidence:
            st.markdown("**Missing decisive evidence:**")
            for item in h.missing_evidence:
                st.markdown(f"- 🔎 {item}")

# --- verdict ----------------------------------------------------------------
if bb.verdict:
    st.subheader("5 · Verdict")
    if bb.verdict.accepted:
        st.success(f"✅ **Accepted** {bb.hypotheses[bb.verdict.chosen_hypothesis_id].root_node} "
                   f"— {bb.verdict.reason}")
    else:
        st.warning(f"⚠️ **Inconclusive / escalated** — {bb.verdict.reason}")

# --- concurrent root-cause decomposition -----------------------------------
if bb.root_cause_set:
    st.subheader("5a · Multi-root decomposition")
    st.caption(
        "Independent verified branches detected. Split the incident or plan "
        "remediation per branch; no single-root action is auto-executed."
    )
    for i, component in enumerate(bb.root_cause_set.components, 1):
        affected = ", ".join(component.affected_nodes) or "root-only"
        st.markdown(
            f"**{i}. {component.root_node} · {component.fault_class}** "
            f"`conf={component.confidence:.2f}` "
            f"`U={component.uncertainty:.2f}`"
        )
        st.caption(
            f"{len(component.evidence_refs)} evidence items · "
            f"affected branch: {affected}"
        )

# --- active evidence acquisition -------------------------------------------
if bb.information_requests:
    st.subheader("5b · Active evidence requests")
    st.caption(
        "The system abstained safely and ranked the observations that would "
        "most reduce diagnostic uncertainty."
    )
    for request in bb.information_requests:
        kinds = " / ".join(kind.value for kind in request.evidence_kinds)
        state = "✅" if request.status == "fulfilled" else "⏳"
        st.markdown(
            f"{state} **P{request.priority} · {request.node_ref}** "
            f"`{kinds}` · information gain={request.expected_information_gain:.2f}"
        )
        st.caption(request.rationale)

# --- LLM debate transcript -------------------------------------------------
if getattr(bb, "debate_transcript", None):
    st.subheader("5c · LLM debate transcript (grounded)")
    st.code(bb.debate_transcript, language="text")

# --- remediation plan -------------------------------------------------------
if bb.plan:
    st.subheader("6 · Remediation plan (SOP-grounded)")
    for j, step in enumerate(bb.plan.steps, 1):
        gate = " 🔒 **HITL approval required**" if step.requires_approval else ""
        st.markdown(f"**{j}.** {step.description}  `(risk={step.risk})`{gate}")
        st.caption(f"SOP: {step.sop_ref} · rollback: {step.rollback}")
    st.metric("Overall risk", f"{bb.plan.overall_risk:.2f}")

# --- validation -------------------------------------------------------------
if bb.validation:
    st.subheader("7 · Validation")
    if bb.validation.success:
        st.success(f"✅ {bb.validation.note}")
    else:
        st.error(f"❌ {bb.validation.note}")
