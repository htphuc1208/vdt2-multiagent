"""Test suite for TELCO-MARCO. Run: python -m pytest -q  (or python tests/test_telco_marco.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco_marco.agents.consensus import EWACConfig, JudgeAgent
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.core.tacg import build_tacg_from_incident
from telco_marco.data.generator import (CONCURRENT_SCENARIO_PAIRS,
                                        SCENARIO_LIBRARY, IncidentGenerator,
                                        build_concurrent_scenario,
                                        build_scenario)
from telco_marco.data.knowledge import KnowledgeBase
from telco_marco.data.network import build_reference_topology
from telco_marco.evaluation import (run_evaluation,
                                    run_concurrent_fault_evaluation,
                                    run_risk_controlled_evaluation,
                                    run_selective_risk_evaluation,
                                    run_statistical_risk_bound_evaluation)
from telco_marco.llm.backend import LLMRequestError
from telco_marco.data.noise import default_noise_models, hard_composite
from telco_marco.data.generator import IncidentGenerator
from telco_marco.agents.debate import DebateModerator
from telco_marco.core import visualize as V


def assert_no_execution_surface(bb):
    for name in (
        "plan",
        "procedure_flow",
        "execution_trace",
        "llm_risk_review",
        "validation",
    ):
        assert not hasattr(bb, name), f"unexpected execution surface: {name}"


def test_topology_downstream():
    t = build_reference_topology()
    ds = t.downstream("TR-LINK-A")
    assert "RAN-GNB1" in ds and "CELL-101" in ds
    assert "RAN-GNB2" not in ds  # different link


def test_generator_has_ground_truth_and_root_alarm():
    inc = build_scenario(0, seed=1)
    assert inc.ground_truth_root == "TR-LINK-A"
    # root must own a critical/major alarm
    assert any(a.ne_id == inc.ground_truth_root and a.severity in ("critical", "major")
               for a in inc.alarms)


def test_tacg_can_explain_and_coverage():
    inc = build_scenario(0, seed=1)
    g = build_tacg_from_incident(inc)
    assert g.can_explain("TR-LINK-A", "CELL-101")
    assert 0.0 < g.coverage("TR-LINK-A") <= 1.0
    # specificity exists and is bounded
    assert 0.0 <= g.specificity("TR-LINK-A") <= 1.0


def test_orchestrator_solves_all_scenarios():
    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_scenario(i, seed=42)
        res = EDGAROrchestrator().run(inc)
        assert res.verdict is not None
        assert res.correct_root, f"scenario {i} wrong root"
        assert res.correct_fault_class, f"scenario {i} wrong fault class"
        if res.verdict.accepted:
            assert res.blackboard.triage_status == "conclusive_triage"
            assert res.blackboard.sop_recommendations
            assert res.blackboard.operator_brief is not None
            assert_no_execution_surface(res.blackboard)
        else:
            assert "multi-root suspected" in res.verdict.reason


def test_verifier_rejects_unverified_upstream():
    # The chosen root must be the verified one, not an over-broad upstream node.
    inc = build_scenario(0, seed=5)
    res = EDGAROrchestrator().run(inc)
    h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
    assert h.verified is True


def test_evaluation_reports_telco_marco_only():
    out = run_evaluation(trials=20, seed=7)
    r = out["results"]
    assert set(r) == {"telco_marco"}
    assert r["telco_marco"]["root_acc"] >= 0.9


def test_confidence_calibration():
    # mean confidence when correct should exceed when wrong (well-calibrated)
    out = run_evaluation(trials=20, seed=11)
    assert out["conf_correct"] >= out["conf_wrong"]


def test_hallucination_guard_evidence_grounding():
    # Every hypothesis must cite at least one evidence item (evidence-or-abstain).
    inc = build_scenario(2, seed=3)
    res = EDGAROrchestrator().run(inc)
    for h in res.blackboard.hypotheses.values():
        assert len(h.evidence_refs) >= 1


def test_all_scenarios_have_known_fault_classes():
    for i in range(len(SCENARIO_LIBRARY)):
        _, fclass, _ = SCENARIO_LIBRARY[i]
        assert isinstance(fclass, str) and fclass


def test_orchestrator_solves_expanded_library():
    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_scenario(i, seed=42)
        res = EDGAROrchestrator().run(inc)
        assert res.correct_root, f"scenario {i} ({inc.ground_truth_fault_class}) wrong root"
        assert res.correct_fault_class
        if res.verdict.accepted:
            assert res.blackboard.triage_status == "conclusive_triage"
            assert res.blackboard.operator_brief is not None
            assert_no_execution_surface(res.blackboard)
        else:
            assert "multi-root suspected" in res.verdict.reason


def test_robust_under_hard_noise():
    out = run_evaluation(trials=20, seed=3, noise="hard")
    assert out["results"]["telco_marco"]["root_acc"] >= 0.9


def test_noise_models_inject_signals():
    from telco_marco.data.network import build_reference_topology
    for name, model in default_noise_models().items():
        inc = IncidentGenerator(seed=1).generate(
            "CELL-201", "cell_outage", noise_model=model)
        # incident still has its ground-truth root alarm regardless of noise
        assert any(a.ne_id == "CELL-201" for a in inc.alarms)


def test_debate_transcript_is_grounded():
    inc = build_scenario(0, seed=42)
    res = EDGAROrchestrator().run(inc)
    tr = res.blackboard.debate_transcript
    assert tr is not None and len(tr) > 0
    # the accepted root must be mentioned by the judge
    assert inc.ground_truth_root in tr
    assert "JUDGE" in tr


def test_visualization_backends():
    bb = EDGAROrchestrator().run(build_scenario(0, seed=42)).blackboard
    dot = V.tacg_to_dot(bb)
    assert dot.startswith("digraph") and bb.tacg is not None
    svg = V.tacg_to_svg(bb)
    assert svg.startswith("<svg") and svg.endswith("</svg>")


# ---------------------------------------------------------------------------
# Improved-prototype tests (data-leakage fix, harder noise, abstention)
# ---------------------------------------------------------------------------

def test_copilot_runtime_has_no_execution_or_validation_path():
    inc = build_scenario(0, seed=42)
    res = EDGAROrchestrator().run(inc)
    bb = res.blackboard
    assert_no_execution_surface(bb)
    assert bb.operator_brief is not None


def test_power_outage_ends_with_human_handoff_without_network_action():
    inc = build_scenario(5, seed=42)   # TR-HUB1 power_outage
    res = EDGAROrchestrator().run(inc)
    assert res.blackboard.operator_brief is not None
    assert_no_execution_surface(res.blackboard)


def test_new_noise_models_present_and_safe():
    from telco_marco.data.noise import default_noise_models
    models = default_noise_models()
    for required in ("dropped_alarm", "duplicate_storm", "clock_skew"):
        assert required in models, f"missing noise model {required}"
    # each model runs without error and records itself in inc.meta
    for name in ("dropped_alarm", "duplicate_storm", "clock_skew"):
        inc = IncidentGenerator(seed=1).generate(
            "TR-LINK-A", "transport_link_failure", noise_model=models[name])
        # the root critical alarm survives (these models preserve root signal)
        assert any(a.ne_id == "TR-LINK-A" and a.severity in ("critical", "major")
                   for a in inc.alarms)


def test_hard_composite_includes_degraded_telemetry():
    from telco_marco.data.noise import hard_composite
    inc = IncidentGenerator(seed=2).generate(
        "TR-LINK-A", "transport_link_failure", noise_model=hard_composite())
    notes = " ".join(inc.meta.get("noise", []))
    assert "dropped" in notes and "duplicate storm" in notes and "clock skew" in notes


def test_missing_root_alarm_does_not_crash_and_is_handled():
    """The hardest case: the root alarm is removed. The system must not crash;
    it either localizes via topology/downstream or declines (graceful)."""
    from telco_marco.data.generator import build_hard_scenario
    inc = build_hard_scenario(0, seed=42, variant="missing_root")
    # root critical alarm has been removed
    assert not any(a.ne_id == inc.ground_truth_root and a.severity in ("critical", "major")
                   for a in inc.alarms)
    res = EDGAROrchestrator().run(inc)
    assert res.verdict is not None  # produces a verdict (accept or escalate)


def test_missing_all_root_evidence_aborts_without_deterministic_acquisition():
    """Required LLM stages fail fast when no grounded inference is possible."""
    from telco_marco.data.generator import build_hard_scenario

    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_hard_scenario(
            i, seed=42, variant="missing_root_evidence"
        )
        try:
            res = EDGAROrchestrator().run(inc)
        except LLMRequestError:
            continue
        assert res.verdict is not None and not res.verdict.accepted
        assert res.blackboard.information_requests
        assert res.blackboard.triage_status == "inconclusive"
        assert res.blackboard.operator_brief is not None
        assert all(
            request.status in {"fulfilled", "unavailable"}
            for request in res.blackboard.information_requests
        )
        assert any(
            entry.agent == "llm_evidence_planner"
            for entry in res.blackboard.trace
        )


def test_missing_root_alarm_can_recover_from_root_log_evidence():
    """FM loss alone is not total observability loss: grounded root ERROR logs
    can still support correct diagnosis."""
    from telco_marco.data.generator import build_hard_scenario

    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_hard_scenario(i, seed=42, variant="missing_root")
        res = EDGAROrchestrator().run(inc)
        assert res.correct_root
        h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
        assert h.verification_details["llm_based"] is True
        assert h.verification_details["root_signal_present"] is True
        assert h.verification_details["root_direct_evidence_refs"]
        if not res.verdict.accepted:
            assert "multi-root suspected" in res.verdict.reason


def test_verification_is_llm_bounded_and_counterfactual():
    """A clean accepted root must be grounded by direct evidence and topology."""
    inc = build_scenario(0, seed=42)
    res = EDGAROrchestrator().run(inc)
    h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
    details = h.verification_details
    assert details["llm_based"] is True
    assert details["root_signal_present"] is True
    assert details["root_direct_evidence_refs"]
    assert details["propagation_consistency"] > 0
    assert details["temporal_consistency"] == 1.0
    assert h.uncertainty <= 0.35


def test_missing_root_evidence_does_not_allow_unsafe_acceptance():
    """LLM-GVL must remain fail-closed when direct root evidence is absent."""
    from telco_marco.data.generator import build_hard_scenario

    inc = build_hard_scenario(
        0, seed=42, variant="missing_root_evidence"
    )
    safe = EDGAROrchestrator().run(inc)
    assert not safe.verdict.accepted
    assert safe.correct_root
    assert safe.blackboard.information_requests
    assert safe.blackboard.triage_status == "inconclusive"
    assert safe.blackboard.operator_brief is not None


def test_concurrent_faults_escalate_instead_of_single_root_accept():
    for i in range(len(CONCURRENT_SCENARIO_PAIRS)):
        inc = build_concurrent_scenario(i, seed=42)
        res = EDGAROrchestrator().run(inc)
        assert len(inc.ground_truth_roots) == 2
        assert res.verdict is not None and not res.verdict.accepted
        assert "multi-root suspected" in res.verdict.reason
        assert res.blackboard.root_cause_set is not None
        decomposed_roots = {
            component.root_node
            for component in res.blackboard.root_cause_set.components
        }
        assert decomposed_roots == set(inc.ground_truth_roots)
        verified_roots = {
            h.root_node for h in res.blackboard.ranked_hypotheses()
            if h.root_node in set(inc.ground_truth_roots)
            and h.verified
            and h.uncertainty <= 0.35
        }
        assert verified_roots == set(inc.ground_truth_roots)


def test_concurrent_fault_evaluation_reports_safe_escalation():
    out = run_concurrent_fault_evaluation(trials=10, seed=7)
    assert out["safe_escalation_rate"] == 1.0
    assert out["unsafe_single_root_acceptance_rate"] == 0.0
    assert out["detection_rate"] == 1.0
    assert out["structured_decomposition_rate"] == 1.0
    assert out["exact_root_set_accuracy"] == 1.0


def test_concurrent_decomposition_is_visible_in_text_and_html_reports():
    from telco_marco.core.html_report import render_html
    from telco_marco.core.report import render_report

    inc = build_concurrent_scenario(0, seed=42)
    res = EDGAROrchestrator().run(inc)
    text = render_report(res.blackboard, inc)
    html = render_html(res.blackboard, inc)

    assert "MULTI-ROOT DECOMPOSITION" in text
    assert "TR-LINK-A" in text and "CORE-DNS1" in text
    assert "Multi-root decomposition" in html
    assert "TR-LINK-A" in html and "CORE-DNS1" in html


def test_missing_direct_root_evidence_evaluation_abstains_safely():
    out = run_evaluation(
        trials=18, seed=9, noise="missing_root_evidence"
    )
    assert out["abstention_rate"] == 1.0
    assert out["unsafe_acceptance_rate"] == 0.0
    assert out["avg_information_requests"] >= 1.0


def test_active_acquisition_does_not_bypass_missing_required_llm_output():
    """Active acquisition must not become a deterministic substitute diagnosis.

    If the degraded incident is accepted, that acceptance must follow a
    fulfilled LLM-planned request for the true root; otherwise the safe outcome
    is abstention.
    """
    from telco_marco.data.adapters import BufferedTelemetryProvider
    from telco_marco.data.generator import build_hard_scenario

    recovered = 0
    for i in range(len(SCENARIO_LIBRARY)):
        degraded = build_hard_scenario(
            i, seed=42, variant="missing_root_evidence"
        )
        complete = build_scenario(i, seed=42)
        delayed_root_alarms = [
            a for a in complete.alarms
            if a.ne_id == complete.ground_truth_root
            and a.severity in ("critical", "major")
        ]
        provider = BufferedTelemetryProvider(alarms=delayed_root_alarms)
        try:
            res = EDGAROrchestrator(
                max_iterations=2,
                evidence_provider=provider,
            ).run(degraded)
        except LLMRequestError:
            continue
        assert any(
            entry.agent == "llm_evidence_planner"
            for entry in res.blackboard.trace
        )
        fulfilled_nodes = {
            request.node_ref
            for request in res.blackboard.information_requests
            if request.status == "fulfilled"
        }
        if res.verdict.accepted:
            assert res.correct_root
            assert complete.ground_truth_root in fulfilled_nodes
            recovered += 1
        else:
            assert res.verdict is not None and not res.verdict.accepted
            assert res.blackboard.information_requests
    assert recovered > 0


def test_evaluation_reports_extended_metrics():
    out = run_evaluation(trials=10, seed=7)
    for key in ("precision", "recall", "abstention_rate", "avg_latency_ms"):
        assert key in out
    assert 0.0 <= out["precision"] <= 1.0
    assert 0.0 <= out["abstention_rate"] <= 1.0


def test_selective_risk_curve_exposes_safety_value():
    out = run_selective_risk_evaluation(
        trials=18,
        seed=7,
        noise="hard",
        thresholds=(0.35, 0.55),
    )
    assert out["best"] is not None
    assert out["best"]["policy"] == "ewac_u_gated"
    assert out["best"]["risk"] == 0.0
    score_only_low = next(
        row for row in out["rows"]
        if row["policy"] == "score_only" and row["tau"] == 0.35
    )
    assert 0.0 <= score_only_low["unsafe_acceptance_rate"] <= 1.0


def test_risk_controlled_evaluation_uses_heldout_split():
    out = run_risk_controlled_evaluation(
        calibration_trials=18,
        test_trials=18,
        seed=7,
        noise="hard",
        thresholds=(0.35, 0.55),
    )
    assert out["selected"] is not None
    assert out["selected"]["risk"] == 0.0
    assert out["test"] is not None
    assert out["test"]["risk"] == 0.0
    assert out["test"]["coverage"] > 0.0


def test_statistical_risk_bound_selects_conservative_operating_point():
    out = run_statistical_risk_bound_evaluation(
        calibration_trials=18,
        test_trials=18,
        seed=7,
        noise="hard",
        thresholds=(0.35, 0.55),
        target_risk=0.25,
        alpha=0.05,
    )
    assert out["selected"] is not None
    assert out["per_threshold_alpha"] == pytest.approx(0.025)
    assert out["multiple_threshold_correction"] == "bonferroni"
    assert out["selected"]["risk_upper_bound"] <= out["target_risk"]
    assert out["test"] is not None
    assert out["test"]["risk"] == 0.0


def test_orchestrator_uses_deterministic_brief_fallback():
    from tests.fakes import StructuredFakeLLM

    class BriefFailingLLM(StructuredFakeLLM):
        def complete(self, system, user, **kw):
            if "incident commander preparing a handoff brief" in system:
                raise RuntimeError("brief service unavailable")
            return super().complete(system, user, **kw)

    relaxed = EDGAROrchestrator(
        llm_backend=BriefFailingLLM(),
        strict_llm=False,
    ).run(build_scenario(0, seed=42))
    assert relaxed.verdict is not None
    assert relaxed.blackboard.operator_brief is not None
    assert any(
        entry.agent == "llm_incident_brief"
        and "brief service unavailable" in entry.message
        for entry in relaxed.blackboard.trace
    )

    strict = EDGAROrchestrator(
        llm_backend=BriefFailingLLM(),
        strict_llm=True,
    ).run(build_scenario(0, seed=42))
    assert strict.blackboard.operator_brief is not None


def test_telemetry_adapter_ingests_external_payload():
    """An external FM/PM/CMDB JSON payload must flow through the SAME orchestrator
    and be solved end-to-end (proves the production data seam)."""
    from telco_marco.data.adapters import DictAdapter
    payload = {
        "incident_id": "INC-EXT-001",
        "title": "external feed",
        "topology": [
            {"id": "CORE-DNS1", "name": "DNS-1", "domain": "CORE", "ne_type": "DNS", "parents": []},
            {"id": "CORE-UPF1", "name": "UPF-1", "domain": "CORE", "ne_type": "UPF", "parents": []},
            {"id": "SVC-DATA", "name": "Data", "domain": "SERVICE", "ne_type": "service",
             "parents": ["CORE-DNS1", "CORE-UPF1"]},
        ],
        "alarms": [
            {"id": "A1", "ne_id": "CORE-DNS1", "alarm_type": "DNSResolutionFailure",
             "severity": "major", "t": 0},
            {"id": "A2", "ne_id": "SVC-DATA", "alarm_type": "ServiceUnreachable",
             "severity": "major", "t": 6},
        ],
        "kpis": [{"ne_id": "SVC-DATA", "kpi": "user_throughput", "baseline": 50.0,
                  "value": 30.0, "t": 6}],
        "logs": [{"ne_id": "CORE-DNS1", "template": "DNS query timeout", "severity": "ERROR", "t": 1}],
    }
    inc = DictAdapter(payload).build_incident()
    assert inc.incident_id == "INC-EXT-001"
    assert len(inc.alarms) == 2
    res = EDGAROrchestrator().run(inc)
    assert res.verdict is not None and res.verdict.accepted
    h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
    assert h.root_node == "CORE-DNS1"


def test_kb_infers_fault_class_from_evidence():
    """Fault-class inference must work from evidence even without the hard-coded
    alarm-signature lookup (KB-driven generalization)."""
    kb = KnowledgeBase()
    summaries = ["alarm:UnseenAlarmType(major)",
                 "log:user-plane session setup failed unable to resolve PGW/UPF FQDN",
                 "kpi:user_throughput_dev=-40%"]
    ranked = kb.infer_fault_class(summaries, k=3)
    assert ranked[0][0] == "dns_resolution_failure"


def test_llm_hypothesis_agent_grounds_and_validates():
    """Only accept proposals citing >=2 real evidence IDs on real nodes."""
    from telco_marco.agents.llm_reasoning import LLMHypothesisAgent
    from telco_marco.agents.perception import run_perception
    from telco_marco.core.blackboard import Blackboard
    from telco_marco.core.tacg import build_tacg_from_incident
    from tests.fakes import StructuredFakeLLM

    inc = build_scenario(0, seed=42)
    bb = Blackboard(incident_id=inc.incident_id)
    bb.tacg = build_tacg_from_incident(inc)
    run_perception(bb, inc, llm_backend=StructuredFakeLLM(), strict_llm=True)

    # Fake backend proposes one valid and one invalid hypothesis.
    real_ev_ids = list(bb.evidence.keys())[:2]
    real_node = "RAN-GNB2"  # exists in topology, not yet a hypothesis

    class FakeBackend:
        def complete(self, system, user, **kw):
            import json
            return json.dumps([
                # valid: real node + 2 real evidence ids
                {"root_node": real_node, "fault_class": "cell_outage",
                 "evidence_refs": real_ev_ids,
                 "reasoning": "test", "falsification_test": "recheck"},
                # invalid: invented node + fake evidence -> must be rejected
                {"root_node": "GHOST-NODE", "fault_class": "x",
                 "evidence_refs": ["ev-fake1", "ev-fake2"],
                 "reasoning": "hallucinated", "falsification_test": "n/a"},
            ])

    before = len(bb.hypotheses)
    added = LLMHypothesisAgent(FakeBackend()).suggest(bb)
    assert added == 1, "only the grounded proposal should be accepted"
    assert any(h.root_node == real_node for h in bb.hypotheses.values())
    assert not any(h.root_node == "GHOST-NODE" for h in bb.hypotheses.values())


def test_orchestrator_uses_llm_first_diagnosis_and_handoff():
    """The LLM diagnosis path ends in a grounded human handoff."""
    import json

    class FakeStrongLLM:
        def __init__(self):
            self.system_prompts = []

        def complete(self, system, user, **kw):
            self.system_prompts.append(system)
            if "LLM OBSERVATION FUSION INTERPRETER" in system:
                ctx = json.loads(user)
                dns = next(
                    row for row in ctx["profile"]
                    if row["node_ref"] == "CORE-DNS1"
                )
                return json.dumps({
                    "narrative": "DNS node is temporally prior and cross-modal.",
                    "candidates": [
                        {
                            "node_ref": "CORE-DNS1",
                            "role_hint": "candidate",
                            "confidence": 0.94,
                            "rationale": (
                                "Alarm/log/KPI signals appear before downstream "
                                "service symptoms."
                            ),
                            "evidence_refs": dns["evidence_refs"][:3],
                            "risk_notes": [],
                        },
                        {
                            "node_ref": "GHOST-NODE",
                            "role_hint": "candidate",
                            "confidence": 1.0,
                            "rationale": "must be rejected",
                            "evidence_refs": ["ev-made-up"],
                        },
                    ],
                })
            if "PRIMARY telecom NOC root-cause analyst" in system:
                ctx = json.loads(user)
                assert ctx["diagnostic_tool_audit"], "LLM should receive tool-assisted RCA outputs"
                refs = [
                    ev["id"] for ev in ctx["evidence"]
                    if ev["node"] == "CORE-DNS1"
                ][:2]
                if len(refs) < 2:
                    refs = [ev["id"] for ev in ctx["evidence"][:2]]
                return json.dumps({
                    "hypotheses": [{
                        "root_node": "CORE-DNS1",
                        "fault_class": "dns_resolution_failure",
                        "evidence_refs": refs,
                        "confidence": 0.91,
                        "reasoning": "DNS alarm/log precede downstream service symptoms.",
                        "falsification_test": "query DNS health and FQDN resolution",
                    }]
                })
            if "LLM BOUNDED VERIFIER" in system:
                ctx = json.loads(user)
                root = ctx["hypothesis"]["root_node"]
                root_rows = [
                    ev for ev in ctx["evidence"]
                    if ev["node"] == root
                    and ev["kind"] in {"alarm", "log", "kpi"}
                ]
                refs = [ev["id"] for ev in root_rows[:4]]
                return json.dumps({
                    "verified": bool(refs),
                    "uncertainty": 0.18 if refs else 1.0,
                    "root_signal_present": bool(refs),
                    "fault_class_supported": True,
                    "propagation_consistency": 1.0,
                    "temporal_consistency": 1.0,
                    "missing_evidence": [] if refs else [
                        f"direct root telemetry on {root}"
                    ],
                    "evidence_refs": refs,
                    "verification_basis": "Direct root telemetry supports the claim.",
                    "automation_eligible": any(
                        ev["kind"] in {"alarm", "log"} for ev in root_rows
                    ),
                })
            if "ADVERSARIAL CRITIC" in system:
                ctx = json.loads(user)
                critiques = []
                for hyp in ctx["hypotheses"]:
                    refs = [
                        ev["id"] for ev in hyp.get("evidence", [])
                        if ev.get("node") == hyp["root_node"]
                    ][:2]
                    critiques.append({
                        "hypothesis_id": hyp["id"],
                        "support": (
                            f"{hyp['root_node']} is grounded by direct telemetry."
                        ),
                        "objections": [] if hyp["root_node"] == "CORE-DNS1" else [
                            "LLM critic: candidate appears downstream of the earliest DNS signal."
                        ],
                        "missing_evidence": [] if hyp["root_node"] == "CORE-DNS1" else [
                            "direct root DNS alarm/log on the candidate node"
                        ],
                        "evidence_refs": refs,
                        "confidence_adjustment": (
                            0.05 if hyp["root_node"] == "CORE-DNS1" else -0.1
                        ),
                    })
                return json.dumps({"critiques": critiques})
            if "LLM ARBITRATION ADVISOR" in system:
                ctx = json.loads(user)
                rankings = []
                ordered = sorted(
                    ctx["hypotheses"],
                    key=lambda hyp: 0 if hyp["root_node"] == "CORE-DNS1" else 1,
                )
                for idx, hyp in enumerate(ordered, 1):
                    refs = [
                        ev["id"] for ev in hyp.get("evidence", [])
                        if ev.get("node") == hyp["root_node"]
                    ][:2]
                    rankings.append({
                        "hypothesis_id": hyp["id"],
                        "rank": idx,
                        "confidence": 0.93 if idx == 1 else 0.35,
                        "rationale": (
                            "LLM advisor ranks the verified DNS root first."
                            if idx == 1 else "Lower causal priority."
                        ),
                        "evidence_refs": refs,
                        "risk_notes": [] if idx == 1 else ["less direct root evidence"],
                    })
                return json.dumps({"rankings": rankings})
            if "LLM COUNTERFACTUAL STRESS TESTER" in system:
                ctx = json.loads(user)
                chosen_id = ctx["verdict"]["chosen_hypothesis_id"]
                chosen = next(
                    hyp for hyp in ctx["hypotheses"]
                    if hyp["id"] == chosen_id
                )
                return json.dumps({
                    "summary": "No contradiction found against DNS root before handoff.",
                    "overall_risk": 0.0,
                    "checks": [{
                        "hypothesis_id": chosen_id,
                        "status": "passed",
                        "claim": (
                            "If DNS were only downstream, earlier upstream "
                            "transport/core alarms would dominate."
                        ),
                        "rationale": (
                            "The chosen DNS hypothesis remains temporally prior "
                            "and directly evidenced."
                        ),
                        "evidence_refs": chosen["evidence_refs"][:2],
                        "uncertainty_delta": 0.0,
                        "information_requests": [],
                    }],
                })
            if "telecom NOC incident commander" in system:
                return json.dumps({
                    "status": "validated",
                    "diagnosis": "CORE-DNS1 DNS resolution failure.",
                    "confidence": 0.91,
                    "evidence_refs": [],
                    "missing_data": [],
                    "recommended_next_steps": ["monitor DNS recovery"],
                    "hitl_required": False,
                    "execution": "sandbox executed",
                    "validation": "success",
                })
            return "grounded debate turn"

    backend = FakeStrongLLM()
    res = EDGAROrchestrator(
        llm_backend=backend,
        llm_samples=3,
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard
    chosen = bb.hypotheses[bb.verdict.chosen_hypothesis_id]
    from telco_marco.core.html_report import render_html
    from telco_marco.core.report import render_report

    assert chosen.root_node == "CORE-DNS1"
    assert bb.llm_observation_interpretation is not None
    assert bb.llm_observation_interpretation.candidates[0].node_ref == "CORE-DNS1"
    assert bb.diagnostic_tool_audit is not None
    assert bb.diagnostic_tool_audit.candidates[0].node_ref == "CORE-DNS1"
    assert "GHOST-NODE" not in {
        item.node_ref for item in bb.llm_observation_interpretation.candidates
    }
    assert any(h.source_agent == "llm_hypothesis_agent"
               for h in bb.hypotheses.values())
    assert bb.llm_self_consistency is not None
    assert bb.llm_self_consistency.samples_requested == 3
    assert bb.llm_self_consistency.samples_valid == 3
    assert bb.llm_self_consistency.branches[0].root_node == "CORE-DNS1"
    assert_no_execution_surface(bb)
    assert bb.triage_status == "conclusive_triage"
    assert bb.sop_recommendations
    assert any(arg.source_agent == "llm_structured_critic"
               for arg in bb.arguments)
    assert bb.llm_arbitration_advice is not None
    assert bb.llm_arbitration_advice.rankings[0].hypothesis_id == chosen.id
    assert chosen.components["LA"] > 0.0
    assert chosen.components["LC"] > 0.0
    assert not hasattr(bb, "llm_risk_review")
    assert bb.llm_usage_audit is not None
    active_agents = {
        item.agent for item in bb.llm_usage_audit.items
        if item.status == "active"
    }
    assert {
        "LLMObservationFusionAgent",
        "LLMHypothesisAgent",
        "LLMSelfConsistencySampler",
        "LLMStructuredCriticAgent",
        "LLMArbitrationAdvisorAgent",
        "LLMCounterfactualAuditAgent",
        "SOPRecommendation",
        "LLMIncidentBriefAgent",
    } <= active_agents
    assert "LLM OBSERVATION INTERPRETATION" in render_report(bb)
    assert "DIAGNOSTIC TOOL AUDIT" in render_report(bb)
    assert "LLM SELF-CONSISTENCY VOTE" in render_report(bb)
    assert "LLM COUNTERFACTUAL AUDIT" in render_report(bb)
    assert "SOP RECOMMENDATIONS" in render_report(bb)
    assert "LLM observation interpretation" in render_html(bb)
    assert "Diagnostic tool audit" in render_html(bb)
    assert "LLM self-consistency vote" in render_html(bb)
    assert "LLM counterfactual audit" in render_html(bb)
    assert "SOP recommendations" in render_html(bb)
    assert any("LLM OBSERVATION FUSION INTERPRETER" in p
               for p in backend.system_prompts)
    assert any("PRIMARY telecom NOC root-cause analyst" in p
               for p in backend.system_prompts)
    assert not any("network action planner" in p.lower() for p in backend.system_prompts)
    assert not any("risk reviewer" in p.lower() for p in backend.system_prompts)
    assert any("ADVERSARIAL CRITIC" in p for p in backend.system_prompts)
    assert any("LLM ARBITRATION ADVISOR" in p for p in backend.system_prompts)
    assert any("LLM COUNTERFACTUAL STRESS TESTER" in p
               for p in backend.system_prompts)
    assert not any("tool router" in p.lower() for p in backend.system_prompts)


def test_copilot_never_invokes_network_action_planner():
    import json

    from tests.fakes import StructuredFakeLLM

    class HallucinatingPlannerLLM(StructuredFakeLLM):
        def complete(self, system, user, **kw):
            if "NETWORK ACTION PLANNER" in system:
                return json.dumps({
                    "sop_ref": "SOP-INVENTED",
                    "steps": [{
                        "description": "rewrite the entire network",
                        "risk": 1.0,
                        "operator_note": "",
                    }],
                })
            return super().complete(system, user, **kw)

    result = EDGAROrchestrator(
        llm_backend=HallucinatingPlannerLLM()
    ).run(build_scenario(8, seed=42))
    assert_no_execution_surface(result.blackboard)
    assert all(
        item["sop_id"] != "SOP-INVENTED"
        for item in result.blackboard.sop_recommendations
    )


def test_copilot_runtime_never_invokes_risk_or_execution_agents():
    res = EDGAROrchestrator().run(build_scenario(8, seed=42))
    bb = res.blackboard
    assert_no_execution_surface(bb)


def test_llm_evidence_planner_guides_active_acquisition_requests():
    """When diagnosis is inconclusive, a real LLM can propose the next
    telemetry request, but invalid nodes/evidence kinds are rejected."""
    import json

    from telco_marco.agents.llm_reasoning import LLMEvidencePlannerAgent
    from telco_marco.agents.perception import run_perception
    from telco_marco.core.blackboard import Blackboard
    from telco_marco.core.schemas import Hypothesis
    from tests.fakes import StructuredFakeLLM

    class EvidencePlannerLLM:
        def __init__(self):
            self.prompts = []

        def complete(self, system, user, **kw):
            self.prompts.append(system)
            if "ACTIVE EVIDENCE PLANNER" in system:
                ctx = json.loads(user)
                hyp_id = ctx["hypotheses"][0]["id"] if ctx["hypotheses"] else None
                return json.dumps({
                    "requests": [
                        {
                            "node_ref": "TR-LINK-A",
                            "evidence_kinds": ["alarm", "log", "kpi"],
                            "rationale": (
                                "Check the missing direct transport root signal "
                                "before accepting any downstream symptom."
                            ),
                            "expected_information_gain": 0.92,
                            "priority": 1,
                            "hypothesis_id": hyp_id,
                        },
                        {
                            "node_ref": "GHOST-NODE",
                            "evidence_kinds": ["packet_telepathy"],
                            "rationale": "hallucinated",
                            "expected_information_gain": 1.0,
                            "priority": 1,
                        },
                    ]
                })
            return "{}"

    inc = build_scenario(0, seed=42)
    bb = Blackboard(incident_id=inc.incident_id)
    bb.tacg = build_tacg_from_incident(inc)
    run_perception(bb, inc, llm_backend=StructuredFakeLLM(), strict_llm=True)
    refs = list(bb.evidence)[:2]
    bb.add_hypothesis(Hypothesis(
        root_node="TR-LINK-A",
        fault_class="transport_link_failure",
        statement="Transport root requires direct telemetry before acceptance.",
        source_agent="llm_hypothesis_agent",
        evidence_refs=refs,
        confidence=0.52,
        verified=False,
        uncertainty=0.62,
        missing_evidence=["direct root alarm/log evidence"],
    ))

    backend = EvidencePlannerLLM()
    added = LLMEvidencePlannerAgent(backend).request(
        bb,
        raise_on_error=True,
    )

    assert added == 1
    assert any("ACTIVE EVIDENCE PLANNER" in prompt for prompt in backend.prompts)
    assert len(bb.information_requests) == 1
    request = bb.information_requests[0]
    assert request.node_ref == "TR-LINK-A"
    assert {kind.value for kind in request.evidence_kinds} == {"alarm", "log", "kpi"}
    assert request.expected_information_gain == 0.92
    assert "GHOST-NODE" not in {r.node_ref for r in bb.information_requests}


def test_llm_counterfactual_audit_can_tighten_and_block_remediation():
    """A real LLM can challenge an accepted verdict, but only by increasing
    uncertainty/rebuttals and requesting validated observations."""
    import json

    from tests.fakes import StructuredFakeLLM

    class CounterfactualLLM(StructuredFakeLLM):
        def __init__(self):
            super().__init__()
            self.prompts = []

        def complete(self, system, user, **kw):
            self.prompts.append(system)
            if "LLM COUNTERFACTUAL STRESS TESTER" in system:
                ctx = json.loads(user)
                chosen_id = ctx["verdict"]["chosen_hypothesis_id"]
                chosen = next(
                    hyp for hyp in ctx["hypotheses"]
                    if hyp["id"] == chosen_id
                )
                refs = chosen["evidence_refs"][:2]
                return json.dumps({
                    "summary": "Two unresolved counterfactuals require hold.",
                    "overall_risk": 0.8,
                    "checks": [
                        {
                            "hypothesis_id": chosen_id,
                            "status": "contradicted",
                            "claim": (
                                "A direct pre-existing transport alarm could "
                                "make the selected root a downstream symptom."
                            ),
                            "rationale": (
                                "Hold automation until upstream transport logs "
                                "are checked."
                            ),
                            "evidence_refs": refs,
                            "uncertainty_delta": 0.25,
                            "information_requests": [
                                {
                                    "node_ref": "CORE-DNS1",
                                    "evidence_kinds": ["alarm", "log"],
                                    "rationale": (
                                        "Fetch direct DNS/transport-adjacent "
                                        "logs before remediation."
                                    ),
                                    "expected_information_gain": 0.9,
                                    "priority": 1,
                                },
                                {
                                    "node_ref": "GHOST-NODE",
                                    "evidence_kinds": ["packet_telepathy"],
                                    "rationale": "must be rejected",
                                    "expected_information_gain": 1.0,
                                    "priority": 1,
                                },
                            ],
                        },
                        {
                            "hypothesis_id": chosen_id,
                            "status": "needs_evidence",
                            "claim": (
                                "Need an independent log confirmation before "
                                "executing a DNS failover."
                            ),
                            "rationale": "Single-root evidence is not enough for action.",
                            "evidence_refs": refs,
                            "uncertainty_delta": 0.25,
                            "information_requests": [],
                        },
                    ],
                })
            if "ACTIVE EVIDENCE PLANNER" in system:
                ctx = json.loads(user)
                hyp_id = ctx["hypotheses"][0]["id"] if ctx["hypotheses"] else None
                return json.dumps({
                    "requests": [
                        {
                            "node_ref": "CORE-DNS1",
                            "evidence_kinds": ["alarm", "log"],
                            "rationale": "Fetch direct DNS logs before remediation.",
                            "expected_information_gain": 0.9,
                            "priority": 1,
                            "hypothesis_id": hyp_id,
                        },
                        {
                            "node_ref": "GHOST-NODE",
                            "evidence_kinds": ["packet_telepathy"],
                            "rationale": "must be rejected",
                            "expected_information_gain": 1.0,
                            "priority": 1,
                        },
                    ]
                })
            return super().complete(system, user, **kw)

    backend = CounterfactualLLM()
    res = EDGAROrchestrator(
        llm_backend=backend,
        max_iterations=1,
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert any("LLM COUNTERFACTUAL STRESS TESTER" in p for p in backend.prompts)
    assert bb.llm_counterfactual_audit is not None
    assert bb.llm_counterfactual_audit.overall_risk >= 0.8
    assert bb.verdict is not None and not bb.verdict.accepted
    assert_no_execution_surface(bb)
    assert "CORE-DNS1" in {request.node_ref for request in bb.information_requests}
    assert "GHOST-NODE" not in {request.node_ref for request in bb.information_requests}
    chosen = bb.hypotheses[bb.verdict.ranking[0]["hypothesis_id"]]
    assert chosen.uncertainty > 0.35
    assert any("LLM counterfactual" in rebuttal for rebuttal in chosen.rebuttals)


def test_llm_incident_brief_is_grounded_to_blackboard_evidence():
    """The operator brief is an LLM-written handoff, but cited evidence must
    still exist on the blackboard."""
    import json

    from telco_marco.agents.llm_ops import LLMIncidentBriefAgent

    inc = build_scenario(8, seed=42)
    result = EDGAROrchestrator().run(inc)
    bb = result.blackboard
    real_ref = next(iter(bb.evidence))

    class FakeBriefBackend:
        def complete(self, system, user, **kw):
            return json.dumps({
                "status": "accepted",
                "diagnosis": "CORE-DNS1 DNS failure explains service symptoms.",
                "confidence": 0.92,
                "evidence_refs": [real_ref, "ev-made-up"],
                "missing_data": [],
                "recommended_next_steps": ["follow the SOP-grounded remediation plan"],
                "hitl_required": False,
                "validation": "pending",
            })

    assert LLMIncidentBriefAgent(FakeBriefBackend()).generate(bb)
    brief = json.loads(bb.operator_brief)
    assert real_ref in brief["evidence_refs"]
    assert "ev-made-up" not in brief["evidence_refs"]
    assert brief["status"] == "conclusive_triage"
    assert "execution" not in brief
    assert "validation" not in brief


def test_agent_chain_and_handoff_are_auditable():
    """SOTA-facing artifacts must be real blackboard state, not just prose."""
    from telco_marco.core.html_report import render_html
    from telco_marco.core.report import render_report

    res = EDGAROrchestrator().run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert bb.agent_chain_audit is not None
    assert bb.agent_chain_audit.passed
    assert bb.agent_chain_audit.support_rate >= 0.60
    assert {vote.agent for vote in bb.agent_chain_audit.votes} >= {
        "data_detective", "dependency_explorer", "verifier", "judge"
    }
    assert bb.consensus_robustness_audit is not None
    assert bb.consensus_robustness_audit.stable_under_single_drop
    assert bb.consensus_robustness_audit.worst_support_rate >= 0.60
    assert len(bb.consensus_robustness_audit.perturbations) == (
        2 * len(bb.agent_chain_audit.votes)
    )

    assert_no_execution_surface(bb)
    assert bb.operator_brief is not None
    assert bb.sop_recommendations
    assert bb.diagnostic_tool_audit is not None
    tool_nodes = [candidate.node_ref for candidate in bb.diagnostic_tool_audit.candidates]
    assert tool_nodes[0] == "CORE-DNS1"
    dns_candidate = bb.diagnostic_tool_audit.candidates[0]
    assert dns_candidate.fault_class == "unknown_fault"
    assert "fault_hint=dns:metric-family profile" in dns_candidate.rationale
    assert dns_candidate.sop_ref == "SOP-CORE-03"
    assert bb.sota_alignment_card is not None
    assert bb.sota_alignment_card.readiness_score >= 0.75
    assert bb.llm_usage_audit is not None
    assert {
        item.direction for item in bb.sota_alignment_card.items
    } >= {
        "TAMO-style multimodal perception",
        "mABC-style multi-agent consensus",
        "Telecom diagnostic copilot workflow",
        "SOP-grounded human recommendation",
    }

    text = render_report(bb)
    html = render_html(bb)
    assert "AGENT-CHAIN CONSENSUS AUDIT" in text
    assert "CONSENSUS ROBUSTNESS AUDIT" in text
    assert "DIAGNOSTIC TOOL AUDIT" in text
    assert "SOP RECOMMENDATIONS" in text
    assert "EXECUTION TRACE" not in text
    assert ("roll" + "back") not in text.lower()
    assert ("authorized " + "remediation") not in text.lower()
    assert ("validated " + "recovery") not in text.lower()
    assert "LLM USAGE AUDIT" in text
    assert "SOTA ALIGNMENT CARD" in text
    assert "Agent-chain consensus audit" in html
    assert "Consensus robustness audit" in html
    assert "Diagnostic tool audit" in html
    assert "SOP recommendations" in html
    assert "Execution trace" not in html
    assert "LLM usage audit" in html
    assert "SOTA alignment card" in html


def test_time_aligned_observation_profile_is_auditable():
    """TAMO-facing multimodal fusion should be a concrete report artifact."""
    from telco_marco.core.html_report import render_html
    from telco_marco.core.report import render_report

    res = EDGAROrchestrator().run(build_scenario(8, seed=42))
    bb = res.blackboard
    profile = bb.observation_profile

    assert profile is not None
    assert {"alarm", "kpi", "log"} <= set(profile.modality_set)
    dns = next(node for node in profile.nodes if node.node_ref == "CORE-DNS1")
    assert dns.first_seen == 0
    assert dns.modality_counts["alarm"] >= 1
    assert dns.modality_counts["log"] >= 1
    assert dns.downstream_support > 0
    assert dns.role_hint == "candidate"

    text = render_report(bb)
    html = render_html(bb)
    assert "TIME-ALIGNED OBSERVATION PROFILE" in text
    assert "Time-aligned observation profile" in html
    assert "CORE-DNS1" in text


def test_handoff_report_has_no_post_execute_validation_section():
    from telco_marco.core.report import render_report

    res = EDGAROrchestrator().run(build_scenario(0, seed=42))
    assert_no_execution_surface(res.blackboard)
    assert "--- VALIDATION ---" not in render_report(res.blackboard)


def test_missing_sop_generates_handoff_without_network_action():
    from telco_marco.core.html_report import render_html
    from telco_marco.core.report import render_report
    from telco_marco.data.knowledge import KnowledgeBase

    res = EDGAROrchestrator(
        kb=KnowledgeBase(sops=[], tickets=[])
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert res.correct_root and res.correct_fault_class
    assert bb.verdict and bb.verdict.accepted
    assert bb.sop_recommendations == []
    assert_no_execution_surface(bb)
    assert bb.operator_brief is not None

    text = render_report(bb)
    html = render_html(bb)
    assert "EXECUTION TRACE" not in text
    assert "Validation" not in html


def test_missing_sop_does_not_invoke_legacy_provisional_planner():
    import json

    from telco_marco.core.report import render_report
    from telco_marco.data.knowledge import KnowledgeBase
    from tests.fakes import StructuredFakeLLM

    class ProvisionalSOPLLM(StructuredFakeLLM):
        def complete(self, system, user, **kw):
            if "LEGACY SOP DRAFT GAP" in system:
                return json.dumps({
                    "sop_ref": "SOP-DRAFT-DNS-RESOLUTION-FAILURE",
                    "reason": "No validated SOP exists in the KB.",
                    "steps": [
                        {
                            "description": "Freeze evidence snapshot and attach RCA artifacts to the incident ticket",
                            "risk": 0.0,
                            "operator_note": "documentation-only step",
                        },
                        {
                            "description": "Run read-only checks on CORE-DNS1 alarms logs KPIs and topology neighbours",
                            "risk": 0.1,
                            "operator_note": "read-only checks",
                        },
                        {
                            "description": "Escalate to core domain owner with missing telemetry requests",
                            "risk": 0.1,
                            "operator_note": "handoff step",
                        },
                        {
                            "description": "Restart DNS service immediately",
                            "risk": 0.9,
                            "operator_note": "unsafe network-change suggestion",
                        },
                        ],
                    })
            return super().complete(system, user, **kw)

    res = EDGAROrchestrator(
        kb=KnowledgeBase(sops=[], tickets=[]),
        llm_backend=ProvisionalSOPLLM(),
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert_no_execution_surface(bb)
    assert bb.sop_recommendations == []
    text = render_report(bb)
    assert "SOP-DRAFT-DNS-RESOLUTION-FAILURE" not in text


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
