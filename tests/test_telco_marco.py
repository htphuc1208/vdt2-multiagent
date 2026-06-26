"""Test suite for TELCO-MARCO. Run: python -m pytest -q  (or python tests/test_telco_marco.py)."""
import os
import sys

if __name__ == "__main__":
    # Direct test execution must stay offline even when local .env selects a
    # paid provider. Pytest applies the equivalent fixture in conftest.py.
    os.environ["TELCO_MARCO_LLM"] = "mock"
    os.environ.pop("TELCO_MARCO_MODEL", None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco_marco.agents.consensus import EWACConfig, JudgeAgent
from telco_marco.baselines import METHODS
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
from telco_marco.data.noise import default_noise_models, hard_composite
from telco_marco.data.generator import IncidentGenerator, FAULT_PROFILES
from telco_marco.agents.debate import DebateModerator
from telco_marco.core import visualize as V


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
        # an accepted verdict must produce a validated remediation
        assert res.blackboard.plan is not None
        assert res.blackboard.validation is not None
        assert res.blackboard.validation.success


def test_verifier_rejects_unverified_upstream():
    # The chosen root must be the verified one, not an over-broad upstream node.
    inc = build_scenario(0, seed=5)
    res = EDGAROrchestrator().run(inc)
    h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
    assert h.verified is True


def test_full_method_beats_baselines():
    out = run_evaluation(trials=20, seed=7)
    r = out["results"]
    assert r["telco_marco"]["root_acc"] >= 0.9
    # full method should strictly beat naive single-agent on root localization
    assert r["telco_marco"]["root_acc"] > r["single_agent"]["root_acc"]
    assert r["telco_marco"]["root_acc"] > r["flat_majority_vote"]["root_acc"]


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
        assert fclass in FAULT_PROFILES


def test_orchestrator_solves_expanded_library():
    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_scenario(i, seed=42)
        res = EDGAROrchestrator().run(inc)
        assert res.correct_root, f"scenario {i} ({inc.ground_truth_fault_class}) wrong root"
        assert res.correct_fault_class
        assert res.blackboard.plan is not None
        assert res.blackboard.validation and res.blackboard.validation.success


def test_robust_under_hard_noise():
    out = run_evaluation(trials=20, seed=3, noise="hard")
    # full method must stay strong while naive single-agent collapses
    assert out["results"]["telco_marco"]["root_acc"] >= 0.9
    assert out["results"]["telco_marco"]["root_acc"] > out["results"]["single_agent"]["root_acc"]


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
# Improved-prototype tests (data-leakage fix, HITL, harder noise, abstention)
# ---------------------------------------------------------------------------

def test_validation_does_not_read_ground_truth():
    """ValidationAgent must not depend on inc.ground_truth_fault_class.
    We corrupt the ground-truth label at runtime; validation should be
    unchanged because it only inspects observable post-remediation state."""
    import copy
    from telco_marco.agents.action import ValidationAgent
    inc = build_scenario(0, seed=42)
    res = EDGAROrchestrator().run(inc)
    assert res.blackboard.validation.success
    # corrupt the label, re-run only the validation logic on the same hypothesis
    inc2 = build_scenario(0, seed=42)
    inc2.ground_truth_fault_class = "BOGUS_LABEL_THAT_SHOULD_NOT_MATTER"
    res2 = EDGAROrchestrator().run(inc2)
    # validation outcome must be identical (it reads observable signals, not the label)
    assert res2.blackboard.validation.success == res.blackboard.validation.success


def test_hitl_blocks_high_risk_without_approval():
    """With auto_approve=False, any high-risk step stays PENDING and validation
    must NOT report success (no silent auto-execution of risky actions)."""
    from telco_marco.agents.action import ApprovalState
    # power_outage has high-risk steps -> good candidate for gating
    inc = build_scenario(5, seed=42)   # TR-HUB1 power_outage
    res = EDGAROrchestrator(auto_approve=False).run(inc)
    plan = res.blackboard.plan
    if plan and any(s.requires_approval for s in plan.steps):
        # at least one step is PENDING and validation is blocked
        assert any(getattr(s, "approval_state", "auto") == ApprovalState.PENDING
                   for s in plan.steps)
        assert not (res.blackboard.validation and res.blackboard.validation.success)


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


def test_missing_all_root_evidence_forces_safe_abstention_and_acquisition():
    """Complete loss of direct root telemetry must not turn a downstream
    symptom into an accepted root cause."""
    from telco_marco.data.generator import build_hard_scenario

    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_hard_scenario(
            i, seed=42, variant="missing_root_evidence"
        )
        res = EDGAROrchestrator().run(inc)
        assert res.verdict is not None and not res.verdict.accepted
        assert res.blackboard.information_requests
        assert all(
            r.expected_information_gain > 0
            for r in res.blackboard.information_requests
        )


def test_missing_root_alarm_can_recover_from_root_log_signature():
    """FM loss alone is not total observability loss: an ERROR log matching the
    fault profile should support correct diagnosis."""
    from telco_marco.data.generator import build_hard_scenario

    for i in range(len(SCENARIO_LIBRARY)):
        inc = build_hard_scenario(i, seed=42, variant="missing_root")
        res = EDGAROrchestrator().run(inc)
        assert res.verdict.accepted, f"scenario {i} should use root log evidence"
        assert res.correct_root
        h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
        assert h.verification_details["root_log_signature_present"] is True


def test_verification_is_signature_aware_and_counterfactual():
    """A clean accepted root must match the class-specific root signature and
    the expected downstream propagation pattern."""
    inc = build_scenario(0, seed=42)
    res = EDGAROrchestrator().run(inc)
    h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
    details = h.verification_details
    assert details["expected_root_signature"] == "LinkDown"
    assert details["root_signature_present"] is True
    assert details["propagation_consistency"] > 0
    assert details["temporal_consistency"] == 1.0
    assert h.uncertainty <= 0.35


def test_safety_gates_prevent_unsafe_missing_root_acceptance():
    """Disabling both verification and uncertainty gates should expose why the
    selective-prediction safety layer is necessary."""
    from telco_marco.data.generator import build_hard_scenario

    inc = build_hard_scenario(
        0, seed=42, variant="missing_root_evidence"
    )
    unsafe_cfg = EWACConfig(
        w_verify=0.0,
        w_uncertainty=0.0,
        require_verification=False,
        require_uncertainty_gate=False,
    )
    unsafe = EDGAROrchestrator(ewac=unsafe_cfg).run(inc)
    safe = EDGAROrchestrator().run(inc)
    assert unsafe.verdict.accepted and not unsafe.correct_root
    assert not safe.verdict.accepted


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


def test_missing_root_evaluation_reports_zero_unsafe_acceptance():
    out = run_evaluation(
        trials=18, seed=9, noise="missing_root_evidence"
    )
    assert out["unsafe_acceptance_rate"] == 0.0
    assert out["abstention_rate"] == 1.0
    assert out["avg_information_requests"] > 0


def test_active_acquisition_recovers_delayed_root_telemetry():
    """When the requested root alarm becomes available, EDGAR should re-enter
    diagnosis and recover the correct root instead of remaining abstained."""
    from telco_marco.data.adapters import BufferedTelemetryProvider
    from telco_marco.data.generator import build_hard_scenario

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
        res = EDGAROrchestrator(
            max_iterations=2,
            evidence_provider=provider,
        ).run(degraded)
        assert res.verdict.accepted, f"scenario {i} did not recover"
        assert res.correct_root, f"scenario {i} recovered the wrong root"
        assert res.blackboard.iteration == 2
        assert any(
            request.status == "fulfilled"
            for request in res.blackboard.information_requests
        )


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
        thresholds=(0.35, 0.55),
    )
    assert out["best"] is not None
    assert out["best"]["policy"] == "ewac_u_gated"
    assert out["best"]["risk"] == 0.0
    score_only_low = next(
        row for row in out["rows"]
        if row["policy"] == "score_only" and row["tau"] == 0.35
    )
    assert score_only_low["unsafe_acceptance_rate"] > 0.0


def test_risk_controlled_evaluation_uses_heldout_split():
    out = run_risk_controlled_evaluation(
        calibration_trials=18,
        test_trials=18,
        seed=7,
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
        thresholds=(0.35, 0.55),
        target_risk=0.25,
        alpha=0.05,
    )
    assert out["selected"] is not None
    assert out["selected"]["risk_upper_bound"] <= out["target_risk"]
    assert out["test"] is not None
    assert out["test"]["risk"] == 0.0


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
    """LLMHypothesisAgent must (a) be a no-op with MockLLM, and (b) with a fake
    backend, only accept proposals that cite >=2 REAL evidence IDs on real nodes
    (rejecting invented evidence / unknown nodes)."""
    from telco_marco.agents.llm_reasoning import LLMHypothesisAgent
    from telco_marco.agents.perception import run_perception
    from telco_marco.core.blackboard import Blackboard
    from telco_marco.core.tacg import build_tacg_from_incident
    from telco_marco.llm.backend import MockLLM

    inc = build_scenario(0, seed=42)
    bb = Blackboard(incident_id=inc.incident_id)
    run_perception(bb, inc)
    bb.tacg = build_tacg_from_incident(inc)

    # (a) MockLLM -> no-op
    assert LLMHypothesisAgent(MockLLM()).suggest(bb) == 0

    # (b) fake backend that proposes one VALID and one INVALID hypothesis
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


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
