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


def test_orchestrator_uses_llm_first_diagnosis_and_planning():
    """With a real backend, LLM should be the primary diagnosis/planning path;
    deterministic agents remain guardrails/fallbacks."""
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
            if "PRIMARY remediation planner" in system:
                return json.dumps({
                    "sop_ref": "SOP-CORE-03",
                    "rationale": "DNS root cause maps to core DNS recovery SOP.",
                    "steps": [
                        {
                            "description": "Verify DNS server health and reachability",
                            "risk": 0.1,
                            "rollback": "n/a",
                        },
                        {
                            "description": "Fail over to secondary DNS resolver",
                            "risk": 0.3,
                            "rollback": "revert to primary on recovery",
                        },
                        {
                            "description": "Flush stale DNS caches on affected NFs",
                            "risk": 0.2,
                            "rollback": "n/a",
                        },
                    ],
                })
            if "LLM RISK REVIEWER" in system:
                return json.dumps({
                    "overall_decision": "allow",
                    "summary": (
                        "DNS failover has rollback; require HITL awareness "
                        "for the corrective step."
                    ),
                    "findings": [
                        {
                            "action_step_index": 2,
                            "severity": "medium",
                            "risk_delta": 0.05,
                            "requires_human_approval": True,
                            "rationale": (
                                "Failover touches resolver path and should be "
                                "visible to the NOC lead."
                            ),
                            "rollback_gap": "",
                        }
                    ],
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
                    "summary": "No contradiction found against DNS root before remediation.",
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
            if "SAFE TOOL ROUTER" in system:
                ctx = json.loads(user)
                routes = []
                for step in ctx["action_steps"]:
                    idx = step["action_step_index"]
                    routes.append({
                        "action_step_index": idx,
                        "tool": (
                            "read_observability"
                            if idx == 1 else "simulated_remediation"
                        ),
                        "rationale": f"route step {idx} safely",
                    })
                routes.append({
                    "action_step_index": 999,
                    "tool": "ssh_root_shell",
                    "rationale": "must be rejected",
                })
                return json.dumps({"routes": routes})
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
    assert bb.plan is not None
    assert bb.plan.source_agent == "llm_remediation_planner"
    assert any(arg.source_agent == "llm_structured_critic"
               for arg in bb.arguments)
    assert bb.llm_arbitration_advice is not None
    assert bb.llm_arbitration_advice.rankings[0].hypothesis_id == chosen.id
    assert chosen.components["LA"] > 0.0
    assert chosen.components["LC"] > 0.0
    assert bb.llm_risk_review is not None
    assert bb.llm_risk_review.overall_decision == "allow"
    assert bb.plan.steps[1].requires_approval
    assert bb.execution_trace is not None
    assert bb.execution_trace.status == "executed"
    assert bb.execution_trace.results[0].tool == "read_observability"
    assert all(result.tool != "ssh_root_shell"
               for result in bb.execution_trace.results)
    assert any("LLM tool route" in result.output
               for result in bb.execution_trace.results)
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
        "LLMRemediationPlannerAgent",
        "LLMToolRouter",
        "LLMRiskReviewerAgent",
        "LLMIncidentBriefAgent",
    } <= active_agents
    assert bb.validation and bb.validation.success
    assert "LLM OBSERVATION INTERPRETATION" in render_report(bb)
    assert "DIAGNOSTIC TOOL AUDIT" in render_report(bb)
    assert "LLM SELF-CONSISTENCY VOTE" in render_report(bb)
    assert "LLM COUNTERFACTUAL AUDIT" in render_report(bb)
    assert "LLM RISK REVIEW" in render_report(bb)
    assert "LLM observation interpretation" in render_html(bb)
    assert "Diagnostic tool audit" in render_html(bb)
    assert "LLM self-consistency vote" in render_html(bb)
    assert "LLM counterfactual audit" in render_html(bb)
    assert "LLM risk review" in render_html(bb)
    assert any("LLM OBSERVATION FUSION INTERPRETER" in p
               for p in backend.system_prompts)
    assert any("PRIMARY telecom NOC root-cause analyst" in p
               for p in backend.system_prompts)
    assert any("PRIMARY remediation planner" in p for p in backend.system_prompts)
    assert any("LLM RISK REVIEWER" in p for p in backend.system_prompts)
    assert any("ADVERSARIAL CRITIC" in p for p in backend.system_prompts)
    assert any("LLM ARBITRATION ADVISOR" in p for p in backend.system_prompts)
    assert any("LLM COUNTERFACTUAL STRESS TESTER" in p
               for p in backend.system_prompts)
    assert any("SAFE TOOL ROUTER" in p for p in backend.system_prompts)


def test_llm_planner_rejects_hallucinated_sop_actions():
    """LLM can propose plans, but SOP grounding guards must reject invented
    SOP ids/actions and let the deterministic safe fallback take over."""
    import json

    class HallucinatingPlannerLLM:
        def complete(self, system, user, **kw):
            if "PRIMARY telecom NOC root-cause analyst" in system:
                ctx = json.loads(user)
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
                        "confidence": 0.8,
                        "reasoning": "test",
                        "falsification_test": "recheck DNS",
                    }]
                })
            if "PRIMARY remediation planner" in system:
                return json.dumps({
                    "sop_ref": "SOP-INVENTED",
                    "steps": [{
                        "description": "rewrite the entire network",
                        "risk": 1.0,
                        "rollback": "",
                    }],
                })
            if "telecom NOC incident commander" in system:
                return json.dumps({
                    "status": "validated",
                    "diagnosis": "fallback",
                    "confidence": 0.8,
                    "evidence_refs": [],
                    "missing_data": [],
                    "recommended_next_steps": [],
                    "hitl_required": False,
                    "execution": "sandbox executed",
                    "validation": "success",
                })
            return "grounded debate turn"

    res = EDGAROrchestrator(
        llm_backend=HallucinatingPlannerLLM()
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert bb.plan is not None
    assert bb.plan.source_agent == "remediation_planner"
    assert all(step.sop_ref != "SOP-INVENTED" for step in bb.plan.steps)
    assert bb.execution_trace is not None
    assert bb.execution_trace.status == "executed"


def test_llm_risk_reviewer_can_only_tighten_safety():
    """LLM safety review may increase/hold risk, but must not lower baseline
    risk or reference non-existent action steps."""
    import json

    from telco_marco.agents.action import LLMRiskReviewerAgent

    res = EDGAROrchestrator().run(build_scenario(8, seed=42))
    bb = res.blackboard
    h = bb.hypotheses[bb.verdict.chosen_hypothesis_id]
    plan = bb.plan
    before = [step.risk for step in plan.steps]

    class LoweringRiskLLM:
        def complete(self, system, user, **kw):
            assert "LLM RISK REVIEWER" in system
            return json.dumps({
                "overall_decision": "allow",
                "summary": "attempt to lower risk must be clipped",
                "findings": [
                    {
                        "action_step_index": 1,
                        "severity": "low",
                        "risk_delta": -0.9,
                        "requires_human_approval": False,
                        "rationale": "invalid risk lowering",
                    },
                    {
                        "action_step_index": 999,
                        "severity": "high",
                        "risk_delta": 0.3,
                        "requires_human_approval": True,
                        "rationale": "invalid index",
                    },
                ],
            })

    review = LLMRiskReviewerAgent(LoweringRiskLLM()).review(
        bb,
        h,
        plan,
        blast_radius=1,
        auto_approve=True,
    )

    assert review is not None
    assert len(review.findings) == 1
    assert review.findings[0].risk_delta == 0.0
    assert [step.risk for step in plan.steps] == before


def test_llm_evidence_planner_guides_active_acquisition_requests():
    """When diagnosis is inconclusive, a real LLM can propose the next
    telemetry request, but invalid nodes/evidence kinds are rejected."""
    import json

    from telco_marco.data.generator import build_hard_scenario

    class EvidencePlannerLLM:
        def __init__(self):
            self.prompts = []

        def complete(self, system, user, **kw):
            self.prompts.append(system)
            if "PRIMARY telecom NOC root-cause analyst" in system:
                return json.dumps({"hypotheses": []})
            if "ADVERSARIAL CRITIC" in system:
                return json.dumps({"critiques": []})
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

    backend = EvidencePlannerLLM()
    res = EDGAROrchestrator(
        llm_backend=backend,
        max_iterations=1,
    ).run(build_hard_scenario(0, seed=42, variant="missing_root_evidence"))
    bb = res.blackboard

    assert res.verdict is not None and not res.verdict.accepted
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

    class CounterfactualLLM:
        def __init__(self):
            self.prompts = []

        def complete(self, system, user, **kw):
            self.prompts.append(system)
            if "PRIMARY telecom NOC root-cause analyst" in system:
                return json.dumps({"hypotheses": []})
            if "ADVERSARIAL CRITIC" in system:
                return json.dumps({"critiques": []})
            if "LLM ARBITRATION ADVISOR" in system:
                return json.dumps({"rankings": []})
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
                return json.dumps({"requests": []})
            return "grounded debate turn"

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
    assert bb.plan is None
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
    assert brief["status"] in {"accepted", "validated"}


def test_agent_chain_and_procedure_flow_are_auditable():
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

    assert bb.procedure_flow is not None
    assert bb.procedure_flow.executable
    assert bb.procedure_flow.precondition_coverage == 1.0
    assert bb.plan and bb.plan.execution_allowed
    assert bb.execution_trace is not None
    assert bb.execution_trace.status == "executed"
    assert all(step.executed for step in bb.plan.steps)
    assert bb.diagnostic_tool_audit is not None
    tool_nodes = [candidate.node_ref for candidate in bb.diagnostic_tool_audit.candidates]
    assert tool_nodes[0] == "CORE-DNS1"
    dns_candidate = bb.diagnostic_tool_audit.candidates[0]
    assert dns_candidate.fault_class == "dns_resolution_failure"
    assert dns_candidate.sop_ref == "SOP-CORE-03"
    assert bb.sota_alignment_card is not None
    assert bb.sota_alignment_card.readiness_score >= 0.75
    assert bb.llm_usage_audit is not None
    assert {
        item.direction for item in bb.sota_alignment_card.items
    } >= {
        "TAMO-style multimodal perception",
        "mABC-style multi-agent consensus",
        "MAS-SLM telecom troubleshooting workflow",
        "Flow-of-Action SOP constraint",
    }

    text = render_report(bb)
    html = render_html(bb)
    assert "AGENT-CHAIN CONSENSUS AUDIT" in text
    assert "CONSENSUS ROBUSTNESS AUDIT" in text
    assert "DIAGNOSTIC TOOL AUDIT" in text
    assert "PROCEDURE FLOW" in text
    assert "EXECUTION TRACE" in text
    assert "LLM USAGE AUDIT" in text
    assert "SOTA ALIGNMENT CARD" in text
    assert "Agent-chain consensus audit" in html
    assert "Consensus robustness audit" in html
    assert "Diagnostic tool audit" in html
    assert "Procedure flow" in html
    assert "Execution trace" in html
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


def test_procedure_flow_blocks_ungrounded_sop_precondition():
    """A Flow-of-Action contract should block ungrounded remediation."""
    from telco_marco.agents.action import ProcedureFlowAgent
    from telco_marco.core.schemas import ActionPlan, ActionStep
    from telco_marco.data.knowledge import KnowledgeBase, SOP

    res = EDGAROrchestrator().run(build_scenario(8, seed=42))
    bb = res.blackboard
    h = bb.hypotheses[bb.verdict.chosen_hypothesis_id]
    bogus_sop = SOP(
        id="SOP-BOGUS",
        fault_class=h.fault_class,
        title="Ungrounded remediation",
        preconditions=["quantum packet levitation alarm"],
        steps=[("Perform an ungrounded fix", 0.1, "undo ungrounded fix")],
    )
    plan = ActionPlan(
        root_cause_hypothesis_id=h.id,
        steps=[
            ActionStep(
                description="Perform an ungrounded fix",
                sop_ref="SOP-BOGUS",
                risk=0.1,
                rollback="undo ungrounded fix",
            )
        ],
    )
    bb.plan = plan

    flow = ProcedureFlowAgent(
        KnowledgeBase(sops=[bogus_sop], tickets=[])
    ).compile(bb, h, plan)

    assert not flow.executable
    assert not plan.execution_allowed
    assert flow.precondition_coverage == 0.0
    assert "unmet SOP precondition" in flow.blockers[0]


def test_missing_sop_generates_safe_provisional_procedure():
    """Long-tail faults without a known SOP should produce useful handoff
    artifacts but must not report automated recovery."""
    from telco_marco.core.html_report import render_html
    from telco_marco.core.report import render_report
    from telco_marco.data.knowledge import KnowledgeBase

    res = EDGAROrchestrator(
        kb=KnowledgeBase(sops=[], tickets=[])
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert res.correct_root and res.correct_fault_class
    assert bb.verdict and bb.verdict.accepted
    assert bb.plan is not None
    assert bb.plan.provisional
    assert bb.plan.source_agent == "provisional_sop_generator"
    assert not bb.plan.execution_allowed
    assert all(step.risk <= 0.1 for step in bb.plan.steps)
    assert bb.procedure_flow is not None
    assert bb.procedure_flow.sop_ref.startswith("SOP-DRAFT-")
    assert not bb.procedure_flow.executable
    assert "provisional SOP requires engineer approval" in (
        " ".join(bb.procedure_flow.blockers)
    )
    assert bb.validation is not None
    assert not bb.validation.success
    assert "SOP procedure flow is not executable" in bb.validation.note
    assert bb.execution_trace is not None
    assert bb.execution_trace.status == "blocked"
    assert all(not step.executed for step in bb.plan.steps)

    text = render_report(bb)
    html = render_html(bb)
    assert "PROVISIONAL" in text
    assert "SOP-DRAFT-DNS-RESOLUTION-FAILURE" in text
    assert "PROVISIONAL" in html


def test_llm_drafts_safe_provisional_sop_when_kb_has_gap():
    """With a real backend and no matching SOP, LLM may draft a provisional
    SOP gap artifact, but automation must remain blocked."""
    import json

    from telco_marco.core.report import render_report
    from telco_marco.data.knowledge import KnowledgeBase

    class ProvisionalSOPLLM:
        def complete(self, system, user, **kw):
            if "PRIMARY telecom NOC root-cause analyst" in system:
                ctx = json.loads(user)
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
                        "confidence": 0.9,
                        "reasoning": "DNS evidence is direct and early.",
                        "falsification_test": "query DNS alarm/log/KPI",
                    }]
                })
            if "ADVERSARIAL CRITIC" in system:
                return json.dumps({"critiques": []})
            if "LLM ARBITRATION ADVISOR" in system:
                ctx = json.loads(user)
                hyp = ctx["hypotheses"][0]
                refs = [ev["id"] for ev in hyp.get("evidence", [])[:2]]
                return json.dumps({
                    "rankings": [{
                        "hypothesis_id": hyp["id"],
                        "rank": 1,
                        "confidence": 0.9,
                        "rationale": "direct verified DNS evidence",
                        "evidence_refs": refs,
                        "risk_notes": [],
                    }]
                })
            if "PROVISIONAL SOP GAP" in system:
                return json.dumps({
                    "sop_ref": "SOP-DRAFT-DNS-RESOLUTION-FAILURE",
                    "reason": "No validated SOP exists in the KB.",
                    "steps": [
                        {
                            "description": "Freeze evidence snapshot and attach RCA artifacts to the incident ticket",
                            "risk": 0.0,
                            "rollback": "n/a (documentation-only step)",
                        },
                        {
                            "description": "Run read-only checks on CORE-DNS1 alarms logs KPIs and topology neighbours",
                            "risk": 0.1,
                            "rollback": "n/a (read-only checks)",
                        },
                        {
                            "description": "Escalate to core domain owner with missing telemetry requests",
                            "risk": 0.1,
                            "rollback": "n/a (handoff step)",
                        },
                        {
                            "description": "Restart DNS service immediately",
                            "risk": 0.9,
                            "rollback": "restart again",
                        },
                    ],
                })
            if "telecom NOC incident commander" in system:
                return json.dumps({
                    "status": "blocked",
                    "diagnosis": "DNS RCA accepted but SOP is provisional.",
                    "confidence": 0.9,
                    "evidence_refs": [],
                    "missing_data": [],
                    "recommended_next_steps": ["engineer review of SOP gap"],
                    "hitl_required": True,
                    "execution": "blocked",
                    "validation": "blocked",
                })
            return "grounded debate turn"

    res = EDGAROrchestrator(
        kb=KnowledgeBase(sops=[], tickets=[]),
        llm_backend=ProvisionalSOPLLM(),
    ).run(build_scenario(8, seed=42))
    bb = res.blackboard

    assert bb.plan is not None
    assert bb.plan.source_agent == "llm_provisional_sop_drafter"
    assert bb.plan.provisional
    assert not bb.plan.execution_allowed
    assert all(step.risk <= 0.1 for step in bb.plan.steps)
    descriptions = " ".join(step.description.lower() for step in bb.plan.steps)
    assert "restart dns service immediately" not in descriptions
    assert "do not execute corrective actions" in descriptions
    assert bb.execution_trace and bb.execution_trace.status == "blocked"
    assert bb.validation and not bb.validation.success
    assert "LLM-drafted provisional SOP requires engineer approval" in (
        " ".join(bb.plan.blockers)
    )
    text = render_report(bb)
    assert "PROVISIONAL" in text
    assert "SOP-DRAFT-DNS-RESOLUTION-FAILURE" in text


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
