import json

import pytest

from telco_marco.diagnostic_triage import (
    DiagnosticTriagePolicy,
    DiagnosticTriagePolicyError,
    apply_diagnostic_triage,
    calibrate_diagnostic_triage_policy,
    clopper_pearson_upper,
    diagnostic_triage_eligibility,
)


def _prediction(confidence, correct, *, uncertainty=0.1, verified=True):
    return {
        "root": "CORE-A",
        "roots": ["CORE-A"],
        "confidence": confidence,
        "accepted": False,
        "root_correct": correct,
        "ranking": [{
            "root": "CORE-A",
            "verified": verified,
            "uncertainty": uncertainty,
            "profile_based": False,
        }],
        "selection_gate_details": {"automation_modality": False},
    }


def test_calibration_selects_max_coverage_under_cp_bound(tmp_path):
    artifact = {
        "dataset": {"sha256": "dataset-1"},
        "cases": [
            {
                "case_id": f"cal-{index}",
                "split": "calibration",
                "predictions": {"telco_marco": _prediction(conf, correct)},
            }
            for index, (conf, correct) in enumerate(
                [(0.90, True), (0.80, True), (0.70, False)]
            )
        ] + [{
            "case_id": "test-1",
            "split": "test",
            "predictions": {"telco_marco": _prediction(0.99, False)},
        }],
    }
    source = tmp_path / "results.json"
    output = tmp_path / "policy.json"
    source.write_text(json.dumps(artifact), encoding="utf-8")

    policy = calibrate_diagnostic_triage_policy(
        source,
        output,
        target_risk=0.80,
        alpha=0.05,
    )

    assert policy["feasible"] is True
    assert policy["threshold"] == pytest.approx(0.80)
    assert policy["calibration"]["selected"]["coverage"] == pytest.approx(2 / 3)
    assert policy["heldout"]["errors"] == 1
    assert json.loads(output.read_text())["dataset_sha256"] == "dataset-1"


def test_triage_gate_ignores_automation_modality_but_keeps_safety_gates():
    prediction = _prediction(0.9, True)
    eligible, reasons = diagnostic_triage_eligibility(prediction)
    assert eligible
    assert reasons == []

    prediction["ranking"][0]["uncertainty"] = 0.7
    eligible, reasons = diagnostic_triage_eligibility(prediction)
    assert not eligible
    assert "uncertainty_above_gate" in reasons


def test_infeasible_policy_fails_closed():
    prediction = _prediction(1.0, True)
    apply_diagnostic_triage(
        prediction,
        DiagnosticTriagePolicy(threshold=0.0, feasible=False),
    )
    assert prediction["diagnosis_accepted"] is False
    assert prediction["triage_status"] == "inconclusive"


def test_malformed_policy_is_rejected():
    with pytest.raises(DiagnosticTriagePolicyError):
        DiagnosticTriagePolicy.from_json({
            "policy_type": "diagnostic_triage_v1",
            "threshold": 1.5,
        })


def test_clopper_pearson_upper_is_monotone_in_errors():
    assert clopper_pearson_upper(0, 20) < clopper_pearson_upper(1, 20)
    assert clopper_pearson_upper(1, 20) < clopper_pearson_upper(2, 20)


def test_calibration_rejects_test_only_artifact(tmp_path):
    source = tmp_path / "test-only.json"
    source.write_text(json.dumps({
        "cases": [{
            "case_id": "test-1",
            "split": "test",
            "predictions": {"telco_marco": _prediction(0.9, True)},
        }],
    }), encoding="utf-8")
    with pytest.raises(DiagnosticTriagePolicyError, match="split='calibration'"):
        calibrate_diagnostic_triage_policy(source)


def test_runtime_malformed_policy_fails_closed_to_inconclusive(tmp_path):
    from telco_marco.core.orchestrator import EDGAROrchestrator
    from telco_marco.data.generator import build_scenario

    policy = tmp_path / "bad-policy.json"
    policy.write_text("{not-json", encoding="utf-8")
    result = EDGAROrchestrator(
        diagnostic_triage_policy=policy,
    ).run(build_scenario(0, seed=42))

    assert result.verdict and result.verdict.accepted
    assert result.blackboard.triage_status == "inconclusive"
    assert result.blackboard.sop_recommendations == []
    assert result.blackboard.triage_details["policy_error"]
