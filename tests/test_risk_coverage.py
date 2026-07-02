"""Tests for selective risk-coverage (AURC) and calibration analysis."""
from telco_marco.risk_coverage import (
    analyze_artifact as rc_analyze,
    risk_at_coverage,
    risk_coverage_curve,
)
from telco_marco.calibration import (
    analyze_artifact as cal_analyze,
    calibration_metrics,
)


def _row(confidence, root_correct, exact=None, accepted=True):
    return {
        "confidence": confidence,
        "accepted": accepted,
        "root_correct": root_correct,
        "exact_root_set_correct": root_correct if exact is None else exact,
        "root_and_fault_correct": root_correct,
        "fault_class_correct": root_correct,
    }


def test_risk_coverage_perfect_ranker_has_zero_low_coverage_risk():
    # Confidence perfectly ranks correct (high) above wrong (low).
    rows = [
        _row(0.9, True), _row(0.8, True), _row(0.7, True),
        _row(0.3, False), _row(0.2, False),
    ]
    curve = risk_coverage_curve(rows, error_key="root")
    assert curve["constant_confidence"] is False
    # At 20% coverage (top-1) risk must be 0.
    assert risk_at_coverage(rows, 0.2, "root") == 0.0
    # Full coverage risk = 2/5.
    assert abs(curve["full_coverage_risk"] - 0.4) < 1e-9
    # A perfect ranker has lower AURC than the base error rate.
    assert curve["aurc"] < 0.4


def test_constant_confidence_is_flat_at_base_error_rate():
    # No selective ability: every case has the same confidence.
    rows = [_row(0.5, True), _row(0.5, False), _row(0.5, True), _row(0.5, False)]
    curve = risk_coverage_curve(rows, error_key="root")
    assert curve["constant_confidence"] is True
    # Flat curve at base error rate 0.5 regardless of coverage.
    assert risk_at_coverage(rows, 0.1, "root") == 0.5
    assert risk_at_coverage(rows, 1.0, "root") == 0.5
    assert abs(curve["aurc"] - 0.5) < 1e-9


def test_risk_coverage_analyze_artifact_reports_matched_coverage():
    artifact = {
        "dataset": {"sha256": "x"},
        "cases": [
            {"predictions": {
                "telco_marco": _row(0.95, True, accepted=True),
                "baseline": _row(0.0, False, accepted=True),
            }},
            {"predictions": {
                "telco_marco": _row(0.30, False, accepted=False),
                "baseline": _row(0.0, True, accepted=True),
            }},
        ],
    }
    analysis = rc_analyze(artifact, error_key="root", focus_method="telco_marco")
    # telco_marco accepts 1/2 cases.
    assert analysis["focus_accept_coverage"] == 0.5
    assert "telco_marco" in analysis["aurc"]
    # baseline has constant confidence -> flat.
    assert analysis["constant_confidence"]["baseline"] is True


def test_focus_curve_matches_the_deployed_acceptance_policy():
    artifact = {
        "dataset": {"sha256": "x"},
        "cases": [
            {"predictions": {
                "telco_marco": _row(0.99, True, accepted=False),
                "baseline": _row(0.8, True, accepted=True),
            }},
            {"predictions": {
                "telco_marco": _row(0.90, True, accepted=True),
                "baseline": _row(0.7, True, accepted=True),
            }},
            {"predictions": {
                "telco_marco": _row(0.80, False, accepted=True),
                "baseline": _row(0.6, False, accepted=True),
            }},
            {"predictions": {
                "telco_marco": _row(0.10, False, accepted=False),
                "baseline": _row(0.5, False, accepted=True),
            }},
        ],
    }
    analysis = rc_analyze(
        artifact,
        error_key="root",
        focus_method="telco_marco",
    )

    # The policy accepts two of four cases and gets one wrong.  A high-confidence
    # but gate-ineligible correct case must not manufacture a zero-risk curve.
    assert analysis["focus_accept_coverage"] == 0.5
    assert analysis["max_policy_coverage"]["telco_marco"] == 0.5
    assert (
        analysis["risk_at_matched_coverage"]["telco_marco"]["0.50"]
        == 0.5
    )
    assert (
        analysis["curves"]["telco_marco"]["full_coverage_risk"]
        == 0.5
    )


def test_tied_confidence_uses_expected_risk_not_dataset_order():
    first = [
        _row(0.9, True),
        _row(0.9, False),
        _row(0.2, True),
    ]
    reversed_tie = [
        _row(0.9, False),
        _row(0.9, True),
        _row(0.2, True),
    ]
    assert risk_at_coverage(first, 1 / 3, "root") == 0.5
    assert (
        risk_at_coverage(first, 1 / 3, "root")
        == risk_at_coverage(reversed_tie, 1 / 3, "root")
    )


def test_calibration_detects_overconfidence():
    # Confidence is systematically higher than accuracy.
    rows = [_row(0.9, False)] * 5 + [_row(0.9, True)] * 5
    m = calibration_metrics(rows, target="root", bins=10)
    assert m["mean_confidence"] == 0.9
    assert m["accuracy"] == 0.5
    assert abs(m["overconfidence"] - 0.4) < 1e-9
    assert m["ece"] > 0.3


def test_calibration_perfectly_calibrated_has_low_ece():
    # 30% confidence bin with 30% accuracy, 90% bin with 90% accuracy.
    rows = (
        [_row(0.3, True)] * 3 + [_row(0.3, False)] * 7
        + [_row(0.9, True)] * 9 + [_row(0.9, False)] * 1
    )
    m = calibration_metrics(rows, target="root", bins=10)
    assert m["ece"] < 0.05


def test_calibration_analyze_artifact_runs_over_methods():
    artifact = {
        "cases": [
            {"predictions": {"telco_marco": _row(0.8, True),
                             "baseline": _row(0.0, False)}},
            {"predictions": {"telco_marco": _row(0.2, False),
                             "baseline": _row(0.0, True)}},
        ],
    }
    analysis = cal_analyze(artifact, target="root")
    assert set(analysis["metrics"]) == {"telco_marco", "baseline"}
    assert analysis["metrics"]["baseline"]["constant_confidence"] is True
