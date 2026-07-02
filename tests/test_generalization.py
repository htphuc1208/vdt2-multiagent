"""Tests for cross-dataset reranker generalization audit."""
from telco_marco.generalization import (
    analyze_artifact,
    cross_suite_matrix,
    _suite_of,
)


def _case(source, truth_root, ranking):
    return {
        "source": source,
        "truth": {"roots": [truth_root], "fault_classes": ["cpu"]},
        "predictions": {
            "telco_marco": {
                "root": ranking[0]["root"],
                "fault_class": ranking[0].get("fault_class", "cpu"),
                "confidence": ranking[0].get("confidence", 0.9),
                "ranking": ranking,
            }
        },
    }


def _rank(root, rank, fault="cpu", confidence=0.9):
    return {"root": root, "rank": rank, "fault_class": fault,
            "confidence": confidence}


def test_suite_of_parses_rcaeval_sources():
    assert _suite_of("RCAEval-RE1-OB") == "RE1"
    assert _suite_of("RCAEval-RE3-TT") == "RE3"
    assert _suite_of("operator-A") == "operator-A"


def test_cross_suite_matrix_reports_in_and_cross_lift():
    # Two suites with the same transferable pattern: rank-2 is the true root.
    # A reranker trained on transferable features should transfer across suites.
    cases = []
    for _ in range(6):
        cases.append(_case(
            "RCAEval-RE1-OB", "db",
            [_rank("frontend", 1), _rank("db", 2)],
        ))
    for _ in range(6):
        cases.append(_case(
            "RCAEval-RE3-OB", "cache",
            [_rank("frontend", 1), _rank("cache", 2)],
        ))
    result = cross_suite_matrix(
        cases,
        feature_order=("fault_rank", "rank_only"),
        top_k=3,
        min_support=2,
        scoring_mode="sum_logodds",
    )
    assert set(result["suites"]) == {"RE1", "RE3"}
    # Cross-suite cells must exist.
    assert "RE3" in result["matrix"]["RE1"]
    # The transferable rank-2 pattern should lift accuracy off the rank-1 baseline.
    assert result["matrix"]["RE1"]["RE3"]["reference_top1"] == 0.0
    assert result["matrix"]["RE1"]["RE3"]["reranked_top1"] > 0.0


def test_source_keyed_features_do_not_transfer_cross_suite():
    # source_root buckets cannot match a different suite's source string, so the
    # cross-suite reranker must fall back (no transfer): the audit should expose
    # this as a high fallback rate, not a phantom gain.
    cases = []
    for _ in range(6):
        cases.append(_case(
            "RCAEval-RE1-OB", "db",
            [_rank("frontend", 1), _rank("db", 2)],
        ))
    for _ in range(6):
        cases.append(_case(
            "RCAEval-RE3-OB", "cache",
            [_rank("frontend", 1), _rank("cache", 2)],
        ))
    result = cross_suite_matrix(
        cases,
        feature_order=("source_root", "source_rank"),
        top_k=3,
        min_support=2,
        scoring_mode="sum_logodds",
    )
    # Cross-suite cell must have full fallback (source string never matches).
    assert result["matrix"]["RE1"]["RE3"]["fallback_rate"] == 1.0


def test_analyze_artifact_requires_cases():
    try:
        analyze_artifact({"cases": []})
    except ValueError:
        return
    raise AssertionError("expected ValueError on empty cases")
