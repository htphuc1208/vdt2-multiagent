import json

import pytest

from telco_marco.agents.expert_arbiter import ReliabilityArbiterAgent
from telco_marco.benchmark import (
    BenchmarkDataError,
    PROFILE_RERANKER_METHOD,
    _fit_profile_reranker,
    _inject_profile_reranker_predictions,
    _inference_view,
    build_synthetic_benchmark_cases,
    incident_to_payload,
    load_benchmark_jsonl,
    run_dataset_benchmark,
    write_benchmark_jsonl,
)
from telco_marco.data.adapters import DictAdapter
from telco_marco.data.generator import build_concurrent_scenario, build_scenario
from telco_marco.llm.backend import MockLLM


def _arbiter_case(
    source,
    telco_root,
    telco_ok,
    baro_root,
    baro_ok,
    telco_confidence=0.90,
    baro_confidence=0.0,
):
    return {
        "source": source,
        "predictions": {
            "telco_marco": {
                "root": telco_root,
                "root_correct": telco_ok,
                "confidence": telco_confidence,
            },
            "baro_public": {
                "root": baro_root,
                "root_correct": baro_ok,
                "confidence": baro_confidence,
            },
        },
    }


def _reranker_case(source, truth_root, ranking):
    top = ranking[0]
    return {
        "source": source,
        "truth": {
            "roots": [truth_root],
            "fault_classes": [top.get("fault_class", "cpu")],
        },
        "predictions": {
            "telco_marco": {
                "root": top["root"],
                "roots": [top["root"]],
                "fault_class": top.get("fault_class", "cpu"),
                "accepted": False,
                "confidence": top.get("confidence", 0.90),
                "latency_ms": 1.0,
                "ranking": ranking,
            },
        },
    }


def test_profile_reranker_uses_calibration_shortlist_not_test_labels():
    ranking = [
        {"rank": 1, "root": "symptom-gateway", "fault_class": "cpu", "confidence": 0.95},
        {"rank": 2, "root": "root-db", "fault_class": "cpu", "confidence": 0.88},
        {"rank": 3, "root": "cache", "fault_class": "cpu", "confidence": 0.50},
    ]
    calibration_cases = [
        _reranker_case("RE1-X", "root-db", ranking),
        _reranker_case("RE1-X", "root-db", ranking),
    ]
    policy = _fit_profile_reranker(
        calibration_cases,
        top_k=3,
        min_support=2,
        reliability_confidence=0.80,
    )
    test_artifact = {
        "cases": [_reranker_case("RE1-X", "root-db", ranking)],
        "metrics": {},
    }

    summary = _inject_profile_reranker_predictions(
        test_artifact,
        policy,
        confidence=0.95,
    )
    prediction = test_artifact["cases"][0]["predictions"][
        PROFILE_RERANKER_METHOD
    ]

    assert prediction["root"] == "root-db"
    assert prediction["reranker_rank"] == 2
    assert prediction["root_correct"] is True
    assert prediction["accepted"] is False
    assert summary["selected_by_counts"]
    assert PROFILE_RERANKER_METHOD in test_artifact["metrics"]


def test_reliability_arbiter_routes_to_source_root_expert():
    calibration_cases = [
        _arbiter_case("RAN", "pod-a", False, "pod-x", True),
        _arbiter_case("RAN", "pod-b", False, "pod-x", True),
        _arbiter_case("RAN", "pod-a", True, "pod-y", False),
    ]
    arbiter = ReliabilityArbiterAgent(
        candidate_methods=["telco_marco", "baro_public"],
        policy_granularity="source_root",
        min_support=2,
        reliability_confidence=0.80,
    )

    selection = arbiter.fit(calibration_cases).select(
        _arbiter_case("RAN", "pod-c", False, "pod-x", False)
    )

    assert selection.method == "baro_public"
    assert selection.selected_by == "source_root"
    assert selection.support["baro_public"] == 2
    assert "source/predicted-root reliability" in selection.rationale


def test_reliability_arbiter_falls_back_when_root_support_is_sparse():
    calibration_cases = [
        _arbiter_case("CORE", "db-a", True, "queue-a", False),
        _arbiter_case("CORE", "db-b", True, "queue-b", False),
        _arbiter_case("CORE", "db-c", False, "queue-c", True),
    ]
    arbiter = ReliabilityArbiterAgent(
        candidate_methods=["telco_marco", "baro_public"],
        policy_granularity="source_root",
        min_support=2,
        reliability_confidence=0.80,
    )

    selection = arbiter.fit(calibration_cases).select(
        _arbiter_case("CORE", "db-unseen", False, "queue-unseen", False)
    )

    assert selection.method == "telco_marco"
    assert selection.selected_by == "source_fallback"
    assert selection.support["telco_marco"] == 3
    assert "support too sparse" in selection.rationale


def test_reliability_arbiter_calibrates_confidence_by_source():
    calibration_cases = [
        _arbiter_case(
            "TRANSPORT",
            "svc-a",
            False,
            "svc-x",
            True,
            telco_confidence=0.98,
            baro_confidence=0.40,
        ),
        _arbiter_case(
            "TRANSPORT",
            "svc-b",
            False,
            "svc-y",
            True,
            telco_confidence=0.97,
            baro_confidence=0.40,
        ),
        _arbiter_case(
            "TRANSPORT",
            "svc-c",
            True,
            "svc-z",
            False,
            telco_confidence=0.74,
            baro_confidence=0.40,
        ),
    ]
    arbiter = ReliabilityArbiterAgent(
        candidate_methods=["telco_marco", "baro_public"],
        policy_granularity="source_root_confidence",
        min_support=2,
        reliability_confidence=0.80,
    )

    selection = arbiter.fit(calibration_cases).select(
        _arbiter_case(
            "TRANSPORT",
            "svc-new",
            False,
            "svc-x",
            False,
            telco_confidence=0.99,
            baro_confidence=0.40,
        )
    )

    assert selection.method == "baro_public"
    assert selection.selected_by == "source_root_confidence"
    assert selection.selected_features["telco_marco"] == "source_confidence"
    assert selection.selected_features["baro_public"] == "source_confidence"
    assert "source-confidence" in selection.rationale

    summary = arbiter.fit(calibration_cases).summary()
    by_method = summary["TRANSPORT"]["confidence_bucket_reliability_by_method"]
    assert by_method["telco_marco"][">=0.95"]["accuracy"] == 0.0
    assert by_method["telco_marco"][">=0.95"]["total"] == 2
    assert by_method["baro_public"]["<0.50"]["accuracy"] == pytest.approx(2 / 3)


def test_reliability_arbiter_ignores_zero_confidence_as_missing():
    calibration_cases = [
        _arbiter_case("EDGE", "svc-a", True, "svc-x", False, 0.96, 0.0),
        _arbiter_case("EDGE", "svc-b", True, "svc-x", False, 0.97, 0.0),
    ]
    policy = ReliabilityArbiterAgent(
        candidate_methods=["telco_marco", "baro_public"],
        policy_granularity="source_root_confidence",
        min_support=2,
        reliability_confidence=0.80,
    ).fit(calibration_cases)

    summary = policy.summary()
    assert summary["EDGE"]["confidence_bucket_reliability_by_method"][
        "baro_public"
    ] == {}

    selection = policy.select(
        _arbiter_case(
            "EDGE",
            "svc-new",
            False,
            "svc-x",
            False,
            telco_confidence=0.98,
            baro_confidence=0.0,
        )
    )
    assert selection.selected_features["baro_public"] == "source_root"


def test_benchmark_roundtrip_preserves_multi_root_labels(tmp_path):
    incident = build_concurrent_scenario(0, seed=31)
    payload = incident_to_payload(incident)
    rebuilt = DictAdapter(payload).build_incident()

    assert set(rebuilt.ground_truth_roots) == set(incident.ground_truth_roots)
    assert (
        rebuilt.meta["concurrent_fault_classes"]
        == incident.meta["concurrent_fault_classes"]
    )

    path = tmp_path / "multi.jsonl"
    path.write_text(json.dumps({
        "case_id": "multi-1",
        "split": "test",
        "source": "unit-test",
        "tags": ["multi-root"],
        "incident": payload,
    }) + "\n")
    dataset = load_benchmark_jsonl(path)
    assert dataset.cases[0].case_id == "multi-1"
    assert set(dataset.cases[0].incident.ground_truth_roots) == set(
        incident.ground_truth_roots
    )


def test_inference_view_strips_all_evaluation_labels():
    incident = build_concurrent_scenario(0, seed=11)
    view = _inference_view(incident)

    assert view.ground_truth_root == ""
    assert view.ground_truth_roots == []
    assert view.ground_truth_fault_class == ""
    assert "concurrent_fault_classes" not in view.meta
    # Original labels remain available only to the outer scorer.
    assert incident.ground_truth_root
    assert len(incident.ground_truth_roots) == 2


def test_loader_rejects_missing_labels_and_duplicate_ids(tmp_path):
    payload = incident_to_payload(build_scenario(0, seed=3))
    payload["ground_truth_root"] = ""
    payload["ground_truth_roots"] = []
    payload["ground_truth_fault_class"] = ""
    missing = tmp_path / "missing.jsonl"
    missing.write_text(json.dumps(payload) + "\n")
    with pytest.raises(BenchmarkDataError, match="no root-cause label"):
        load_benchmark_jsonl(missing)

    valid = incident_to_payload(build_scenario(0, seed=4))
    duplicate = tmp_path / "duplicate.jsonl"
    record = {
        "case_id": "same",
        "split": "test",
        "incident": valid,
    }
    duplicate.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
    with pytest.raises(BenchmarkDataError, match="duplicate case_id"):
        load_benchmark_jsonl(duplicate)


def test_dataset_benchmark_writes_reproducible_statistical_artifact(tmp_path):
    cases = build_synthetic_benchmark_cases(
        trials=8,
        seed=13,
        noise="mixed_safety",
        calibration_fraction=0.25,
    )
    dataset_path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")
    output_path = tmp_path / "results.json"

    artifact = run_dataset_benchmark(
        dataset_path,
        split="test",
        output_path=output_path,
        backend=MockLLM(),
        bootstrap_samples=50,
        seed=13,
    )

    persisted = json.loads(output_path.read_text())
    assert persisted["dataset"]["sha256"] == artifact["dataset"]["sha256"]
    assert persisted["protocol"]["label_isolation"] is True
    assert persisted["protocol"]["software_version"] == "0.1.0"
    assert persisted["protocol"]["llm_backend"]["provider"] == "mock"
    assert persisted["dataset"]["case_count"] == 6
    assert "diagnostic_root_accuracy_ci" in persisted["metrics"]["telco_marco"]
    comparison = persisted["paired_comparisons_vs_telco_marco"]["single_agent"]
    assert "confidence_interval" in comparison["diagnostic_root_accuracy"]
    assert "mcnemar_exact_p" in comparison["diagnostic_root_accuracy"]
    assert len(persisted["cases"]) == 6


def test_direct_llm_benchmark_requires_real_backend(tmp_path):
    cases = build_synthetic_benchmark_cases(trials=2, seed=5)
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")
    with pytest.raises(ValueError, match="real LLM backend"):
        run_dataset_benchmark(
            path,
            include_direct_llm=True,
            backend=MockLLM(),
        )


def test_external_predictions_are_case_aligned_and_scored(tmp_path):
    cases = build_synthetic_benchmark_cases(
        trials=4,
        seed=23,
        noise="hard",
        calibration_fraction=0.0,
    )
    dataset = write_benchmark_jsonl(cases, tmp_path / "dataset.jsonl")
    predictions = tmp_path / "external.jsonl"
    predictions.write_text("\n".join(
        json.dumps({
            "case_id": case.case_id,
            "method": "external_sota",
            "root": case.incident.ground_truth_root,
            "roots": case.incident.ground_truth_roots,
            "fault_class": case.incident.ground_truth_fault_class,
            "accepted": True,
        })
        for case in cases
    ) + "\n")

    artifact = run_dataset_benchmark(
        dataset,
        prediction_paths=[predictions],
        backend=MockLLM(),
        bootstrap_samples=20,
    )
    assert artifact["metrics"]["external_sota"]["diagnostic_root_accuracy"] == 1.0
    assert artifact["metrics"]["external_sota"]["exact_root_set_accuracy"] == 1.0
    assert artifact["protocol"]["external_prediction_files"][0]["sha256"]
    assert "external_sota" in artifact["paired_comparisons_vs_telco_marco"]

    predictions.write_text(predictions.read_text().splitlines()[0] + "\n")
    with pytest.raises(BenchmarkDataError, match="is missing 3 selected case"):
        run_dataset_benchmark(
            dataset,
            prediction_paths=[predictions],
            backend=MockLLM(),
        )
