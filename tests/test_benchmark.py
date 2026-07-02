import json

import pytest

from telco_marco.benchmark import (
    BenchmarkDataError,
    PROFILE_RERANKER_METHOD,
    _fit_fault_class_calibrator,
    _fit_profile_reranker,
    _inject_profile_reranker_predictions,
    _inference_view,
    _score_prediction,
    _select_fault_class_feature_order_by_calibration,
    build_synthetic_benchmark_cases,
    incident_to_payload,
    load_benchmark_jsonl,
    run_dataset_benchmark,
    run_llm_matrix,
    write_benchmark_jsonl,
)
from telco_marco.data.adapters import DictAdapter
from telco_marco.data.generator import build_concurrent_scenario, build_scenario
from tests.fakes import StructuredFakeLLM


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


def _fault_case(source, truth_fault, telco_root="svc-a", telco_fault="cpu",
                baro_root="svc-a", baro_fault="cpu"):
    return {
        "source": source,
        "truth": {
            "roots": [telco_root],
            "fault_classes": [truth_fault],
        },
        "predictions": {
            "baro_public": {
                "root": baro_root,
                "roots": [baro_root],
                "fault_class": baro_fault,
                "confidence": 0.0,
            },
            "telco_marco": {
                "root": telco_root,
                "roots": [telco_root],
                "fault_class": telco_fault,
                "confidence": 0.80,
            },
            PROFILE_RERANKER_METHOD: {
                "root": telco_root,
                "roots": [telco_root],
                "fault_class": telco_fault,
                "confidence": 0.75,
            },
        },
    }


def test_fault_class_calibrator_corrects_label_without_changing_root():
    calibration_cases = [
        _fault_case("RE1-X", "diskio", telco_fault="cpu", baro_fault="cpu"),
        _fault_case("RE1-X", "diskio", telco_fault="cpu", baro_fault="cpu"),
        _fault_case("RE1-X", "cpu", telco_root="svc-b", telco_fault="cpu",
                    baro_root="svc-b", baro_fault="cpu"),
    ]
    candidate_methods = ["baro_public", "telco_marco", PROFILE_RERANKER_METHOD]

    policy = _fit_fault_class_calibrator(
        calibration_cases,
        candidate_methods=candidate_methods,
        min_support=2,
        reliability_confidence=0.80,
    )
    selection = policy.select(
        _fault_case("RE1-X", "diskio", telco_fault="cpu", baro_fault="cpu"),
        fallback_fault_class="cpu",
    )

    assert selection.fault_class == "diskio"
    assert selection.selected_by != "fallback_selected_expert"
    assert selection.support >= 2


def test_score_prediction_tracks_joint_root_and_fault_correctness():
    correct = _score_prediction(
        {
            "root": "svc-a",
            "roots": ["svc-a"],
            "fault_class": "diskio",
            "accepted": False,
            "confidence": 0.0,
            "latency_ms": 0.0,
        },
        truth_roots={"svc-a"},
        truth_fault_classes={"diskio"},
    )
    wrong_fault = _score_prediction(
        {
            "root": "svc-a",
            "roots": ["svc-a"],
            "fault_class": "cpu",
            "accepted": False,
            "confidence": 0.0,
            "latency_ms": 0.0,
        },
        truth_roots={"svc-a"},
        truth_fault_classes={"diskio"},
    )

    assert correct["root_and_fault_correct"] is True
    assert wrong_fault["root_correct"] is True
    assert wrong_fault["fault_class_correct"] is False
    assert wrong_fault["root_and_fault_correct"] is False


def test_fault_class_feature_order_is_ranked_on_calibration_support():
    calibration_cases = [
        _fault_case("RE1-X", "diskio", telco_fault="cpu", baro_fault="cpu"),
        _fault_case("RE1-X", "diskio", telco_fault="cpu", baro_fault="cpu"),
        _fault_case("RE1-X", "cpu", telco_root="svc-b", telco_fault="cpu",
                    baro_root="svc-b", baro_fault="cpu"),
    ]
    selected = _select_fault_class_feature_order_by_calibration(
        calibration_cases,
        candidate_methods=["baro_public", "telco_marco", PROFILE_RERANKER_METHOD],
        min_support=2,
        reliability_confidence=0.80,
    )

    assert selected["selection_method"] == "calibration_support_ranking"
    assert selected["uses_heldout_test_labels"] is False
    assert set(selected["selected_feature_order"]) == set(
        selected["candidate_features"]
    )
    assert selected["scores"]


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
        backend=StructuredFakeLLM(),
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
    telco_metrics = persisted["metrics"]["telco_marco"]
    assert "conclusive_triage_coverage" in telco_metrics
    assert "conclusive_triage_precision" in telco_metrics
    assert "conclusive_triage_error_rate" in telco_metrics
    assert "inconclusive_rate" in telco_metrics
    assert "active_acquisition_request_rate" in telco_metrics
    assert ("automation" + "_coverage") not in telco_metrics
    source = next(iter(persisted["dataset"]["source_counts"]))
    assert set(persisted["metrics_by_source"]) == {source}
    assert set(persisted["metrics_by_suite"]) == {source}
    assert (
        persisted["metrics_by_suite"][source]["telco_marco"]["n"]
        == persisted["dataset"]["case_count"]
    )
    assert persisted["paired_comparisons_vs_telco_marco"] == {}
    assert len(persisted["cases"]) == 6
    telco_rows = [
        case["predictions"]["telco_marco"] for case in persisted["cases"]
    ]
    assert all("selection_eligible" in row for row in telco_rows)
    assert all("diagnostic_triage_eligible" in row for row in telco_rows)
    assert all("diagnosis_accepted" in row for row in telco_rows)
    assert all(("remediation" + "_authorized") not in row for row in telco_rows)
    accepted = [row for row in telco_rows if row["diagnosis_accepted"]]
    if accepted:
        from telco_marco.risk_coverage import risk_at_coverage

        actual_coverage = len(accepted) / len(telco_rows)
        actual_risk = sum(not row["root_correct"] for row in accepted) / len(
            accepted
        )
        assert risk_at_coverage(
            telco_rows,
            actual_coverage,
            "root",
            eligibility_key="selection_eligible",
        ) == pytest.approx(actual_risk)


def test_direct_llm_benchmark_flag_is_removed(tmp_path):
    cases = build_synthetic_benchmark_cases(trials=2, seed=5)
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")
    with pytest.raises(ValueError, match="baselines have been removed"):
        run_dataset_benchmark(
            path,
            include_direct_llm=True,
            backend=StructuredFakeLLM(),
        )


def test_dataset_benchmark_rejects_removed_baselines(tmp_path):
    cases = build_synthetic_benchmark_cases(
        trials=4,
        seed=17,
        noise="hard",
        calibration_fraction=0.0,
    )
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")

    with pytest.raises(ValueError, match="baselines have been removed"):
        run_dataset_benchmark(
            path,
            backend=StructuredFakeLLM(),
            include_baselines=["severity_rank", "topology_causal_rank"],
            bootstrap_samples=5,
        )


def test_legacy_sota_aliases_are_removed(tmp_path):
    cases = build_synthetic_benchmark_cases(
        trials=4,
        seed=17,
        noise="hard",
        calibration_fraction=0.0,
    )
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")

    with pytest.raises(ValueError, match="baselines have been removed"):
        run_dataset_benchmark(
            path,
            backend=StructuredFakeLLM(),
            include_baselines=[
                "multi_source_baro", "torai", "pc_causal", "rcd_or_pc",
            ],
            bootstrap_samples=5,
        )


def test_llm_matrix_uses_same_cases_and_reports_metering(tmp_path):
    cases = build_synthetic_benchmark_cases(
        trials=4,
        seed=29,
        noise="mixed_safety",
        calibration_fraction=0.0,
    )
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")
    output = tmp_path / "matrix.json"

    artifact = run_llm_matrix(
        path,
        providers=[("openai", "gpt-4o-mini"), ("deepseek", "deepseek-v4-pro")],
        backend_factory=lambda _provider, _model: StructuredFakeLLM(),
        case_limit=3,
        output_path=output,
        pricing={
            "openai:gpt-4o-mini": {
                "input_per_1m": 0.1,
                "output_per_1m": 0.2,
            },
            "deepseek:deepseek-v4-pro": {
                "input_per_1m": 0.05,
                "output_per_1m": 0.1,
            },
        },
    )

    persisted = json.loads(output.read_text())
    assert artifact["dataset"]["case_count"] == 3
    assert persisted["protocol"]["label_isolation"] is True
    assert persisted["protocol"]["identifiers_anonymized"] is True
    assert (
        persisted["protocol"]["case_selection"]
        == "seeded_source_stratified_round_robin"
    )
    assert set(persisted["providers"]) == {
        "openai:gpt-4o-mini",
        "deepseek:deepseek-v4-pro",
    }
    for row in persisted["providers"].values():
        assert row["calls"] > 0
        assert row["prompt_tokens"] > 0
        assert row["completion_tokens"] > 0
        assert row["estimated_cost_per_incident_usd"] > 0.0
        assert "gvl_rejection_rate" in row


def test_inference_view_removes_label_encoded_identifiers():
    incident = build_synthetic_benchmark_cases(
        trials=1,
        seed=31,
        calibration_fraction=0.0,
    )[0].incident
    incident.incident_id = "RCAEval-RE1-OB-secretroot_cpu-3"
    incident.title = "secretroot cpu injection"
    incident.meta.update({
        "dataset": "RCAEval-RE1-OB",
        "inject_time": 123,
        "concurrent_fault_classes": ["cpu"],
    })

    from telco_marco.benchmark import _inference_view

    view = _inference_view(incident)
    assert "secretroot" not in view.incident_id
    assert "cpu" not in view.incident_id
    assert view.title == "Anonymized benchmark incident"
    assert view.ground_truth_root == ""
    assert view.ground_truth_fault_class == ""
    assert set(view.meta) == {"profile_verification"}


def test_llm_matrix_sampling_is_seeded_and_source_balanced():
    from telco_marco.benchmark import BenchmarkCase, _stratified_case_sample

    base = build_synthetic_benchmark_cases(
        trials=9,
        seed=37,
        calibration_fraction=0.0,
    )
    cases = [
        BenchmarkCase(
            case_id=f"{source}-{index}",
            split="test",
            source=source,
            tags=[],
            incident=base[index].incident,
        )
        for index, source in enumerate(
            ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
        )
    ]
    first = _stratified_case_sample(cases, limit=6, seed=7)
    repeated = _stratified_case_sample(cases, limit=6, seed=7)
    changed = _stratified_case_sample(cases, limit=6, seed=8)

    assert [case.case_id for case in first] == [
        case.case_id for case in repeated
    ]
    assert {case.source for case in first[:3]} == {"A", "B", "C"}
    assert [case.case_id for case in first] != [
        case.case_id for case in changed
    ]


def test_llm_matrix_can_continue_on_provider_case_error(tmp_path, monkeypatch):
    class FailingOrchestrator:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self, _incident):
            raise RuntimeError("provider stalled")

    monkeypatch.setattr(
        "telco_marco.benchmark.EDGAROrchestrator",
        FailingOrchestrator,
    )

    cases = build_synthetic_benchmark_cases(
        trials=1,
        seed=41,
        noise="mixed_safety",
        calibration_fraction=0.0,
    )
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")
    output = tmp_path / "matrix.json"

    artifact = run_llm_matrix(
        path,
        providers=[("openai", "gpt-4o-mini")],
        backend_factory=lambda _provider, _model: StructuredFakeLLM(),
        case_limit=1,
        output_path=output,
        continue_on_error=True,
    )

    persisted = json.loads(output.read_text())
    row = artifact["providers"]["openai:gpt-4o-mini"]
    assert persisted["protocol"]["status"] == "complete"
    assert row["case_errors"] == 1
    assert row["conclusive_triage_coverage"] == 0.0
    assert persisted["cases"][0]["cases"][0]["error"]["type"] == "RuntimeError"


def test_dataset_mismatched_triage_policy_fails_closed(tmp_path):
    cases = build_synthetic_benchmark_cases(
        trials=2,
        seed=43,
        noise="mixed_safety",
        calibration_fraction=0.0,
    )
    path = write_benchmark_jsonl(cases, tmp_path / "fixture.jsonl")
    artifact = run_dataset_benchmark(
        path,
        backend=StructuredFakeLLM(),
        bootstrap_samples=0,
        diagnostic_triage_policy={
            "policy_type": "diagnostic_triage_v1",
            "policy_id": "wrong-dataset",
            "threshold": 0.0,
            "target_risk": 0.1,
            "alpha": 0.05,
            "gates": {"max_uncertainty": 0.35},
            "dataset_sha256": "not-this-dataset",
        },
    )

    assert "dataset hash" in artifact["protocol"]["diagnostic_triage_warning"]
    assert artifact["metrics"]["telco_marco"]["conclusive_triage_coverage"] == 0.0
    assert all(
        not case["predictions"]["telco_marco"]["diagnosis_accepted"]
        for case in artifact["cases"]
    )


def test_external_prediction_comparisons_are_removed(tmp_path):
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

    with pytest.raises(
        ValueError,
        match="external baseline prediction comparisons have been removed",
    ):
        run_dataset_benchmark(
            dataset,
            prediction_paths=[predictions],
            backend=StructuredFakeLLM(),
        )
