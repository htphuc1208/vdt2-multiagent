import json
from pathlib import Path

import pytest

import telco_marco.cli as cli
from telco_marco.core.html_report import render_html
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.adapters import DictAdapter
from telco_marco.llm.backend import MockLLM


SAMPLE_INCIDENT = Path(__file__).parents[1] / "scenarios" / "dns_incident.json"


class CheckBackend:
    name = "deepseek"
    model = "test-model"

    def __init__(self):
        self.calls = []

    def complete(self, system, user, **kwargs):
        self.calls.append((system, user, kwargs))
        return "OK"


def test_llm_check_calls_provider_once_without_printing_key(monkeypatch, capsys):
    backend = CheckBackend()
    monkeypatch.setattr(cli, "get_backend", lambda provider, model: backend)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-must-not-appear")

    cli.main(["llm-check", "--llm-provider", "deepseek"])

    output = capsys.readouterr().out
    assert len(backend.calls) == 1
    assert "LLM check: OK" in output
    assert "provider=deepseek" in output
    assert "model=test-model" in output
    assert "secret-must-not-appear" not in output


def test_incident_file_runs_without_ground_truth_output(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "get_backend", lambda provider, model: MockLLM()
    )

    cli.main(["run", "--incident-file", str(SAMPLE_INCIDENT), "--debate"])

    output = capsys.readouterr().out
    assert "CORE-DNS1" in output
    assert "accepted=True" in output
    assert "Ground truth" not in output
    assert "Evaluation:" not in output


def test_evaluate_active_reports_recovery(capsys):
    cli.main(["evaluate-active", "--trials", "3", "--seed", "11"])

    output = capsys.readouterr().out
    assert "Active acquisition evaluation" in output
    assert "recovery      : 100.0%" in output
    assert "unsafe accept : 0.0%" in output


def test_evaluate_risk_reports_operating_point(capsys):
    cli.main([
        "evaluate-risk",
        "--trials", "6",
        "--seed", "11",
        "--thresholds", "0.35,0.55",
    ])

    output = capsys.readouterr().out
    assert "Selective risk-coverage evaluation" in output
    assert "score_only" in output
    assert "ewac_u_gated" in output
    assert "Recommended EWAC-U operating point" in output


def test_evaluate_risk_control_reports_heldout(capsys):
    cli.main([
        "evaluate-risk-control",
        "--cal-trials", "6",
        "--test-trials", "6",
        "--seed", "11",
        "--thresholds", "0.35,0.55",
    ])

    output = capsys.readouterr().out
    assert "Risk-controlled EWAC-U evaluation" in output
    assert "calibration" in output
    assert "held-out" in output


def test_evaluate_risk_bound_reports_upper_bound(capsys):
    cli.main([
        "evaluate-risk-bound",
        "--cal-trials", "18",
        "--test-trials", "18",
        "--seed", "11",
        "--thresholds", "0.35,0.55",
        "--target-risk", "0.25",
    ])

    output = capsys.readouterr().out
    assert "Statistical risk-bound EWAC-U evaluation" in output
    assert "risk UB" in output
    assert "held-out" in output


def test_evaluate_concurrent_reports_safe_escalation(capsys):
    cli.main(["evaluate-concurrent", "--trials", "5", "--seed", "11"])

    output = capsys.readouterr().out
    assert "Concurrent-fault safety evaluation" in output
    assert "structured decomposition: 100.0%" in output
    assert "exact root-set accuracy : 100.0%" in output
    assert "safe escalation        : 100.0%" in output
    assert "unsafe single accept   : 0.0%" in output


def test_benchmark_export_and_dataset_evaluation(tmp_path, capsys):
    dataset = tmp_path / "fixture.jsonl"
    artifact = tmp_path / "results.json"

    cli.main([
        "benchmark-export",
        "--output", str(dataset),
        "--trials", "6",
        "--seed", "19",
    ])
    cli.main([
        "evaluate-dataset",
        "--dataset", str(dataset),
        "--output", str(artifact),
        "--bootstrap-samples", "20",
        "--llm-provider", "mock",
    ])

    output = capsys.readouterr().out
    assert "Benchmark JSONL written" in output
    assert "External dataset benchmark" in output
    assert "Label isolation: enabled" in output
    result = json.loads(artifact.read_text())
    assert result["protocol"]["label_isolation"] is True
    assert result["dataset"]["case_count"] > 0


def test_calibrated_arbiter_reports_policy(tmp_path, capsys):
    dataset = tmp_path / "fixture.jsonl"
    artifact = tmp_path / "arbiter.json"
    auto_artifact = tmp_path / "arbiter-auto.json"

    cli.main([
        "benchmark-export",
        "--output", str(dataset),
        "--trials", "8",
        "--seed", "23",
        "--calibration-fraction", "0.5",
    ])
    cli.main([
        "evaluate-calibrated-arbiter",
        "--dataset", str(dataset),
        "--output", str(artifact),
        "--bootstrap-samples", "5",
        "--llm-provider", "mock",
    ])

    output = capsys.readouterr().out
    assert "Reliability-calibrated expert arbiter" in output
    assert "calibrated_metric_arbiter" in output
    result = json.loads(artifact.read_text())
    assert result["protocol"]["policy_granularity"] == "source_root_confidence"
    assert result["protocol"]["requested_policy_granularity"] == (
        "source_root_confidence"
    )
    assert result["policy_selection"]["selection_method"] == "fixed"
    assert "calibration_policy" in result
    assert "arbiter_selection_summary" in result
    assert result["arbiter_selection_summary"]["selected_method_counts"]
    assert result["arbiter_defense_card"]["policy_selection"][
        "uses_heldout_test_labels"
    ] is False
    assert result["arbiter_defense_card"]["safety_position"][
        "metric_only_automation_abstention"
    ] is True
    assert result["arbiter_defense_card"]["paired_root_deltas"]
    assert result["policy_sensitivity_audit"][
        "uses_heldout_test_labels_for_selection"
    ] is False
    assert result["profile_reranker_policy"][
        "selection_method"
    ] == "calibration_only_shortlist_reranker"
    assert result["profile_reranker_policy_selection"][
        "selection_method"
    ] == "calibration_cv"
    assert result["profile_reranker_policy_selection"]["selected_config"][
        "scoring_mode"
    ] in {"max_wilson", "sum_logodds"}
    assert result["profile_reranker_shortlist_audit"][
        "purpose"
    ].startswith("Post-hoc held-out audit")
    assert result["profile_reranker_shortlist_audit"]["overall"]["3"][
        "total"
    ] == result["dataset"]["case_count"]
    assert result["operating_point_sensitivity_audit"][
        "uses_heldout_test_labels_for_selection"
    ] is False
    assert result["operating_point_sensitivity_audit"]["default"][
        "min_support"
    ] == result["protocol"]["min_support"]
    assert result["operating_point_sensitivity_audit"]["grid"]
    assert set(result["policy_sensitivity_audit"]["policies"]) == {
        "source",
        "source_root",
        "source_confidence",
        "source_root_confidence",
    }
    assert "calibrated_metric_arbiter" in result["metrics"]

    cli.main([
        "evaluate-calibrated-arbiter",
        "--dataset", str(dataset),
        "--output", str(auto_artifact),
        "--bootstrap-samples", "5",
        "--policy-granularity", "auto",
        "--llm-provider", "mock",
    ])
    auto_result = json.loads(auto_artifact.read_text())
    assert auto_result["protocol"]["requested_policy_granularity"] == "auto"
    assert auto_result["protocol"]["policy_granularity"] in {
        "source",
        "source_root",
        "source_confidence",
        "source_root_confidence",
    }
    assert auto_result["policy_selection"]["selection_method"] == (
        "calibration_cv"
    )
    assert auto_result["policy_selection"]["scores"]
    assert auto_result["arbiter_defense_card"]["policy_selection"][
        "selection_method"
    ] == "calibration_cv"


def test_external_incident_html_omits_ground_truth():
    payload = json.loads(SAMPLE_INCIDENT.read_text())
    inc = DictAdapter(payload).build_incident()
    result = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)

    html = render_html(result.blackboard, inc)

    assert "Core DNS resolution failure" in html
    assert "Ground truth" not in html


def test_scenario_and_incident_file_are_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "run", "--scenario", "0",
            "--incident-file", str(SAMPLE_INCIDENT),
        ])
    assert exc.value.code == 2


def test_missing_incident_file_is_rejected(tmp_path):
    with pytest.raises(SystemExit, match="Incident file not found"):
        cli.main(["run", "--incident-file", str(tmp_path / "missing.json")])


def test_invalid_incident_json_is_rejected(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{not-json")
    with pytest.raises(SystemExit, match="Invalid incident JSON"):
        cli.main(["run", "--incident-file", str(path)])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"topology": []}, "topology must contain at least one element"),
        (
            {
                "topology": [
                    {"id": "NODE-1", "domain": "CORE", "parents": []}
                ],
                "alarms": [
                    {"ne_id": "MISSING", "alarm_type": "Failure", "severity": "major"}
                ],
            },
            "alarms\\[0\\] references unknown node",
        ),
    ],
)
def test_invalid_incident_payload_is_rejected(tmp_path, payload, message):
    path = tmp_path / "incident.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(SystemExit, match=message):
        cli.main(["run", "--incident-file", str(path)])


def test_real_provider_failure_stops_cli_and_redacts_key(monkeypatch):
    secret = "secret-key-in-error"

    class FailingBackend:
        name = "deepseek"
        model = "test-model"

        def complete(self, system, user, **kwargs):
            raise RuntimeError(f"authentication failed for {secret}")

    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    monkeypatch.setattr(
        cli, "get_backend", lambda provider, model: FailingBackend()
    )

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--scenario", "0", "--llm-provider", "deepseek"])

    message = str(exc.value)
    assert "LLM request failed" in message
    assert secret not in message
    assert "<redacted>" in message
