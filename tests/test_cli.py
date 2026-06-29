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


def test_evaluate_sota_readiness_exports_artifact(tmp_path, capsys):
    artifact = tmp_path / "sota-readiness.json"

    cli.main([
        "evaluate-sota-readiness",
        "--trials", "3",
        "--seed", "11",
        "--output", str(artifact),
        "--llm-provider", "mock",
    ])

    output = capsys.readouterr().out
    assert "SOTA readiness evaluation" in output
    assert "TAMO-style multimodal perception" in output
    assert "Flow-of-Action SOP constraint" in output
    assert "Defense-card claims" in output
    assert "SOTA readiness JSON written" in output

    result = json.loads(artifact.read_text())
    summary = result["summary"]
    assert summary["trials"] == 3
    assert summary["mean_readiness_score"] >= 0.75
    assert summary["artifact_coverage"]["sota_alignment_card"] == 1.0
    assert summary["artifact_coverage"]["llm_usage_audit"] == 1.0
    assert summary["artifact_coverage"]["diagnostic_tool_audit"] == 1.0
    assert summary["artifact_coverage"]["consensus_robustness_audit"] == 1.0
    assert {
        "TAMO-style multimodal perception",
        "mABC-style multi-agent consensus",
        "MAS-SLM telecom troubleshooting workflow",
        "Flow-of-Action SOP constraint",
    } <= set(summary["direction_summary"])
    defense = result["sota_defense_card"]
    assert "claim_scope" in defense
    assert len(defense["claims"]) >= 5
    assert all(
        {"claim", "evidence", "caveat", "reproduce"} <= set(claim)
        for claim in defense["claims"]
    )
    assert any("TAMO" in claim["claim"] for claim in defense["claims"])
    assert any("Flow-of-Action" in claim["claim"] for claim in defense["claims"])


def test_evaluate_sota_ablation_exports_proxy_rows(tmp_path, capsys):
    artifact = tmp_path / "sota-ablation.json"

    cli.main([
        "evaluate-sota-ablation",
        "--trials", "6",
        "--seed", "11",
        "--output", str(artifact),
    ])

    output = capsys.readouterr().out
    assert "SOTA-family proxy ablation" in output
    assert "no_TAMO_proxy_single_agent_rag" in output
    assert "no_FoA_proxy_relaxed_safety_gates" in output
    assert "SOTA ablation JSON written" in output

    result = json.loads(artifact.read_text())
    rows = {row["method"]: row for row in result["rows"]}
    assert "full_telco_marco" in rows
    assert "no_mABC_proxy_flat_vote" in rows
    assert "no_MAS_SLM_proxy_signature_only" in rows
    assert result["defense"]["full_method"] == "full_telco_marco"
    assert result["defense"]["deltas_vs_full"]
    assert rows["full_telco_marco"]["e2e_workflow_success"] >= 0.0


def test_export_demo_bundle_writes_manifest_and_artifacts(tmp_path, capsys):
    bundle = tmp_path / "bundle"

    cli.main([
        "export-demo-bundle",
        "--output-dir", str(bundle),
        "--scenario", "8",
        "--seed", "42",
        "--readiness-trials", "1",
        "--ablation-trials", "3",
        "--distill-trials", "2",
        "--llm-provider", "mock",
    ])

    output = capsys.readouterr().out
    assert "Demo bundle written" in output
    expected = {
        "incident_report.txt",
        "incident_report.html",
        "sota_readiness.json",
        "sota_ablation.json",
        "SOTA_CLAIMS.md",
        "METHOD_CARD.md",
        "DEFENSE_QA.md",
        "TELCO_MARCO_PAPER.tex",
        "SOTA_DEFENSE_CARD.md",
        "planner_distill.jsonl",
        "index.html",
        "manifest.json",
    }
    assert expected <= {path.name for path in bundle.iterdir()}
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["schema"] == "telco-marco-demo-bundle-v1"
    assert manifest["incident"]["scenario"] == 8
    assert manifest["summary"]["distill_records"] >= 1
    assert set(manifest["files"]) == {
        "incident_report_text",
        "incident_report_html",
        "sota_readiness_json",
        "sota_ablation_json",
        "sota_claims_markdown",
        "method_card_markdown",
        "defense_qa_markdown",
        "scientific_paper_latex",
        "sota_defense_card_markdown",
        "planner_distill_jsonl",
        "bundle_index_html",
    }
    readiness = json.loads((bundle / "sota_readiness.json").read_text())
    assert "sota_defense_card" in readiness
    claims = (bundle / "SOTA_CLAIMS.md").read_text()
    assert "TELCO-MARCO SOTA-facing claim ledger" in claims
    assert "SOTA-family proxy ablation" in claims
    method = (bundle / "METHOD_CARD.md").read_text()
    assert "TELCO-MARCO Method Card" in method
    assert "Tools observe" in method
    assert "Tiệm cận SOTA" in method
    qa = (bundle / "DEFENSE_QA.md").read_text()
    assert "TELCO-MARCO Defense Q&A" in qa
    assert "How is it aligned with TAMO" in qa
    assert "ConsensusRobustnessAudit" in qa
    paper = (bundle / "TELCO_MARCO_PAPER.tex").read_text()
    assert "\\documentclass[10pt,twocolumn]{article}" in paper
    assert "RCAEval RE1/RE2/RE3" in paper
    assert "Official RCAEval BARO" in paper
    defense_card = (bundle / "SOTA_DEFENSE_CARD.md").read_text()
    assert "SOTA defense card" in defense_card
    assert "Luận điểm 30 giây" in defense_card
    index = (bundle / "index.html").read_text()
    assert "TELCO-MARCO Demo Bundle" in index
    assert "METHOD_CARD.md" in index
    assert "DEFENSE_QA.md" in index
    assert "SOTA_CLAIMS.md" in index
    assert "TELCO_MARCO_PAPER.tex" in index
    assert "SOTA_DEFENSE_CARD.md" in index
    assert "incident_report.html" in index
    assert "SOTA ALIGNMENT CARD" in (bundle / "incident_report.txt").read_text()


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


def test_evaluate_llm_matrix_cli_writes_artifact(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "fixture.jsonl"
    artifact = tmp_path / "matrix.json"
    pricing = tmp_path / "pricing.json"
    pricing.write_text(json.dumps({
        "openai:gpt-4o-mini": {
            "input_per_1m": 0.1,
            "output_per_1m": 0.2,
        }
    }))
    monkeypatch.setattr(cli, "get_backend", lambda provider, model: MockLLM())

    cli.main([
        "benchmark-export",
        "--output", str(dataset),
        "--trials", "4",
        "--seed", "37",
        "--calibration-fraction", "0.0",
    ])
    cli.main([
        "evaluate-llm-matrix",
        "--dataset", str(dataset),
        "--providers", "openai:gpt-4o-mini",
        "--case-limit", "2",
        "--pricing-file", str(pricing),
        "--output", str(artifact),
    ])

    output = capsys.readouterr().out
    assert "LLM provider matrix" in output
    result = json.loads(artifact.read_text())
    row = result["providers"]["openai:gpt-4o-mini"]
    assert row["calls"] > 0
    assert row["estimated_cost_per_incident_usd"] > 0.0


def test_evaluate_llm_matrix_cli_rejects_incomplete_pricing(tmp_path, monkeypatch):
    dataset = tmp_path / "fixture.jsonl"
    pricing = tmp_path / "pricing.json"
    pricing.write_text(json.dumps({
        "openai:gpt-4o-mini": {
            "input_per_1m": 0.0,
            "output_per_1m": 0.2,
        }
    }))
    monkeypatch.setattr(cli, "get_backend", lambda provider, model: MockLLM())

    cli.main([
        "benchmark-export",
        "--output", str(dataset),
        "--trials", "2",
        "--seed", "37",
        "--calibration-fraction", "0.0",
    ])

    with pytest.raises(SystemExit, match="Pricing file error"):
        cli.main([
            "evaluate-llm-matrix",
            "--dataset", str(dataset),
            "--providers", "openai:gpt-4o-mini",
            "--case-limit", "1",
            "--pricing-file", str(pricing),
        ])


def test_validate_case_study_cli_writes_summary(tmp_path, capsys):
    case_path = tmp_path / "case-study.json"
    output = tmp_path / "summary.json"
    case_path.write_text(json.dumps({
        "case_study_id": "TELCO-CS-001",
        "redaction": {
            "anonymous": True,
            "raw_data_committed": False,
            "method": "stable aliases and bucketed values",
        },
        "timeline": [
            {"time": "T+00m", "event": "Alarm opened", "evidence_refs": ["EV-1"]}
        ],
        "topology": {
            "nodes": [{"id": "ANON-NODE-1", "domain": "core"}],
            "edges": [],
        },
        "telemetry": [
            {
                "id": "EV-1",
                "type": "alarm",
                "node": "ANON-NODE-1",
                "time": "T+00m",
                "value_summary": "severity bucket P1",
                "redacted": True,
            }
        ],
        "verdict": {
            "root_top1": "ANON-NODE-1",
            "root_top3": ["ANON-NODE-1"],
            "fault_class": "control_plane_degradation",
            "accepted": True,
            "evidence_refs": ["EV-1"],
        },
        "operator_outcome": {
            "resolution_confirmed": None,
            "sop_or_hitl_outcome": "pending private confirmation",
        },
    }), encoding="utf-8")

    cli.main([
        "validate-case-study",
        "--case-study", str(case_path),
        "--output", str(output),
    ])

    printed = capsys.readouterr().out
    assert "Case-study artifact: OK" in printed
    summary = json.loads(output.read_text())
    assert summary["public_redaction_passed"] is True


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
    assert result["arbiter_defense_card"]["paired_fault_deltas"]
    assert result["arbiter_defense_card"]["paired_root_and_fault_deltas"]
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
    assert result["fault_class_sensitivity_audit"][
        "uses_heldout_test_labels_for_selection"
    ] is False
    assert result["fault_class_policy_selection"][
        "uses_heldout_test_labels"
    ] is False
    assert result["fault_class_policy_selection"][
        "selection_method"
    ] == "calibration_support_ranking"
    assert result["fault_class_sensitivity_audit"]["default"][
        "min_support"
    ] == result["protocol"]["min_support"]
    assert result["fault_class_sensitivity_audit"]["grid"]
    assert "fault_class_sensitivity" in result["arbiter_defense_card"]
    assert "fault_class_policy_selection" in result["arbiter_defense_card"]
    assert set(result["policy_sensitivity_audit"]["policies"]) == {
        "source",
        "source_root",
        "source_confidence",
        "source_root_confidence",
    }
    assert "calibrated_metric_arbiter" in result["metrics"]
    assert "root_and_fault_accuracy" in result["metrics"]["calibrated_metric_arbiter"]
    comparison = next(iter(
        result["paired_comparisons_vs_calibrated_metric_arbiter"].values()
    ))
    assert "root_and_fault_accuracy" in comparison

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


def test_export_planner_distill_writes_sft_rft_records(tmp_path, capsys):
    output_path = tmp_path / "planner-distill.jsonl"

    cli.main([
        "export-planner-distill",
        "--output", str(output_path),
        "--trials", "6",
        "--seed", "31",
    ])

    output = capsys.readouterr().out
    assert "Planner SFT/RFT JSONL written" in output
    assert "blocked_hitl=1" in output
    records = [
        json.loads(line) for line in output_path.read_text().splitlines()
        if line.strip()
    ]
    assert len(records) == 7
    first = records[0]
    assert first["schema_version"] == "telco-marco-planner-distill-v1"
    assert first["task"] == "slm_solution_planner"
    assert set(first["training_modes"]) == {"sft", "rft"}
    assert "ground_truth" not in first["prompt"]
    assert first["privacy"]["contains_ground_truth_labels"] is False
    assert first["completion"]["steps"]
    assert all(step["rollback"] for step in first["completion"]["steps"])
    assert first["completion"]["execution_trace"]["status"] == "executed"
    assert first["completion"]["execution_trace"]["tools"]
    assert 0.0 <= first["reward"]["total"] <= 1.0
    assert first["source_artifacts"]["procedure_flow_id"]
    assert first["source_artifacts"]["execution_trace_id"]
    blocked = [record for record in records if "hitl_blocked" in record.get("tags", [])]
    assert len(blocked) == 1
    assert blocked[0]["reward"]["procedure_executable"] is False
    assert blocked[0]["reward"]["execution_safe"] is True
    assert blocked[0]["completion"]["hitl_required"] is True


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
