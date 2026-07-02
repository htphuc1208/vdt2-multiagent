import json
from pathlib import Path

import pytest

import telco_marco.cli as cli
from telco_marco.core.html_report import render_html
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.adapters import DictAdapter
from tests.fakes import StructuredFakeLLM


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
        cli, "get_backend", lambda provider, model: StructuredFakeLLM()
    )

    cli.main(["run", "--incident-file", str(SAMPLE_INCIDENT), "--debate"])

    output = capsys.readouterr().out
    assert "CORE-DNS1" in output
    assert "status=conclusive_triage" in output
    assert "Ground truth" not in output
    assert "Evaluation:" not in output


def test_evaluate_active_reports_recovery(capsys):
    cli.main(["evaluate-active", "--trials", "3", "--seed", "11"])

    output = capsys.readouterr().out
    assert "Active acquisition evaluation" in output
    assert "recovery      :" in output
    assert "already solved:" in output
    assert "unsafe accept : 0.0%" in output
    assert "still abstain :" in output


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
        "--noise", "hard",
        "--thresholds", "0.35,0.55",
        "--target-risk", "0.25",
    ])

    output = capsys.readouterr().out
    assert "Statistical risk-bound EWAC-U evaluation" in output
    assert "risk UB" in output
    assert "held-out" in output


def test_calibrate_and_evaluate_ewac_policy_cli(tmp_path, capsys):
    policy = tmp_path / "ewac-policy.json"
    report = tmp_path / "ewac-policy-eval.json"

    cli.main([
        "calibrate-ewac",
        "--cal-trials", "4",
        "--test-trials", "4",
        "--seed", "11",
        "--thresholds", "0.35,0.55",
        "--target-risk", "1.0",
        "--output", str(policy),
    ])

    output = capsys.readouterr().out
    assert "EWAC-U policy calibration" in output
    assert policy.exists()
    artifact = json.loads(policy.read_text())
    assert artifact["schema"] == "telco-marco-ewac-policy-v1"
    assert artifact["gates"]["require_verification"] is True
    assert "posthoc_calibration" in artifact["evaluation"]["heldout"]

    cli.main([
        "evaluate-ewac-policy",
        "--policy", str(policy),
        "--test-trials", "4",
        "--seed", "21",
        "--output", str(report),
    ])

    output = capsys.readouterr().out
    assert "EWAC-U saved policy evaluation" in output
    result = json.loads(report.read_text())
    assert result["policy_id"] == artifact["policy_id"]
    assert "posthoc_calibration" in result["evaluation"]


def test_evaluate_accepts_ewac_policy(tmp_path, capsys):
    policy = tmp_path / "ewac-policy.json"
    cli.main([
        "calibrate-ewac",
        "--cal-trials", "4",
        "--test-trials", "4",
        "--seed", "13",
        "--thresholds", "0.35,0.55",
        "--target-risk", "1.0",
        "--output", str(policy),
    ])
    capsys.readouterr()

    cli.main([
        "evaluate",
        "--trials", "2",
        "--seed", "17",
        "--ewac-policy", str(policy),
    ])

    output = capsys.readouterr().out
    assert "TELCO-MARCO evaluation" in output
    assert "telco_marco" in output


def test_calibrate_diagnostic_triage_cli(tmp_path, capsys):
    def prediction(confidence, correct):
        return {
            "root": "CORE-A",
            "roots": ["CORE-A"],
            "confidence": confidence,
            "root_correct": correct,
            "ranking": [{"verified": True, "uncertainty": 0.1}],
        }

    results = tmp_path / "results.json"
    policy = tmp_path / "triage-policy.json"
    results.write_text(json.dumps({
        "dataset": {"sha256": "fixture"},
        "cases": [
            {
                "case_id": f"cal-{index}",
                "split": "calibration",
                "predictions": {"telco_marco": prediction(score, correct)},
            }
            for index, (score, correct) in enumerate(
                [(0.9, True), (0.8, True), (0.7, False)]
            )
        ],
    }), encoding="utf-8")

    cli.main([
        "calibrate-diagnostic-triage",
        "--results", str(results),
        "--output", str(policy),
        "--target-risk", "0.8",
    ])

    output = capsys.readouterr().out
    assert "Diagnostic triage policy selected" in output
    assert json.loads(policy.read_text())["policy_type"] == "diagnostic_triage_v1"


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
        "--llm-provider", "openai",
    ])

    output = capsys.readouterr().out
    assert "SOTA readiness evaluation" in output
    assert "TAMO-style multimodal perception" in output
    assert "SOP-grounded human recommendation" in output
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
        "Telecom diagnostic copilot workflow",
        "SOP-grounded human recommendation",
    } <= set(summary["direction_summary"])
    defense = result["sota_defense_card"]
    assert "claim_scope" in defense
    assert len(defense["claims"]) >= 5
    assert all(
        {"claim", "evidence", "caveat", "reproduce"} <= set(claim)
        for claim in defense["claims"]
    )
    assert any("TAMO" in claim["claim"] for claim in defense["claims"])
    assert any("SOP" in claim["claim"] for claim in defense["claims"])


def test_evaluate_sota_ablation_exports_internal_rows(tmp_path, capsys):
    artifact = tmp_path / "sota-ablation.json"

    cli.main([
        "evaluate-sota-ablation",
        "--trials", "6",
        "--seed", "11",
        "--output", str(artifact),
    ])

    output = capsys.readouterr().out
    assert "SOTA-family proxy ablation" in output
    assert "no_FoA_proxy_relaxed_safety_gates" in output
    assert "SOTA ablation JSON written" in output

    result = json.loads(artifact.read_text())
    rows = {row["method"]: row for row in result["rows"]}
    assert "full_telco_marco" in rows
    assert "no_FoA_proxy_relaxed_safety_gates" in rows
    assert result["defense"]["full_method"] == "full_telco_marco"
    assert result["defense"]["deltas_vs_full"]
    assert rows["full_telco_marco"]["handoff_ready_rate"] >= 0.0


def test_export_demo_bundle_writes_manifest_and_artifacts(tmp_path, capsys):
    bundle = tmp_path / "bundle"

    cli.main([
        "export-demo-bundle",
        "--output-dir", str(bundle),
        "--scenario", "8",
        "--seed", "42",
        "--readiness-trials", "1",
        "--ablation-trials", "3",
        "--ablation-noise", "hard",
        "--llm-provider", "openai",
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
        "index.html",
        "manifest.json",
    }
    assert expected <= {path.name for path in bundle.iterdir()}
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["schema"] == "telco-marco-demo-bundle-v1"
    assert manifest["incident"]["scenario"] == 8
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
        "bundle_index_html",
    }
    readiness = json.loads((bundle / "sota_readiness.json").read_text())
    assert "sota_defense_card" in readiness
    claims = (bundle / "SOTA_CLAIMS.md").read_text()
    assert "TELCO-MARCO SOTA-facing claim ledger" in claims
    assert "Proxy ablations are mechanism checks" in claims
    method = (bundle / "METHOD_CARD.md").read_text()
    assert "TELCO-MARCO Method Card" in method
    assert "Evidence -> Diagnosis -> Grounded Arbitration" in method
    assert "Runtime không có giao diện thay đổi trạng thái mạng" in method
    qa = (bundle / "DEFENSE_QA.md").read_text()
    assert "TELCO-MARCO Defense Q&A" in qa
    assert "What is the safety boundary?" in qa
    assert "ConsensusRobustnessAudit" in qa
    paper = (bundle / "TELCO_MARCO_PAPER.tex").read_text()
    assert "\\documentclass[conference]{IEEEtran}" in paper
    assert "Rogers 2022 outage" in paper
    assert "Clopper--Pearson" in paper
    defense_card = (bundle / "SOTA_DEFENSE_CARD.md").read_text()
    assert "TELCO-MARCO Defense Card" in defense_card
    assert "Safety Boundary" in defense_card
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
        "--llm-provider", "openai",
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
    monkeypatch.setattr(
        cli, "get_backend", lambda provider, model: StructuredFakeLLM()
    )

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
    monkeypatch.setattr(
        cli, "get_backend", lambda provider, model: StructuredFakeLLM()
    )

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
    assert "case_kind=example" in printed
    assert "source_count=0" in printed
    summary = json.loads(output.read_text())
    assert summary["public_redaction_passed"] is True


def test_cli_help_has_no_legacy_network_action_surface(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    output = capsys.readouterr().out
    assert ("export-planner" + "-distill") not in output
    assert "require-approval" not in output


def test_external_incident_html_omits_ground_truth():
    payload = json.loads(SAMPLE_INCIDENT.read_text())
    inc = DictAdapter(payload).build_incident()
    result = EDGAROrchestrator(llm_backend=StructuredFakeLLM()).run(inc)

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
