"""TELCO-MARCO command-line interface.

  python3 -m telco_marco.cli run        [--scenario N] [--seed S]
  python3 -m telco_marco.cli list
  python3 -m telco_marco.cli evaluate   [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-active [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-risk [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-risk-control [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli evaluate-risk-bound [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli evaluate-concurrent [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-sota-readiness [--trials T] [--output FILE]
  python3 -m telco_marco.cli evaluate-sota-ablation [--trials T] [--output FILE]
  python3 -m telco_marco.cli export-demo-bundle --output-dir DIR
  python3 -m telco_marco.cli benchmark-export --output FILE
  python3 -m telco_marco.cli evaluate-dataset --dataset FILE [--output FILE]
  python3 -m telco_marco.cli evaluate-llm-matrix --dataset FILE --providers LIST
  python3 -m telco_marco.cli evaluate-calibrated-arbiter --dataset FILE --predictions FILE
  python3 -m telco_marco.cli import-rcaeval --source DIR --output FILE
  python3 -m telco_marco.cli validate-case-study --case-study FILE
  python3 -m telco_marco.cli export-planner-distill --output FILE
"""
from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path

from telco_marco.benchmark import (BenchmarkCase, BenchmarkDataError,
                                   build_synthetic_benchmark_cases,
                                   run_calibrated_metric_arbiter,
                                   run_dataset_benchmark, run_llm_matrix,
                                   write_benchmark_jsonl)
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.core.report import render_report
from telco_marco.data.adapters import DictAdapter, IncidentPayloadError
from telco_marco.data.case_study import (CaseStudyValidationError,
                                         load_public_case_study,
                                         validate_public_case_study)
from telco_marco.data.generator import SCENARIO_LIBRARY, build_scenario
from telco_marco.data.rcaeval import (baro_prediction_records,
                                      load_rcaeval_dataset)
from telco_marco.evaluation import (run_active_acquisition_evaluation,
                                    run_concurrent_fault_evaluation,
                                    run_direct_llm_evaluation, run_evaluation,
                                    run_sota_family_ablation,
                                    run_risk_controlled_evaluation,
                                    run_selective_risk_evaluation,
                                    run_sota_readiness_evaluation,
                                    run_statistical_risk_bound_evaluation)
from telco_marco.llm.backend import (LLMConfigurationError, MockLLM,
                                     LLMRequestError, get_backend)
from telco_marco.slm_distill import (build_planner_distillation_records,
                                     write_planner_distillation_jsonl)


def cmd_list(_args):
    print("Available scenarios:")
    for i, (root, fc, title) in enumerate(SCENARIO_LIBRARY):
        print(f"  [{i}] {title}")
        print(f"      root={root}  fault_class={fc}")


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "<redacted>")
    return f"{type(exc).__name__}: {message}"


def _build_backend(args):
    try:
        return get_backend(args.llm_provider, args.llm_model)
    except LLMConfigurationError as exc:
        raise SystemExit(f"LLM configuration error: {exc}") from exc


def _load_incident_file(path_value: str):
    path = Path(path_value)
    try:
        with path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    except FileNotFoundError as exc:
        raise SystemExit(f"Incident file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Invalid incident JSON in {path}: line {exc.lineno}, column {exc.colno}"
        ) from exc
    except OSError as exc:
        raise SystemExit(f"Cannot read incident file {path}: {exc}") from exc

    try:
        return DictAdapter(payload).build_incident()
    except (IncidentPayloadError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid incident payload in {path}: {exc}") from exc


def cmd_run(args):
    inc = (_load_incident_file(args.incident_file) if args.incident_file
           else build_scenario(args.scenario or 0, seed=args.seed))
    backend = _build_backend(args)
    strict_llm = not isinstance(backend, MockLLM)
    try:
        res = EDGAROrchestrator(
            max_iterations=args.max_iter,
            auto_approve=not args.require_approval,
            llm_backend=backend,
            strict_llm=strict_llm,
            llm_samples=args.llm_samples,
        ).run(inc)
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc
    print(render_report(res.blackboard, inc))
    if args.html:
        from telco_marco.core.html_report import write_html
        write_html(res.blackboard, args.html, inc)
        print(f"\n[html] report written to {args.html}")
    if args.viz:
        from telco_marco.core.visualize import render_tacg
        out = render_tacg(res.blackboard, args.viz)
        print(f"[viz] TACG written to {out}")
    if inc.ground_truth_root or inc.ground_truth_fault_class:
        print(f"\nEvaluation: correct_root={res.correct_root} "
              f"correct_fault_class={res.correct_fault_class}")
    if res.blackboard.debate_transcript and args.debate:
        print("\n--- LLM DEBATE TRANSCRIPT (grounded) ---")
        print(res.blackboard.debate_transcript)


def cmd_llm_check(args):
    backend = _build_backend(args)
    started = time.perf_counter()
    try:
        response = backend.complete(
            "You are a connectivity check. Reply with exactly: OK",
            "Return OK.",
            temperature=0.0,
        )
    except Exception as exc:
        raise SystemExit(f"LLM check failed: {_safe_error(exc)}") from exc
    latency_ms = (time.perf_counter() - started) * 1000
    if not response.strip():
        raise SystemExit("LLM check failed: provider returned an empty response")
    print(f"LLM check: OK")
    print(f"provider={backend.name}")
    print(f"model={getattr(backend, 'model', 'deterministic')}")
    print(f"latency_ms={latency_ms:.1f}")


def cmd_evaluate(args):
    run_evaluation(trials=args.trials, seed=args.seed, noise=args.noise)


def cmd_evaluate_llm(args):
    backend = _build_backend(args)
    if isinstance(backend, MockLLM):
        raise SystemExit(
            "evaluate-llm requires a real provider: openai or deepseek"
        )
    run_direct_llm_evaluation(
        backend, trials=args.trials, seed=args.seed, noise=args.noise
    )


def cmd_evaluate_active(args):
    run_active_acquisition_evaluation(
        trials=args.trials,
        seed=args.seed,
        max_iterations=args.max_iter,
    )


def cmd_evaluate_risk(args):
    thresholds = None
    if args.thresholds:
        thresholds = tuple(float(value) for value in args.thresholds.split(","))
    run_selective_risk_evaluation(
        trials=args.trials,
        seed=args.seed,
        noise=args.noise,
        thresholds=thresholds,
        max_uncertainty=args.max_uncertainty,
        min_margin=args.min_margin,
        target_risk=args.target_risk,
    )


def cmd_evaluate_risk_control(args):
    thresholds = None
    if args.thresholds:
        thresholds = tuple(float(value) for value in args.thresholds.split(","))
    run_risk_controlled_evaluation(
        calibration_trials=args.cal_trials,
        test_trials=args.test_trials,
        seed=args.seed,
        noise=args.noise,
        thresholds=thresholds,
        target_risk=args.target_risk,
        max_uncertainty=args.max_uncertainty,
        min_margin=args.min_margin,
    )


def cmd_evaluate_risk_bound(args):
    thresholds = None
    if args.thresholds:
        thresholds = tuple(float(value) for value in args.thresholds.split(","))
    run_statistical_risk_bound_evaluation(
        calibration_trials=args.cal_trials,
        test_trials=args.test_trials,
        seed=args.seed,
        noise=args.noise,
        thresholds=thresholds,
        target_risk=args.target_risk,
        alpha=args.alpha,
        max_uncertainty=args.max_uncertainty,
        min_margin=args.min_margin,
    )


def cmd_evaluate_concurrent(args):
    run_concurrent_fault_evaluation(trials=args.trials, seed=args.seed)


def cmd_evaluate_sota_readiness(args):
    backend = _build_backend(args)
    strict_llm = not isinstance(backend, MockLLM)
    try:
        artifact = run_sota_readiness_evaluation(
            trials=args.trials,
            seed=args.seed,
            noise=args.noise,
            backend=backend,
            strict_llm=strict_llm,
            llm_samples=args.llm_samples,
        )
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"SOTA readiness JSON written to {path.resolve()}")


def cmd_evaluate_sota_ablation(args):
    artifact = run_sota_family_ablation(
        trials=args.trials,
        seed=args.seed,
        noise=args.noise,
    )
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"SOTA ablation JSON written to {path.resolve()}")


def _pct(value) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _render_sota_claims_markdown(readiness: dict, ablation: dict) -> str:
    """Render a human-copyable SOTA claim ledger for reports/slides."""
    summary = readiness.get("summary", {})
    lines = [
        "# TELCO-MARCO SOTA-facing claim ledger",
        "",
        "This file is generated from runtime artifacts, not hand-written claims.",
        "",
        "## Aggregate readiness",
        "",
        f"- Mean readiness: `{summary.get('mean_readiness_score', 0.0):.3f}`",
        f"- Root accuracy: `{_pct(summary.get('root_accuracy', 0.0))}`",
        f"- Fault-class accuracy: `{_pct(summary.get('fault_class_accuracy', 0.0))}`",
        f"- Unsafe acceptance: `{_pct(summary.get('unsafe_acceptance_rate', 0.0))}`",
        f"- LLM active/fallback avg: `{summary.get('avg_llm_active_count', 0.0):.1f}` / `{summary.get('avg_llm_fallback_count', 0.0):.1f}`",
        "",
        "## Claims, evidence, caveats",
        "",
        "| # | Claim | Evidence | Caveat | Reproduce |",
        "|---:|---|---|---|---|",
    ]
    for idx, claim in enumerate(
        readiness.get("sota_defense_card", {}).get("claims", []),
        1,
    ):
        evidence = "<br>".join(str(item) for item in claim.get("evidence", []))
        lines.append(
            "| {idx} | {claim} | {evidence} | {caveat} | `{reproduce}` |".format(
                idx=idx,
                claim=str(claim.get("claim", "")).replace("|", "\\|"),
                evidence=evidence.replace("|", "\\|"),
                caveat=str(claim.get("caveat", "")).replace("|", "\\|"),
                reproduce=str(claim.get("reproduce", "")).replace("|", "\\|"),
            )
        )

    lines.extend([
        "",
        "## SOTA-family proxy ablation",
        "",
        "| Method | Family gap | Root | Fault | Accept | Unsafe | E2E workflow |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in ablation.get("rows", []):
        lines.append(
            "| {method} | {gap} | {root} | {fault} | {accept} | {unsafe} | {e2e} |".format(
                method=str(row.get("method", "")).replace("|", "\\|"),
                gap=str(row.get("family_gap", "")).replace("|", "\\|"),
                root=_pct(row.get("root_accuracy", 0.0)),
                fault=_pct(row.get("fault_class_accuracy", 0.0)),
                accept=_pct(row.get("accepted_rate", 0.0)),
                unsafe=_pct(row.get("unsafe_acceptance_rate", 0.0)),
                e2e=_pct(row.get("e2e_workflow_success", 0.0)),
            )
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        ablation.get("defense", {}).get(
            "interpretation",
            "Proxy ablations are mechanism-family checks, not official reproductions.",
        ),
        "",
    ])
    return "\n".join(lines)


def _render_defense_qa_markdown(
    manifest: dict,
    readiness: dict,
    ablation: dict,
) -> str:
    """Render a concise viva/defense cheat sheet from generated artifacts."""
    summary = readiness.get("summary", {})
    coverage = summary.get("artifact_coverage", {})
    directions = summary.get("direction_summary", {})
    files = manifest.get("files", {})
    incident = manifest.get("incident", {})
    llm = manifest.get("llm", {})
    reproduce = manifest.get("reproduce", {})

    def cov(name: str) -> str:
        return _pct(coverage.get(name, 0.0))

    def present(direction: str) -> str:
        return _pct(directions.get(direction, {}).get("present_rate", 0.0))

    ablation_rows = {
        str(row.get("method", "")): row
        for row in ablation.get("rows", [])
    }
    full = ablation_rows.get("full_telco_marco", {})

    lines = [
        "# TELCO-MARCO Defense Q&A",
        "",
        "Generated from the demo bundle artifacts. Keep answers short; point to "
        "the artifact if the committee asks for proof.",
        "",
        "## 20-second pitch",
        "",
        (
            "TELCO-MARCO is a multi-agent AI copilot for telecom incident "
            "handling. It does four simple things: collect typed evidence, "
            "diagnose with LLM/tool assistance, arbitrate with grounded "
            "multi-agent checks, then execute only SOP-constrained remediation "
            "with rollback, HITL and validation."
        ),
        "",
        "## One-line method",
        "",
        "`Evidence → Diagnosis → Grounded Arbitration → Remediation`, all through "
        "a blackboard so every claim has an evidence ID.",
        "",
        "## If asked: is this too complex?",
        "",
        (
            "No. The implementation has many guardrails, but the defense story "
            "has only four layers: **tools observe**, **agents debate**, "
            "**SOP gates action**, **audits prove what happened**."
        ),
        "",
        "## Q1. What is new compared with a normal RCA classifier?",
        "",
        (
            "A classifier stops at root prediction. TELCO-MARCO produces an "
            "operator workflow: root/fault hypothesis, uncertainty, missing "
            "telemetry requests, SOP plan, rollback, HITL state, sandbox "
            "execution trace and validation result."
        ),
        "",
        "Evidence to cite:",
        "",
        f"- Report: `{files.get('incident_report_html', 'incident_report.html')}`",
        f"- SOTA claims: `{files.get('sota_claims_markdown', 'SOTA_CLAIMS.md')}`",
        f"- Reproduce: `{reproduce.get('single_incident', '')}`",
        "",
        "## Q2. How is it aligned with TAMO?",
        "",
        (
            "TAMO-style strength is tool-assisted multimodal RCA. This project "
            "keeps that idea simple: `TimeAlignedObservationProfile` fuses "
            "alarm/KPI/log timing, and `DiagnosticToolAudit` exposes "
            "root-localization, fault-class, SOP-match and propagation tool "
            "signals to the LLM."
        ),
        "",
        f"- TAMO present rate: `{present('TAMO-style multimodal perception')}`",
        f"- Observation profile coverage: `{cov('observation_profile')}`",
        f"- Diagnostic tool audit coverage: `{cov('diagnostic_tool_audit')}`",
        "",
        "## Q3. How is it aligned with mABC?",
        "",
        (
            "mABC-style strength is multi-agent weighted consensus. "
            "TELCO-MARCO has `AgentChainAudit` specialist votes and a "
            "`ConsensusRobustnessAudit`: drop/flip one specialist vote and "
            "check whether support still clears the threshold."
        ),
        "",
        f"- mABC present rate: `{present('mABC-style multi-agent consensus')}`",
        f"- Agent-chain audit coverage: `{cov('agent_chain_audit')}`",
        f"- Consensus robustness audit coverage: `{cov('consensus_robustness_audit')}`",
        "",
        "## Q4. How is it aligned with MAS-SLM?",
        "",
        (
            "MAS-SLM-style strength is a telecom troubleshooting workflow, not "
            "just RCA. TELCO-MARCO has LLM/SOP planning, risk/HITL review, "
            "sandbox execution, validation and `planner_distill.jsonl` for "
            "future SFT/RFT of a private solution planner."
        ),
        "",
        f"- MAS-SLM present rate: `{present('MAS-SLM telecom troubleshooting workflow')}`",
        f"- Procedure flow coverage: `{cov('procedure_flow')}`",
        f"- Execution trace coverage: `{cov('execution_trace')}`",
        f"- Distill file: `{files.get('planner_distill_jsonl', 'planner_distill.jsonl')}`",
        "",
        "## Q5. How is it aligned with Flow-of-Action?",
        "",
        (
            "Flow-of-Action-style strength is SOP-constrained reasoning/action. "
            "TELCO-MARCO requires a `ProcedureFlow` with grounded "
            "preconditions, rollback, HITL approval state and validation before "
            "claiming recovery."
        ),
        "",
        f"- Flow-of-Action present rate: `{present('Flow-of-Action SOP constraint')}`",
        f"- Unsafe acceptance rate: `{_pct(summary.get('unsafe_acceptance_rate', 0.0))}`",
        "",
        "## Q6. How do you prevent LLM hallucination?",
        "",
        (
            "LLM output is useful but never authoritative. Hypotheses must cite "
            "real evidence IDs; invalid nodes/SOPs/tools are rejected; EWAC/GVL "
            "and uncertainty gates decide; high-risk actions need HITL; "
            "validation is based on observable recovery, not ground truth."
        ),
        "",
        f"- LLM active/fallback avg: `{summary.get('avg_llm_active_count', 0.0):.1f}` / `{summary.get('avg_llm_fallback_count', 0.0):.1f}`",
        f"- LLM usage audit coverage: `{cov('llm_usage_audit')}`",
        "",
        "## Q7. What is the strongest result to mention?",
        "",
        f"- Mean SOTA-readiness score: `{summary.get('mean_readiness_score', 0.0):.3f}`",
        f"- Root accuracy in this readiness run: `{_pct(summary.get('root_accuracy', 0.0))}`",
        f"- Fault-class accuracy in this readiness run: `{_pct(summary.get('fault_class_accuracy', 0.0))}`",
        f"- Full-method proxy E2E workflow success: `{_pct(full.get('e2e_workflow_success', 0.0))}`",
        "",
        "## Q8. What should you admit as limitation?",
        "",
        (
            "Do not claim universal SOTA. The honest claim is: SOTA-aligned "
            "architecture plus reproducible synthetic/public-adapter evidence. "
            "Real operator replay, larger public suites and live OSS/NMS "
            "integration are future validation steps."
        ),
        "",
        "## Q9. What command should reproduce the defense bundle?",
        "",
        "```bash",
        (
            "python3 -m telco_marco.cli export-demo-bundle "
            f"--output-dir /tmp/telco-marco-bundle "
            f"--scenario {incident.get('scenario', 8)} "
            f"--seed {incident.get('seed', 42)} "
            f"--llm-provider {llm.get('provider', 'mock')}"
        ),
        "```",
        "",
        "## Q10. Which files should the committee open?",
        "",
        f"1. `{files.get('bundle_index_html', 'index.html')}` — landing page.",
        f"2. `{files.get('incident_report_html', 'incident_report.html')}` — one incident trace.",
        f"3. `{files.get('sota_claims_markdown', 'SOTA_CLAIMS.md')}` — claim/evidence/caveat ledger.",
        f"4. `{files.get('sota_readiness_json', 'sota_readiness.json')}` — machine-readable readiness.",
        f"5. `{files.get('sota_ablation_json', 'sota_ablation.json')}` — proxy ablation.",
        "",
    ]
    return "\n".join(lines)


def _render_method_card_markdown(manifest: dict, readiness: dict) -> str:
    """Render a one-page Vietnamese method card for easy explanation."""
    summary = readiness.get("summary", {})
    coverage = summary.get("artifact_coverage", {})
    directions = summary.get("direction_summary", {})
    files = manifest.get("files", {})
    incident = manifest.get("incident", {})

    def cov(name: str) -> str:
        return _pct(coverage.get(name, 0.0))

    def present(direction: str) -> str:
        return _pct(directions.get(direction, {}).get("present_rate", 0.0))

    lines = [
        "# TELCO-MARCO Method Card",
        "",
        "Một trang để giải thích đề tài trước khi đi vào chi tiết.",
        "",
        "## Mục tiêu",
        "",
        (
            "Xây dựng một hệ thống multi-agent AI hỗ trợ xử lý sự cố mạng viễn "
            "thông: không chỉ đoán root cause, mà còn biết thiếu dữ liệu gì, "
            "có nên hành động không, hành động theo SOP nào, rollback ra sao "
            "và kiểm chứng phục hồi thế nào."
        ),
        "",
        "## Phương pháp trong 1 câu",
        "",
        (
            "**Tools observe → Agents debate → SOP gates action → Audits prove.** "
            "Tất cả đi qua Blackboard nên mọi kết luận đều truy vết được bằng "
            "evidence ID."
        ),
        "",
        "## 4 lớp dễ nhớ",
        "",
        "| Lớp | Làm gì? | Artifact nên mở |",
        "|---|---|---|",
        (
            "| 1. Tools observe | Gom alarm/KPI/log/topology, tạo tool signal cho root/fault/SOP | "
            "`TimeAlignedObservationProfile`, `DiagnosticToolAudit` |"
        ),
        (
            "| 2. Agents debate | LLM/tool đề xuất, critic phản biện, verifier kiểm chứng, EWAC chấm điểm | "
            "`Hypothesis`, `Argument`, `Verdict` |"
        ),
        (
            "| 3. SOP gates action | Chỉ hành động khi có SOP flow, rollback, HITL và sandbox trace | "
            "`ProcedureFlow`, `ExecutionTrace` |"
        ),
        (
            "| 4. Audits prove | Ghi lại LLM usage, SOTA alignment, consensus robustness và claim ledger | "
            "`LLMUsageAudit`, `SOTAAlignmentCard`, `ConsensusRobustnessAudit` |"
        ),
        "",
        "## Tiệm cận SOTA theo cách đơn giản",
        "",
        "| Hướng SOTA | TELCO-MARCO dùng gì? | Coverage trong bundle |",
        "|---|---|---:|",
        (
            "| TAMO | multimodal profile + diagnostic tools + TACG | "
            f"{present('TAMO-style multimodal perception')} |"
        ),
        (
            "| mABC | weighted specialist votes + drop/flip one-vote stress test | "
            f"{present('mABC-style multi-agent consensus')} |"
        ),
        (
            "| MAS-SLM | telecom workflow + planner/executor/HITL + distill JSONL | "
            f"{present('MAS-SLM telecom troubleshooting workflow')} |"
        ),
        (
            "| Flow-of-Action | SOP-constrained action flow + rollback/validation gate | "
            f"{present('Flow-of-Action SOP constraint')} |"
        ),
        "",
        "## Bằng chứng nhanh",
        "",
        f"- Scenario demo: `{incident.get('scenario', 'n/a')}` · seed `{incident.get('seed', 'n/a')}`.",
        f"- Readiness score: `{summary.get('mean_readiness_score', 0.0):.3f}`.",
        f"- Unsafe acceptance: `{_pct(summary.get('unsafe_acceptance_rate', 0.0))}`.",
        f"- Observation profile coverage: `{cov('observation_profile')}`.",
        f"- Diagnostic tool audit coverage: `{cov('diagnostic_tool_audit')}`.",
        f"- Consensus robustness coverage: `{cov('consensus_robustness_audit')}`.",
        f"- Procedure flow coverage: `{cov('procedure_flow')}`.",
        f"- Execution trace coverage: `{cov('execution_trace')}`.",
        "",
        "## Cách nói khi bị hỏi 'có quá phức tạp không?'",
        "",
        (
            "Không. Phức tạp nằm trong guardrail; câu chuyện vận hành chỉ có "
            "4 bước: **quan sát bằng tool, tranh luận bằng agent, khóa hành "
            "động bằng SOP, chứng minh bằng audit**."
        ),
        "",
        "## File nên mở tiếp",
        "",
        f"1. `{files.get('incident_report_html', 'incident_report.html')}` — trace một incident.",
        f"2. `{files.get('defense_qa_markdown', 'DEFENSE_QA.md')}` — câu trả lời phản biện.",
        f"3. `{files.get('sota_claims_markdown', 'SOTA_CLAIMS.md')}` — claim/evidence/caveat.",
        f"4. `{files.get('scientific_paper_latex', 'TELCO_MARCO_PAPER.tex')}` — bản paper LaTeX 2 cột.",
        f"5. `{files.get('sota_defense_card_markdown', 'SOTA_DEFENSE_CARD.md')}` — cheat sheet SOTA/phản biện.",
        "",
    ]
    return "\n".join(lines)


def _escape_html(value) -> str:
    return html.escape(str(value), quote=True)


def _render_demo_bundle_index(manifest: dict, readiness: dict, ablation: dict) -> str:
    """Render a self-contained landing page for the exported demo bundle."""
    files = manifest.get("files", {})
    incident = manifest.get("incident", {})
    llm = manifest.get("llm", {})
    run_summary = manifest.get("summary", {})
    readiness_summary = readiness.get("summary", {})
    defense_card = readiness.get("sota_defense_card", {})
    ablation_rows = ablation.get("rows", [])

    def link(key: str, label: str) -> str:
        filename = files.get(key)
        if not filename:
            return '<span class="muted">not generated</span>'
        safe_file = _escape_html(filename)
        return f'<a href="{safe_file}">{_escape_html(label)}</a>'

    def tag(label: str, ok: bool) -> str:
        cls = "ok" if ok else "warn"
        return f'<span class="tag {cls}">{_escape_html(label)}</span>'

    ablation_table_rows = []
    for row in ablation_rows:
        ablation_table_rows.append(
            "<tr>"
            f"<td>{_escape_html(row.get('method', ''))}</td>"
            f"<td>{_escape_html(row.get('family_gap', ''))}</td>"
            f"<td>{_escape_html(_pct(row.get('root_accuracy', 0.0)))}</td>"
            f"<td>{_escape_html(_pct(row.get('fault_class_accuracy', 0.0)))}</td>"
            f"<td>{_escape_html(_pct(row.get('accepted_rate', 0.0)))}</td>"
            f"<td>{_escape_html(_pct(row.get('unsafe_acceptance_rate', 0.0)))}</td>"
            f"<td>{_escape_html(_pct(row.get('e2e_workflow_success', 0.0)))}</td>"
            "</tr>"
        )
    if not ablation_table_rows:
        ablation_table_rows.append(
            '<tr><td colspan="7" class="muted">No ablation rows generated.</td></tr>'
        )

    accepted = bool(incident.get("accepted"))
    correct_root = bool(incident.get("correct_root"))
    correct_fault = bool(incident.get("correct_fault_class"))
    claim_count = len(defense_card.get("claims", []))
    readiness_score = readiness_summary.get(
        "mean_readiness_score",
        run_summary.get("readiness_score", 0.0),
    )

    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TELCO-MARCO Demo Bundle</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f8fb;
      --card: #ffffff;
      --ink: #172033;
      --muted: #667085;
      --line: #d9e1ec;
      --accent: #3451ff;
      --ok: #067647;
      --warn: #b54708;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
        "Segoe UI", sans-serif;
      color: var(--ink);
      background: radial-gradient(circle at top left, #eef2ff, transparent 32rem),
        var(--bg);
      line-height: 1.55;
    }}
    main {{
      width: min(1120px, calc(100% - 32px));
      margin: 32px auto 48px;
    }}
    h1, h2 {{ line-height: 1.15; margin: 0 0 12px; }}
    h1 {{ font-size: clamp(2rem, 4vw, 3.4rem); letter-spacing: -0.04em; }}
    h2 {{ font-size: 1.1rem; }}
    p {{ margin: 0; }}
    a {{ color: var(--accent); font-weight: 650; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .hero, .card {{
      background: color-mix(in srgb, var(--card) 92%, transparent);
      border: 1px solid var(--line);
      border-radius: 24px;
      box-shadow: 0 18px 48px rgba(23, 32, 51, 0.08);
    }}
    .hero {{ padding: 28px; margin-bottom: 18px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 16px;
    }}
    .card {{ padding: 20px; }}
    .muted {{ color: var(--muted); }}
    .metric {{ font-size: 2rem; font-weight: 800; letter-spacing: -0.03em; }}
    .tag {{
      display: inline-block;
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 750;
      margin: 6px 6px 0 0;
      background: #eef4ff;
    }}
    .tag.ok {{ color: var(--ok); background: #dcfae6; }}
    .tag.warn {{ color: var(--warn); background: #fef0c7; }}
    ul {{ margin: 10px 0 0; padding-left: 20px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      overflow: hidden;
      border-radius: 14px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
      font-size: 0.92rem;
    }}
    th {{ color: var(--muted); background: #f2f4f7; }}
    code {{
      background: #eef2ff;
      border-radius: 8px;
      padding: 2px 6px;
    }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <p class="muted">Generated demo/defense artifact</p>
      <h1>TELCO-MARCO Demo Bundle</h1>
      <p>
        Landing page cho một run tái lập của hệ thống multi-agent AI xử lý sự
        cố mạng viễn thông: incident report, claim ledger, SOTA-readiness,
        proxy ablation và dữ liệu distill planner.
      </p>
      <p style="margin-top:14px">
        {tag("accepted" if accepted else "not accepted", accepted)}
        {tag("root correct" if correct_root else "root uncertain", correct_root)}
        {tag("fault correct" if correct_fault else "fault uncertain", correct_fault)}
      </p>
    </section>

    <section class="grid">
      <article class="card">
        <h2>Incident</h2>
        <p><strong>{_escape_html(incident.get("title", ""))}</strong></p>
        <p class="muted">
          scenario={_escape_html(incident.get("scenario", ""))},
          seed={_escape_html(incident.get("seed", ""))},
          id={_escape_html(incident.get("incident_id", ""))}
        </p>
      </article>
      <article class="card">
        <h2>LLM profile</h2>
        <p><strong>{_escape_html(llm.get("provider", ""))}</strong> /
          <code>{_escape_html(llm.get("model", ""))}</code></p>
        <p class="muted">self-consistency samples={_escape_html(llm.get("samples", ""))}</p>
      </article>
      <article class="card">
        <h2>SOTA readiness</h2>
        <p class="metric">{_escape_html(f"{float(readiness_score):.3f}")}</p>
        <p class="muted">
          root={_escape_html(_pct(readiness_summary.get("root_accuracy", 0.0)))},
          fault={_escape_html(_pct(readiness_summary.get("fault_class_accuracy", 0.0)))},
          unsafe={_escape_html(_pct(readiness_summary.get("unsafe_acceptance_rate", 0.0)))}
        </p>
      </article>
      <article class="card">
        <h2>Audit footprint</h2>
        <p class="metric">{_escape_html(claim_count)}</p>
        <p class="muted">
          defense claims; LLM active={_escape_html(run_summary.get("llm_active_count", 0))},
          fallback={_escape_html(run_summary.get("llm_fallback_count", 0))}
        </p>
      </article>
    </section>

    <section class="grid" style="margin-top:16px">
      <article class="card">
        <h2>Mở nhanh</h2>
        <ul>
          <li>{link("incident_report_html", "Incident report HTML")}</li>
          <li>{link("method_card_markdown", "METHOD_CARD.md")}</li>
          <li>{link("defense_qa_markdown", "DEFENSE_QA.md")}</li>
          <li>{link("sota_claims_markdown", "SOTA_CLAIMS.md")}</li>
          <li>{link("scientific_paper_latex", "TELCO_MARCO_PAPER.tex")}</li>
          <li>{link("sota_defense_card_markdown", "SOTA_DEFENSE_CARD.md")}</li>
          <li>{link("sota_readiness_json", "sota_readiness.json")}</li>
          <li>{link("sota_ablation_json", "sota_ablation.json")}</li>
          <li>{link("planner_distill_jsonl", "planner_distill.jsonl")}</li>
          <li><a href="manifest.json">manifest.json</a></li>
          <li>{link("incident_report_text", "incident_report.txt")}</li>
        </ul>
      </article>
      <article class="card">
        <h2>Luận điểm bảo vệ</h2>
        <p>
          TELCO-MARCO không chỉ là RCA metric-only. Bundle này chứng minh một
          pipeline vận hành: LLM perception/fusion → hypothesis → grounded
          debate/verification → EWAC arbitration → SOP-constrained remediation
          → validation/audit.
        </p>
      </article>
    </section>

    <section class="card" style="margin-top:16px">
      <h2>SOTA-family proxy ablation</h2>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>Family gap</th>
            <th>Root</th>
            <th>Fault</th>
            <th>Accept</th>
            <th>Unsafe</th>
            <th>E2E</th>
          </tr>
        </thead>
        <tbody>
          {"".join(ablation_table_rows)}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""


def _copy_repo_doc_to_bundle(
    source_relative: str,
    destination: Path,
    fallback_title: str,
) -> None:
    """Copy a repository doc into the demo bundle when it is available.

    When the CLI is run from a packaged installation, repository-level docs may
    not be shipped. The bundle should still be exportable; in that case it emits
    a clear placeholder telling the user which source artifact was expected.
    """
    repo_root = Path(__file__).resolve().parents[1]
    source = repo_root / source_relative
    if source.exists():
        destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        return
    destination.write_text(
        (
            f"# {fallback_title}\n\n"
            f"Source document `{source_relative}` was not available in this "
            "installation. Generate the bundle from the repository checkout to "
            "include the full artifact.\n"
        ),
        encoding="utf-8",
    )


def cmd_export_demo_bundle(args):
    """Export a compact reproducible artifact bundle for defense/demo."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = _build_backend(args)
    strict_llm = not isinstance(backend, MockLLM)

    inc = build_scenario(args.scenario, seed=args.seed)
    try:
        result = EDGAROrchestrator(
            max_iterations=args.max_iter,
            auto_approve=not args.require_approval,
            llm_backend=backend,
            strict_llm=strict_llm,
            llm_samples=args.llm_samples,
        ).run(inc)
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc

    report_txt = output_dir / "incident_report.txt"
    report_html = output_dir / "incident_report.html"
    readiness_json = output_dir / "sota_readiness.json"
    ablation_json = output_dir / "sota_ablation.json"
    claims_md = output_dir / "SOTA_CLAIMS.md"
    method_card_md = output_dir / "METHOD_CARD.md"
    defense_qa_md = output_dir / "DEFENSE_QA.md"
    paper_tex = output_dir / "TELCO_MARCO_PAPER.tex"
    defense_card_md = output_dir / "SOTA_DEFENSE_CARD.md"
    distill_jsonl = output_dir / "planner_distill.jsonl"
    index_html = output_dir / "index.html"
    manifest_json = output_dir / "manifest.json"

    report_txt.write_text(render_report(result.blackboard, inc), encoding="utf-8")
    from telco_marco.core.html_report import write_html
    write_html(result.blackboard, str(report_html), inc)

    try:
        readiness = run_sota_readiness_evaluation(
            trials=args.readiness_trials,
            seed=args.seed,
            noise=args.readiness_noise,
            backend=backend,
            strict_llm=strict_llm,
            llm_samples=args.llm_samples,
        )
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc
    readiness_json.write_text(
        json.dumps(readiness, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    ablation = run_sota_family_ablation(
        trials=args.ablation_trials,
        seed=args.seed,
        noise=args.ablation_noise,
    )
    ablation_json.write_text(
        json.dumps(ablation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    claims_md.write_text(
        _render_sota_claims_markdown(readiness, ablation),
        encoding="utf-8",
    )

    records = build_planner_distillation_records(
        trials=args.distill_trials,
        seed=args.seed,
        include_blocked_hitl=True,
    )
    write_planner_distillation_jsonl(records, distill_jsonl)

    files = {
        "incident_report_text": report_txt.name,
        "incident_report_html": report_html.name,
        "sota_readiness_json": readiness_json.name,
        "sota_ablation_json": ablation_json.name,
        "sota_claims_markdown": claims_md.name,
        "method_card_markdown": method_card_md.name,
        "defense_qa_markdown": defense_qa_md.name,
        "scientific_paper_latex": paper_tex.name,
        "sota_defense_card_markdown": defense_card_md.name,
        "planner_distill_jsonl": distill_jsonl.name,
        "bundle_index_html": index_html.name,
    }
    manifest = {
        "schema": "telco-marco-demo-bundle-v1",
        "incident": {
            "scenario": args.scenario,
            "seed": args.seed,
            "incident_id": inc.incident_id,
            "title": inc.title,
            "correct_root": result.correct_root,
            "correct_fault_class": result.correct_fault_class,
            "accepted": bool(result.verdict and result.verdict.accepted),
        },
        "llm": {
            "provider": getattr(backend, "name", "mock"),
            "model": getattr(backend, "model", "deterministic"),
            "samples": args.llm_samples,
        },
        "summary": {
            "readiness_score": (
                result.blackboard.sota_alignment_card.readiness_score
                if result.blackboard.sota_alignment_card else 0.0
            ),
            "llm_active_count": (
                result.blackboard.llm_usage_audit.active_count
                if result.blackboard.llm_usage_audit else 0
            ),
            "llm_fallback_count": (
                result.blackboard.llm_usage_audit.fallback_count
                if result.blackboard.llm_usage_audit else 0
            ),
            "distill_records": len(records),
        },
        "files": files,
        "reproduce": {
            "single_incident": (
                "python3 -m telco_marco.cli run "
                f"--scenario {args.scenario} --seed {args.seed} "
                "--html incident_report.html"
            ),
            "sota_readiness": (
                "python3 -m telco_marco.cli evaluate-sota-readiness "
                f"--trials {args.readiness_trials} --seed {args.seed} "
                "--output sota_readiness.json"
            ),
            "sota_ablation": (
                "python3 -m telco_marco.cli evaluate-sota-ablation "
                f"--trials {args.ablation_trials} --seed {args.seed} "
                "--output sota_ablation.json"
            ),
        },
    }
    manifest_json.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    method_card_md.write_text(
        _render_method_card_markdown(manifest, readiness),
        encoding="utf-8",
    )
    defense_qa_md.write_text(
        _render_defense_qa_markdown(manifest, readiness, ablation),
        encoding="utf-8",
    )
    _copy_repo_doc_to_bundle(
        "docs/TELCO_MARCO_PAPER.tex",
        paper_tex,
        "TELCO-MARCO Scientific Paper",
    )
    _copy_repo_doc_to_bundle(
        "docs/SOTA_DEFENSE_CARD.md",
        defense_card_md,
        "TELCO-MARCO SOTA Defense Card",
    )
    index_html.write_text(
        _render_demo_bundle_index(manifest, readiness, ablation),
        encoding="utf-8",
    )

    print(f"Demo bundle written to {output_dir.resolve()}")
    for label, filename in files.items():
        print(f"  {label}: {filename}")
    print(f"  manifest: {manifest_json.name}")


def cmd_benchmark_export(args):
    try:
        cases = build_synthetic_benchmark_cases(
            trials=args.trials,
            seed=args.seed,
            noise=args.noise,
            calibration_fraction=args.calibration_fraction,
        )
        output = write_benchmark_jsonl(cases, args.output)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot export benchmark: {exc}") from exc
    calibration = sum(case.split == "calibration" for case in cases)
    print(f"Benchmark JSONL written to {output.resolve()}")
    print(
        f"cases={len(cases)} calibration={calibration} "
        f"test={len(cases) - calibration}"
    )
    print("Note: this is a protocol fixture, not a public/field benchmark.")


def cmd_evaluate_dataset(args):
    backend = _build_backend(args)
    include_baselines = None
    if getattr(args, "include_baselines", None):
        include_baselines = [
            value.strip() for value in args.include_baselines.split(",")
            if value.strip()
        ]
    try:
        run_dataset_benchmark(
            dataset_path=args.dataset,
            split=None if args.split == "all" else args.split,
            output_path=args.output,
            backend=backend,
            include_direct_llm=args.include_direct_llm,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            confidence=args.confidence,
            prediction_paths=args.predictions,
            include_baselines=include_baselines,
        )
    except (BenchmarkDataError, ValueError) as exc:
        raise SystemExit(f"Benchmark error: {exc}") from exc
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc


def _load_pricing_file(path_value: str):
    if not path_value:
        return None
    path = Path(path_value)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Pricing file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Invalid pricing JSON in {path}: line {exc.lineno}, column {exc.colno}"
        ) from exc


def _validate_pricing_config(pricing, providers):
    if not pricing:
        return
    missing = []
    invalid = []
    for provider, model in providers:
        if not model:
            continue
        keys = [f"{provider}:{model}", model, provider]
        row = None
        matched_key = ""
        for key in keys:
            value = pricing.get(key) if isinstance(pricing, dict) else None
            if isinstance(value, dict):
                row = value
                matched_key = key
                break
        if row is None:
            missing.append(f"{provider}:{model}")
            continue
        input_price = float(
            row.get("input_per_1m") or row.get("prompt_per_1m") or 0.0
        )
        output_price = float(
            row.get("output_per_1m") or row.get("completion_per_1m") or 0.0
        )
        if input_price <= 0.0 or output_price <= 0.0:
            invalid.append(matched_key)
    if missing or invalid:
        parts = []
        if missing:
            parts.append("missing provider:model pricing for " + ", ".join(missing))
        if invalid:
            parts.append("non-positive pricing for " + ", ".join(invalid))
        raise SystemExit("Pricing file error: " + "; ".join(parts))


def _parse_provider_specs(value: str):
    specs = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            provider, model = item.split(":", 1)
            specs.append((provider.strip(), model.strip() or None))
        else:
            specs.append((item, None))
    if not specs:
        raise SystemExit("At least one provider is required")
    return specs


def cmd_evaluate_llm_matrix(args):
    providers = _parse_provider_specs(args.providers)
    pricing = _load_pricing_file(args.pricing_file)
    _validate_pricing_config(pricing, providers)
    if args.request_timeout is not None:
        if args.request_timeout <= 0:
            raise SystemExit("--request-timeout must be positive")
        os.environ["TELCO_MARCO_LLM_TIMEOUT"] = str(args.request_timeout)
    try:
        run_llm_matrix(
            dataset_path=args.dataset,
            providers=providers,
            backend_factory=get_backend,
            split=None if args.split == "all" else args.split,
            case_limit=args.case_limit,
            output_path=args.output,
            pricing=pricing,
            confidence=args.confidence,
            seed=args.seed,
            continue_on_error=args.continue_on_error,
        )
    except (BenchmarkDataError, ValueError) as exc:
        raise SystemExit(f"Benchmark error: {exc}") from exc
    except (LLMConfigurationError, LLMRequestError) as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc


def cmd_validate_case_study(args):
    try:
        summary = validate_public_case_study(
            load_public_case_study(args.case_study)
        )
    except CaseStudyValidationError as exc:
        raise SystemExit(f"Case-study validation error: {exc}") from exc
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Case-study validation summary written to {path.resolve()}")
    print("Case-study artifact: OK")
    print(f"case_study_id={summary['case_study_id']}")
    print(f"telemetry_items={summary['telemetry_items']}")
    print(f"public_redaction_passed={summary['public_redaction_passed']}")


def cmd_evaluate_calibrated_arbiter(args):
    backend = _build_backend(args)
    candidates = None
    if args.candidate_methods:
        candidates = [
            value.strip() for value in args.candidate_methods.split(",")
            if value.strip()
        ]
    try:
        run_calibrated_metric_arbiter(
            dataset_path=args.dataset,
            output_path=args.output,
            backend=backend,
            calibration_split=args.calibration_split,
            test_split=args.test_split,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            confidence=args.confidence,
            prediction_paths=args.predictions,
            candidate_methods=candidates,
            policy_granularity=args.policy_granularity,
            min_support=args.min_support,
            reliability_confidence=args.reliability_confidence,
        )
    except (BenchmarkDataError, ValueError) as exc:
        raise SystemExit(f"Benchmark error: {exc}") from exc
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc


def cmd_import_rcaeval(args):
    try:
        systems = [
            value.strip() for value in args.systems.split(",")
            if value.strip()
        ] if args.systems else None
        public_cases = load_rcaeval_dataset(
            args.source,
            systems=systems,
            normal_window=args.normal_window,
            anomaly_window=args.anomaly_window,
        )
        benchmark_cases = [
            BenchmarkCase(
                case_id=case.case_id,
                split=case.split,
                source=f"RCAEval-{case.incident.meta['rcaeval_system']}",
                tags=case.tags,
                incident=case.incident,
            )
            for case in public_cases
        ]
        dataset_output = write_benchmark_jsonl(
            benchmark_cases, args.output
        )
        prediction_output = None
        if args.baro_predictions:
            prediction_output = Path(args.baro_predictions)
            prediction_output.parent.mkdir(parents=True, exist_ok=True)
            prediction_output.write_text(
                "\n".join(
                    json.dumps(record, sort_keys=True)
                    for record in baro_prediction_records(public_cases)
                ) + "\n",
                encoding="utf-8",
            )
        baseline_outputs = []
        if args.baseline_output_dir:
            baseline_dir = Path(args.baseline_output_dir)
            baseline_dir.mkdir(parents=True, exist_ok=True)
            for method in ("baro_public", "multi_source_baro_public"):
                path = baseline_dir / f"{method}.jsonl"
                path.write_text(
                    "\n".join(
                        json.dumps(record, sort_keys=True)
                        for record in baro_prediction_records(
                            public_cases,
                            method=method,
                        )
                    ) + "\n",
                    encoding="utf-8",
                )
                baseline_outputs.append(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot import RCAEval: {exc}") from exc
    split_counts = {
        name: sum(case.split == name for case in public_cases)
        for name in ("calibration", "test")
    }
    print(f"RCAEval benchmark written to {dataset_output.resolve()}")
    if prediction_output:
        print(f"BARO predictions written to {prediction_output.resolve()}")
    for path in baseline_outputs:
        print(f"Baseline predictions written to {path.resolve()}")
    print(
        f"cases={len(public_cases)} "
        f"calibration={split_counts['calibration']} "
        f"test={split_counts['test']}"
    )
    systems = sorted({
        str(case.incident.meta.get("rcaeval_system", ""))
        for case in public_cases
    })
    print("systems=" + ",".join(systems))
    print("Ground-truth labels are isolated by evaluate-dataset before inference.")


def cmd_export_planner_distill(args):
    try:
        records = build_planner_distillation_records(
            trials=args.trials,
            seed=args.seed,
            include_blocked_hitl=not args.no_blocked_hitl,
        )
        output = write_planner_distillation_jsonl(records, args.output)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot export planner distillation data: {exc}") from exc
    avg_reward = (
        sum(record["reward"]["total"] for record in records) / len(records)
        if records else 0.0
    )
    blocked = sum(
        "hitl_blocked" in record.get("tags", [])
        for record in records
    )
    print(f"Planner SFT/RFT JSONL written to {output.resolve()}")
    print(f"records={len(records)} blocked_hitl={blocked} avg_reward={avg_reward:.3f}")
    print("privacy: prompts/completions exclude ground-truth labels and secrets")


def main(argv=None):
    p = argparse.ArgumentParser(prog="telco-marco",
                                description="TELCO-MARCO multi-agent telecom RCA")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="list demo scenarios")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("run", help="run one incident end-to-end")
    source = sp.add_mutually_exclusive_group()
    source.add_argument("--scenario", type=int, default=None)
    source.add_argument("--incident-file",
                        help="FM/PM/CMDB incident payload in canonical JSON format")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=2)
    sp.add_argument("--require-approval", action="store_true",
                    help="do not auto-approve high-risk steps (HITL)")
    sp.add_argument("--html", type=str, default=None,
                    help="write a self-contained HTML report to this path")
    sp.add_argument("--viz", type=str, default=None,
                    help="render the TACG to this path (.png or .svg)")
    sp.add_argument("--debate", action="store_true",
                    help="print the LLM-driven debate transcript")
    sp.add_argument("--llm-provider", choices=("mock", "openai", "deepseek"),
                    default=None,
                    help="LLM provider (default: TELCO_MARCO_LLM or mock)")
    sp.add_argument("--llm-model", default=None,
                    help="model override (default: TELCO_MARCO_MODEL or provider default)")
    sp.add_argument("--llm-samples", type=int, default=1,
                    help="validated LLM self-consistency samples for diagnosis")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("llm-check", help="send one lightweight provider request")
    sp.add_argument("--llm-provider", choices=("mock", "openai", "deepseek"),
                    default=None,
                    help="LLM provider (default: TELCO_MARCO_LLM or mock)")
    sp.add_argument("--llm-model", default=None,
                    help="model override (default: TELCO_MARCO_MODEL or provider default)")
    sp.set_defaults(func=cmd_llm_check)

    sp = sub.add_parser("evaluate", help="run benchmark vs baselines")
    sp.add_argument("--trials", type=int, default=20)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="",
                    help="noise model: none|environment|red_herring|kpi_jitter|"
                         "stale_alarm|dropped_alarm|duplicate_storm|clock_skew|"
                         "missing_root|missing_root_evidence|hard")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser(
        "evaluate-llm",
        help="compare a grounded direct-LLM RCA baseline with TELCO-MARCO",
    )
    sp.add_argument("--trials", type=int, default=9)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="")
    sp.add_argument("--llm-provider", choices=("openai", "deepseek"), default=None)
    sp.add_argument("--llm-model", default=None)
    sp.set_defaults(func=cmd_evaluate_llm)

    sp = sub.add_parser(
        "evaluate-active",
        help="benchmark abstain + active telemetry acquisition recovery",
    )
    sp.add_argument("--trials", type=int, default=20)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=2)
    sp.set_defaults(func=cmd_evaluate_active)

    sp = sub.add_parser(
        "evaluate-risk",
        help="benchmark selective risk-coverage operating points",
    )
    sp.add_argument("--trials", type=int, default=60)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety",
                    help="noise model or mixed_safety")
    sp.add_argument("--thresholds", default=None,
                    help="comma-separated confidence thresholds, e.g. 0.35,0.45,0.55")
    sp.add_argument("--max-uncertainty", type=float, default=0.35)
    sp.add_argument("--min-margin", type=float, default=0.10)
    sp.add_argument("--target-risk", type=float, default=0.0)
    sp.set_defaults(func=cmd_evaluate_risk)

    sp = sub.add_parser(
        "evaluate-risk-control",
        help="calibrate EWAC-U risk on one split and evaluate held-out safety",
    )
    sp.add_argument("--cal-trials", dest="cal_trials", type=int, default=60)
    sp.add_argument("--test-trials", dest="test_trials", type=int, default=60)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety",
                    help="noise model or mixed_safety")
    sp.add_argument("--thresholds", default=None,
                    help="comma-separated confidence thresholds, e.g. 0.35,0.45,0.55")
    sp.add_argument("--max-uncertainty", type=float, default=0.35)
    sp.add_argument("--min-margin", type=float, default=0.10)
    sp.add_argument("--target-risk", type=float, default=0.0)
    sp.set_defaults(func=cmd_evaluate_risk_control)

    sp = sub.add_parser(
        "evaluate-risk-bound",
        help="select EWAC-U operating point using a statistical risk upper bound",
    )
    sp.add_argument("--cal-trials", dest="cal_trials", type=int, default=60)
    sp.add_argument("--test-trials", dest="test_trials", type=int, default=60)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety",
                    help="noise model or mixed_safety")
    sp.add_argument("--thresholds", default=None,
                    help="comma-separated confidence thresholds, e.g. 0.35,0.45,0.55")
    sp.add_argument("--target-risk", type=float, default=0.10,
                    help="maximum calibration risk upper bound")
    sp.add_argument("--alpha", type=float, default=0.05,
                    help="one-sided error probability for the risk upper bound")
    sp.add_argument("--max-uncertainty", type=float, default=0.35)
    sp.add_argument("--min-margin", type=float, default=0.10)
    sp.set_defaults(func=cmd_evaluate_risk_bound)

    sp = sub.add_parser(
        "evaluate-concurrent",
        help="benchmark safe escalation under concurrent independent faults",
    )
    sp.add_argument("--trials", type=int, default=20)
    sp.add_argument("--seed", type=int, default=7)
    sp.set_defaults(func=cmd_evaluate_concurrent)

    sp = sub.add_parser(
        "evaluate-sota-readiness",
        help=(
            "aggregate runtime SOTA-alignment artifacts for "
            "TAMO/mABC/MAS-SLM/Flow-of-Action"
        ),
    )
    sp.add_argument("--trials", type=int, default=9)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="",
                    help="noise model or mixed_safety")
    sp.add_argument("--output", default=None,
                    help="write machine-readable SOTA readiness JSON")
    sp.add_argument("--llm-provider", choices=("mock", "openai", "deepseek"),
                    default="mock",
                    help="LLM provider (default: mock)")
    sp.add_argument("--llm-model", default=None)
    sp.add_argument("--llm-samples", type=int, default=1,
                    help="validated LLM self-consistency samples for diagnosis")
    sp.set_defaults(func=cmd_evaluate_sota_readiness)

    sp = sub.add_parser(
        "evaluate-sota-ablation",
        help=(
            "proxy ablation for SOTA mechanism families: "
            "TAMO/mABC/MAS-SLM/Flow-of-Action"
        ),
    )
    sp.add_argument("--trials", type=int, default=30)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety",
                    help="noise model or mixed_safety")
    sp.add_argument("--output", default=None,
                    help="write machine-readable SOTA-family ablation JSON")
    sp.set_defaults(func=cmd_evaluate_sota_ablation)

    sp = sub.add_parser(
        "export-demo-bundle",
        help="export report + SOTA JSON + planner distill artifacts for defense",
    )
    sp.add_argument("--output-dir", required=True,
                    help="destination directory for the demo bundle")
    sp.add_argument("--scenario", type=int, default=8)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=2)
    sp.add_argument("--require-approval", action="store_true",
                    help="do not auto-approve high-risk steps (HITL)")
    sp.add_argument("--readiness-trials", type=int, default=3)
    sp.add_argument("--readiness-noise", default="")
    sp.add_argument("--ablation-trials", type=int, default=6)
    sp.add_argument("--ablation-noise", default="mixed_safety")
    sp.add_argument("--distill-trials", type=int, default=3)
    sp.add_argument("--llm-provider", choices=("mock", "openai", "deepseek"),
                    default="mock")
    sp.add_argument("--llm-model", default=None)
    sp.add_argument("--llm-samples", type=int, default=1,
                    help="validated LLM self-consistency samples for diagnosis")
    sp.set_defaults(func=cmd_export_demo_bundle)

    sp = sub.add_parser(
        "benchmark-export",
        help="export a canonical JSONL benchmark fixture",
    )
    sp.add_argument("--output", required=True,
                    help="destination .jsonl path")
    sp.add_argument("--trials", type=int, default=60)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety")
    sp.add_argument("--calibration-fraction", type=float, default=0.2)
    sp.set_defaults(func=cmd_benchmark_export)

    sp = sub.add_parser(
        "evaluate-dataset",
        help="run a label-isolated JSONL benchmark with confidence intervals",
    )
    sp.add_argument("--dataset", required=True,
                    help="canonical benchmark .jsonl file")
    sp.add_argument("--split", default="test",
                    help="dataset split to evaluate, or 'all'")
    sp.add_argument("--output", default=None,
                    help="write a machine-readable JSON result artifact")
    sp.add_argument("--bootstrap-samples", type=int, default=1000)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--confidence", type=float, default=0.95)
    sp.add_argument("--include-direct-llm", action="store_true",
                    help="also call a one-shot direct-LLM baseline")
    sp.add_argument(
        "--include-baselines",
        default=None,
        help=(
            "comma-separated baselines to run; supports deterministic "
            "baselines plus direct_llm,cot_llm,react_single_agent"
        ),
    )
    sp.add_argument(
        "--predictions",
        action="append",
        default=[],
        help="external method prediction JSONL; repeat for multiple files",
    )
    sp.add_argument(
        "--llm-provider",
        choices=("mock", "openai", "deepseek"),
        default="mock",
        help="backend for TELCO-MARCO; real backend required by --include-direct-llm",
    )
    sp.add_argument("--llm-model", default=None)
    sp.set_defaults(func=cmd_evaluate_dataset)

    sp = sub.add_parser(
        "evaluate-llm-matrix",
        help="compare real LLM providers on the same bounded dataset split",
    )
    sp.add_argument("--dataset", required=True,
                    help="canonical benchmark .jsonl file")
    sp.add_argument(
        "--providers",
        required=True,
        help="comma-separated provider:model specs, e.g. "
             "openai:gpt-4o-mini,deepseek:deepseek-v4-pro",
    )
    sp.add_argument("--split", default="test",
                    help="dataset split to evaluate, or 'all'")
    sp.add_argument("--case-limit", type=int, default=30)
    sp.add_argument("--pricing-file", default=None,
                    help="JSON with input_per_1m/output_per_1m by provider:model")
    sp.add_argument("--output", default=None,
                    help="write a machine-readable JSON result artifact")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--confidence", type=float, default=0.95)
    sp.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="per-provider HTTP timeout in seconds for real LLM calls",
    )
    sp.add_argument(
        "--continue-on-error",
        action="store_true",
        help="record failed LLM cases as abstentions instead of aborting",
    )
    sp.set_defaults(func=cmd_evaluate_llm_matrix)

    sp = sub.add_parser(
        "validate-case-study",
        help="validate a redacted public telco case-study JSON artifact",
    )
    sp.add_argument("--case-study", required=True,
                    help="redacted public case-study JSON")
    sp.add_argument("--output", default=None,
                    help="write a validation summary JSON")
    sp.set_defaults(func=cmd_validate_case_study)

    sp = sub.add_parser(
        "evaluate-calibrated-arbiter",
        help=(
            "train a source-wise metric expert arbiter on calibration split "
            "and evaluate on held-out test"
        ),
    )
    sp.add_argument("--dataset", required=True,
                    help="canonical benchmark .jsonl file")
    sp.add_argument(
        "--predictions",
        action="append",
        default=[],
        help="external method prediction JSONL; repeat for multiple files",
    )
    sp.add_argument("--output", default=None,
                    help="write a machine-readable JSON result artifact")
    sp.add_argument("--calibration-split", default="calibration")
    sp.add_argument("--test-split", default="test")
    sp.add_argument("--bootstrap-samples", type=int, default=1000)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--confidence", type=float, default=0.95)
    sp.add_argument(
        "--candidate-methods",
        default=None,
        help="comma-separated candidates, default: TELCO-MARCO + external methods",
    )
    sp.add_argument(
        "--policy-granularity",
        choices=(
            "source",
            "source_root",
            "source_confidence",
            "source_root_confidence",
            "auto",
        ),
        default="source_root_confidence",
        help=(
            "calibration trust policy: source-level, source + predicted root, "
            "source + confidence bucket, the stronger supported root/confidence "
            "bucket, or auto selection using calibration-only CV"
        ),
    )
    sp.add_argument(
        "--min-support",
        type=int,
        default=2,
        help="minimum calibration cases for specialized reliability buckets",
    )
    sp.add_argument(
        "--reliability-confidence",
        type=float,
        default=0.80,
        help="Wilson lower-bound confidence used for calibration trust scores",
    )
    sp.add_argument(
        "--llm-provider",
        choices=("mock", "openai", "deepseek"),
        default="mock",
        help="backend for TELCO-MARCO during calibration/test scoring",
    )
    sp.add_argument("--llm-model", default=None)
    sp.set_defaults(func=cmd_evaluate_calibrated_arbiter)

    sp = sub.add_parser(
        "import-rcaeval",
        help="convert public RCAEval RE1/RE2/RE3 datasets into canonical benchmark JSONL",
    )
    sp.add_argument(
        "--source",
        required=True,
        help="directory containing RCAEval systems or their parent",
    )
    sp.add_argument(
        "--systems",
        default=None,
        help="comma-separated systems to import, e.g. RE1-OB or "
             "RE1-OB,RE2-OB,RE3-TT; default: infer from source",
    )
    sp.add_argument("--output", required=True,
                    help="destination canonical benchmark JSONL")
    sp.add_argument(
        "--baro-predictions",
        default=None,
        help="destination JSONL for case-aligned public BARO baseline",
    )
    sp.add_argument(
        "--baseline-output-dir",
        default=None,
        help="directory for generated BARO/multi-source baseline prediction JSONL",
    )
    sp.add_argument("--normal-window", type=int, default=300)
    sp.add_argument("--anomaly-window", type=int, default=300)
    sp.set_defaults(func=cmd_import_rcaeval)

    sp = sub.add_parser(
        "export-planner-distill",
        help="export SFT/RFT JSONL for a domain SLM solution planner",
    )
    sp.add_argument("--output", required=True,
                    help="destination planner distillation .jsonl")
    sp.add_argument("--trials", type=int, default=9)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument(
        "--no-blocked-hitl",
        action="store_true",
        help="skip negative/reward examples where HITL blocks execution",
    )
    sp.set_defaults(func=cmd_export_planner_distill)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
