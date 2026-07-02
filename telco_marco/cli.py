"""TELCO-MARCO command-line interface.

  python3 -m telco_marco.cli run        [--scenario N] [--seed S]
  python3 -m telco_marco.cli list
  python3 -m telco_marco.cli evaluate   [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-active [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-risk [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-risk-control [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli evaluate-risk-bound [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli calibrate-ewac [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli evaluate-ewac-policy --policy FILE
  python3 -m telco_marco.cli evaluate-concurrent [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-sota-readiness [--trials T] [--output FILE]
  python3 -m telco_marco.cli evaluate-sota-ablation [--trials T] [--output FILE]
  python3 -m telco_marco.cli export-demo-bundle --output-dir DIR
  python3 -m telco_marco.cli benchmark-export --output FILE
  python3 -m telco_marco.cli evaluate-dataset --dataset FILE [--output FILE]
  python3 -m telco_marco.cli evaluate-llm-matrix --dataset FILE --providers LIST
  python3 -m telco_marco.cli import-rcaeval --source DIR --output FILE
  python3 -m telco_marco.cli validate-case-study --case-study FILE
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import time
from pathlib import Path

from telco_marco.benchmark import (BenchmarkCase, BenchmarkDataError,
                                   build_synthetic_benchmark_cases,
                                   run_dataset_benchmark, run_llm_matrix,
                                   write_benchmark_jsonl)
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.core.report import render_report
from telco_marco.data.adapters import DictAdapter, IncidentPayloadError
from telco_marco.data.case_study import (CaseStudyValidationError,
                                         load_public_case_study,
                                         validate_public_case_study)
from telco_marco.data.generator import SCENARIO_LIBRARY, build_scenario
from telco_marco.data.knowledge import (KnowledgeBase, KnowledgeDataError,
                                        SOP_LIBRARY, TICKET_LIBRARY,
                                        build_knowledge_index,
                                        evaluate_retrieval,
                                        load_knowledge_file)
from telco_marco.data.rcaeval import load_rcaeval_dataset
from telco_marco.evaluation import (run_active_acquisition_evaluation,
                                    run_concurrent_fault_evaluation,
                                    run_evaluation, run_sota_family_ablation,
                                    run_risk_controlled_evaluation,
                                    run_selective_risk_evaluation,
                                    run_sota_readiness_evaluation,
                                    run_statistical_risk_bound_evaluation)
from telco_marco.llm.backend import (LLMConfigurationError, LLMRequestError,
                                     get_backend)
from telco_marco.llm.embedding import get_embedding_backend
from telco_marco.risk_coverage import run_risk_coverage_analysis
from telco_marco.calibration import run_calibration_analysis
from telco_marco.ewac_policy import (evaluate_saved_ewac_policy,
                                     run_ewac_policy_calibration)
from telco_marco.diagnostic_triage import (
    DiagnosticTriagePolicyError,
    calibrate_diagnostic_triage_policy,
)
from telco_marco.generalization import run_generalization_analysis

LLM_PROVIDER_CHOICES = ("mock", "openai", "deepseek")


def cmd_list(_args):
    print("Available scenarios:")
    for i, (root, fc, title) in enumerate(SCENARIO_LIBRARY):
        print(f"  [{i}] {title}")
        print(f"      root={root}  fault_class={fc}")


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                 "TELCO_MARCO_EMBEDDING_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "<redacted>")
    return f"{type(exc).__name__}: {message}"


def _build_backend(args):
    try:
        return get_backend(args.llm_provider, args.llm_model)
    except LLMConfigurationError as exc:
        raise SystemExit(f"LLM configuration error: {exc}") from exc


def _add_llm_args(parser):
    parser.add_argument("--llm-provider", choices=LLM_PROVIDER_CHOICES,
                        default=None,
                        help="LLM provider (default: TELCO_MARCO_LLM)")
    parser.add_argument("--llm-model", default=None,
                        help="model override (default: TELCO_MARCO_MODEL or provider default)")


def _add_rag_runtime_args(parser):
    parser.add_argument("--knowledge-index", default=None,
                        help="SQLite SOP/ticket hybrid index")
    parser.add_argument("--rag-sop-reranker", action="store_true",
                        help="enable bounded LLM reranking for approved SOP candidates")
    parser.add_argument("--embedding-provider", choices=("openai-compatible",),
                        default=None, help="query embedding provider")
    parser.add_argument("--embedding-model", default=None,
                        help="embedding model matching the knowledge index")
    parser.add_argument("--embedding-base-url", default=None,
                        help="optional OpenAI-compatible embedding endpoint")


def _build_embedding(args, required: bool = False):
    provider = getattr(args, "embedding_provider", None) or os.getenv(
        "TELCO_MARCO_EMBEDDING_PROVIDER"
    )
    if not provider and not required:
        return None
    try:
        return get_embedding_backend(
            provider=provider,
            model=getattr(args, "embedding_model", None),
            base_url=getattr(args, "embedding_base_url", None),
        )
    except (LLMConfigurationError, ValueError) as exc:
        if required:
            raise SystemExit(f"Embedding configuration error: {exc}") from exc
        return None


def _build_knowledge_base(args) -> KnowledgeBase:
    return KnowledgeBase(
        index_path=getattr(args, "knowledge_index", None),
        embedding_backend=_build_embedding(args, required=False),
    )


def _build_ewac_config(args):
    policy_path = getattr(args, "ewac_policy", None)
    if not policy_path:
        return None
    from telco_marco.agents.consensus import EWACConfig
    return EWACConfig(policy_path=policy_path)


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
    kb = _build_knowledge_base(args)
    try:
        res = EDGAROrchestrator(
            kb=kb,
            ewac=_build_ewac_config(args),
            max_iterations=args.max_iter,
            llm_backend=backend,
            strict_llm=True,
            llm_samples=args.llm_samples,
            enable_sop_reranker=args.rag_sop_reranker,
            diagnostic_triage_policy=args.diagnostic_triage_policy,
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
    print(f"model={getattr(backend, 'model', 'unknown')}")
    print(f"latency_ms={latency_ms:.1f}")


def _load_knowledge_corpus(args):
    sops = [] if args.no_builtins else list(SOP_LIBRARY)
    tickets = [] if args.no_builtins else list(TICKET_LIBRARY)
    for path in args.sops or []:
        sops.extend(load_knowledge_file(path, "sop"))
    for path in args.tickets or []:
        tickets.extend(load_knowledge_file(path, "ticket"))
    ids = [f"sop:{item.id}" for item in sops] + [f"ticket:{item.id}" for item in tickets]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise KnowledgeDataError("duplicate document IDs: " + ", ".join(duplicates))
    if not sops and not tickets:
        raise KnowledgeDataError("knowledge corpus is empty")
    return sops, tickets


def cmd_index_knowledge(args):
    try:
        sops, tickets = _load_knowledge_corpus(args)
        embedding = None if args.lexical_only else _build_embedding(args, required=True)
        summary = build_knowledge_index(
            args.output, sops, tickets, embedding_backend=embedding,
            incremental=not args.rebuild,
        )
    except (KnowledgeDataError, OSError, sqlite3.Error) as exc:
        raise SystemExit(f"Knowledge index error: {exc}") from exc
    print(json.dumps(summary, indent=2, sort_keys=True))


def cmd_evaluate_retrieval(args):
    kb = KnowledgeBase(
        index_path=args.knowledge_index,
        embedding_backend=_build_embedding(args, required=False),
    )
    try:
        result = evaluate_retrieval(kb, args.qrels, k=args.k)
    except KnowledgeDataError as exc:
        raise SystemExit(f"Retrieval evaluation error: {exc}") from exc
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


def cmd_evaluate(args):
    backend = _build_backend(args)
    kb = _build_knowledge_base(args)
    run_evaluation(
        trials=args.trials,
        seed=args.seed,
        noise=args.noise,
        backend=backend,
        kb=kb,
        ewac=_build_ewac_config(args),
        enable_sop_reranker=args.rag_sop_reranker,
    )


def cmd_evaluate_active(args):
    backend = _build_backend(args)
    run_active_acquisition_evaluation(
        trials=args.trials,
        seed=args.seed,
        max_iterations=args.max_iter,
        backend=backend,
    )


def cmd_evaluate_risk(args):
    backend = _build_backend(args)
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
        backend=backend,
    )


def cmd_risk_coverage(args):
    run_risk_coverage_analysis(
        results_path=args.results,
        error_key=args.error,
        output_path=args.output,
        focus_method=args.focus_method,
        eligibility_key=args.eligibility_key,
    )


def cmd_calibrate_diagnostic_triage(args):
    try:
        policy = calibrate_diagnostic_triage_policy(
            results_path=args.results,
            output_path=args.output,
            method=args.method,
            target_risk=args.target_risk,
            alpha=args.alpha,
            max_uncertainty=args.max_uncertainty,
        )
    except (OSError, json.JSONDecodeError, DiagnosticTriagePolicyError) as exc:
        raise SystemExit(f"Diagnostic triage calibration error: {exc}") from exc
    selected = policy.get("calibration", {}).get("selected")
    if selected:
        print(
            "Diagnostic triage policy selected: "
            f"threshold={selected['threshold']:.3f} "
            f"coverage={selected['coverage']*100:.1f}% "
            f"risk_upper_bound={selected['risk_upper_bound']:.3f}"
        )
    else:
        print("Diagnostic triage calibration infeasible; policy fails closed.")
    if args.output:
        print(f"Artifact: {Path(args.output).resolve()}")


def cmd_calibration(args):
    methods = (
        [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.methods else None
    )
    run_calibration_analysis(
        results_path=args.results,
        target=args.target,
        bins=args.bins,
        methods=methods,
        output_path=args.output,
    )


def cmd_generalization(args):
    run_generalization_analysis(
        results_path=args.results,
        output_path=args.output,
        transferable_only=args.transferable_only,
    )


def cmd_evaluate_risk_control(args):
    backend = _build_backend(args)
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
        backend=backend,
    )


def cmd_evaluate_risk_bound(args):
    backend = _build_backend(args)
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
        backend=backend,
    )


def cmd_calibrate_ewac(args):
    backend = _build_backend(args)
    thresholds = None
    if args.thresholds:
        thresholds = tuple(float(value) for value in args.thresholds.split(","))
    run_ewac_policy_calibration(
        calibration_trials=args.cal_trials,
        test_trials=args.test_trials,
        seed=args.seed,
        noise=args.noise,
        thresholds=thresholds,
        target_risk=args.target_risk,
        alpha=args.alpha,
        calibration_bins=args.bins,
        output_path=args.output,
        backend=backend,
    )


def cmd_evaluate_ewac_policy(args):
    backend = _build_backend(args)
    evaluate_saved_ewac_policy(
        policy_path=args.policy,
        test_trials=args.test_trials,
        seed=args.seed,
        noise=args.noise,
        calibration_bins=args.bins,
        output_path=args.output,
        backend=backend,
    )


def cmd_evaluate_concurrent(args):
    backend = _build_backend(args)
    run_concurrent_fault_evaluation(
        trials=args.trials,
        seed=args.seed,
        backend=backend,
    )


def cmd_evaluate_sota_readiness(args):
    backend = _build_backend(args)
    try:
        artifact = run_sota_readiness_evaluation(
            trials=args.trials,
            seed=args.seed,
            noise=args.noise,
            backend=backend,
            strict_llm=True,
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
    backend = _build_backend(args)
    artifact = run_sota_family_ablation(
        trials=args.trials,
        seed=args.seed,
        noise=args.noise,
        backend=backend,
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
        "TELCO-MARCO is evaluated as a diagnostic copilot. Runtime evidence "
        "ends at active telemetry, SOP recommendation, and human handoff.",
        "",
        f"- Mean readiness: `{summary.get('mean_readiness_score', 0.0):.3f}`",
        f"- Root accuracy: `{_pct(summary.get('root_accuracy', 0.0))}`",
        f"- Fault-class accuracy: `{_pct(summary.get('fault_class_accuracy', 0.0))}`",
        "",
        "## Claims, evidence, caveats",
        "",
        "| Claim | Evidence | Caveat |",
        "|---|---|---|",
        "| Topology-aware multimodal RCA | TACG, observation profile, evidence IDs | Depends on telemetry quality |",
        "| Bounded LLM verification | GVL schema/ID/direct-root guards | LLM judgment remains fallible |",
        "| Active missing-data recovery | InformationRequest and provider status | Read-only and budget-limited |",
        "| Human-operable output | conclusive/inconclusive handoff brief | Requires NOC follow-through |",
        "",
        "Proxy ablations are mechanism checks, not official reproductions of external systems.",
        "",
    ]
    return "\n".join(lines)

def _render_defense_qa_markdown(
    manifest: dict,
    readiness: dict,
    ablation: dict,
) -> str:
    """Render a concise viva/defense cheat sheet from generated artifacts."""
    files = manifest.get("files", {})
    return "\n".join([
        "# TELCO-MARCO Defense Q&A",
        "",
        "## Pitch",
        "",
        "TELCO-MARCO is a telecom diagnostic copilot: grounded RCA, active "
        "read-only telemetry acquisition, calibrated conclusive triage, and "
        "an operator handoff brief.",
        "",
        "## What is the safety boundary?",
        "",
        "The orchestrator exposes no network-change interface. Unknown IDs and "
        "malformed verifier/policy output fail closed. The NOC engineer is the "
        "final operational decision maker.",
        "",
        "## How is consensus audited?",
        "",
        "`AgentChainAudit` records weighted specialist votes and "
        "`ConsensusRobustnessAudit` checks single-vote drop/flip stability.",
        "",
        "## Is EWAC-U optimal?",
        "",
        "No. It is an interpretable monotone score. The conclusive threshold is "
        "selected on calibration data under a Clopper-Pearson error bound.",
        "",
        "## What happens on inconclusive cases?",
        "",
        "The system requests missing telemetry, retries within a query budget, "
        "then lists unavailable evidence and practical manual NOC checks.",
        "",
        "## Evidence to open",
        "",
        f"- `{files.get('incident_report_html', 'incident_report.html')}`",
        f"- `{files.get('sota_claims_markdown', 'SOTA_CLAIMS.md')}`",
        f"- `{files.get('scientific_paper_latex', 'TELCO_MARCO_PAPER.tex')}`",
        "",
    ])

def _render_method_card_markdown(manifest: dict, readiness: dict) -> str:
    """Render a one-page Vietnamese method card for easy explanation."""
    files = manifest.get("files", {})
    return "\n".join([
        "# TELCO-MARCO Method Card",
        "",
        "## Mục tiêu",
        "",
        "Trợ lý chẩn đoán cho NOC: gom telemetry, suy luận root cause, hỏi thêm "
        "dữ liệu khi thiếu, khuyến nghị SOP và bàn giao cho con người.",
        "",
        "## Quy trình",
        "",
        "`Evidence -> Diagnosis -> Grounded Arbitration -> Acquisition -> Report`",
        "",
        "| Lớp | Artifact |",
        "|---|---|",
        "| Quan sát đa nguồn | TimeAlignedObservationProfile, TACG |",
        "| Chẩn đoán có kiểm chứng | Hypothesis, GVL, EWAC-U |",
        "| Thu thập chủ động | InformationRequest |",
        "| Bàn giao NOC | SOP recommendations, Operator Handoff Brief |",
        "",
        "Runtime không có giao diện thay đổi trạng thái mạng.",
        "",
        f"Mở tiếp: `{files.get('incident_report_html', 'incident_report.html')}`.",
        "",
    ])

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
            f"<td>{_escape_html(_pct(row.get('conclusive_triage_coverage', 0.0)))}</td>"
            f"<td>{_escape_html(_pct(row.get('conclusive_triage_error_rate', 0.0)))}</td>"
            f"<td>{_escape_html(_pct(row.get('handoff_ready_rate', 0.0)))}</td>"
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
        Bundle tái lập cho diagnostic copilot: incident report, claim ledger,
        SOTA-readiness và proxy ablation.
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
          conclusive={_escape_html(_pct(readiness_summary.get("conclusive_triage_coverage", 0.0)))},
          error={_escape_html(_pct(readiness_summary.get("conclusive_triage_error_rate", 0.0)))}
        </p>
      </article>
      <article class="card">
        <h2>Audit footprint</h2>
        <p class="metric">{_escape_html(claim_count)}</p>
        <p class="muted">
          defense claims; LLM active={_escape_html(run_summary.get("llm_active_count", 0))}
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
          <li><a href="manifest.json">manifest.json</a></li>
          <li>{link("incident_report_text", "incident_report.txt")}</li>
        </ul>
      </article>
      <article class="card">
        <h2>Luận điểm bảo vệ</h2>
        <p>
          TELCO-MARCO không chỉ là RCA metric-only. Bundle này chứng minh một
          pipeline trợ lý: LLM perception/fusion → hypothesis → grounded
          debate/verification → EWAC arbitration → active telemetry → NOC handoff.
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
            <th>Conclusive</th>
            <th>Error</th>
            <th>Handoff</th>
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

    inc = build_scenario(args.scenario, seed=args.seed)
    try:
        result = EDGAROrchestrator(
            max_iterations=args.max_iter,
            llm_backend=backend,
            strict_llm=True,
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
            strict_llm=True,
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
        backend=backend,
    )
    ablation_json.write_text(
        json.dumps(ablation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    claims_md.write_text(
        _render_sota_claims_markdown(readiness, ablation),
        encoding="utf-8",
    )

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
            "provider": getattr(backend, "name", "unknown"),
            "model": getattr(backend, "model", "unknown"),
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
    try:
        run_dataset_benchmark(
            dataset_path=args.dataset,
            split=None if args.split == "all" else args.split,
            output_path=args.output,
            backend=backend,
            ewac=_build_ewac_config(args),
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            confidence=args.confidence,
            diagnostic_triage_policy=args.diagnostic_triage_policy,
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
    print(f"case_kind={summary['case_kind']}")
    print(f"source_count={summary['source_count']}")
    print(f"telemetry_items={summary['telemetry_items']}")
    print(f"public_redaction_passed={summary['public_redaction_passed']}")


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
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot import RCAEval: {exc}") from exc
    split_counts = {
        name: sum(case.split == name for case in public_cases)
        for name in ("calibration", "test")
    }
    print(f"RCAEval benchmark written to {dataset_output.resolve()}")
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="telco-marco",
                                description="TELCO-MARCO multi-agent telecom RCA")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="list demo scenarios")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("index-knowledge", help="build/update SOP and ticket RAG index")
    sp.add_argument("--output", required=True, help="destination SQLite index")
    sp.add_argument("--sops", action="append", default=[],
                    help="SOP JSON/JSONL corpus; repeat to merge files")
    sp.add_argument("--tickets", action="append", default=[],
                    help="ticket JSON/JSONL corpus; repeat to merge files")
    sp.add_argument("--no-builtins", action="store_true",
                    help="exclude the built-in demo corpus")
    sp.add_argument("--rebuild", action="store_true",
                    help="ignore reusable vectors from the previous index")
    sp.add_argument("--lexical-only", action="store_true",
                    help="build FTS/BM25 index without remote embeddings")
    sp.add_argument("--embedding-provider", choices=("openai-compatible",),
                    default=None)
    sp.add_argument("--embedding-model", default=None)
    sp.add_argument("--embedding-base-url", default=None)
    sp.set_defaults(func=cmd_index_knowledge)

    sp = sub.add_parser("evaluate-retrieval", help="evaluate SOP/ticket retrieval qrels")
    sp.add_argument("--qrels", required=True, help="JSON/JSONL retrieval query set")
    sp.add_argument("--knowledge-index", required=True, help="SQLite knowledge index")
    sp.add_argument("--k", type=int, default=3)
    sp.add_argument("--output", default=None, help="optional JSON result artifact")
    sp.add_argument("--embedding-provider", choices=("openai-compatible",),
                    default=None)
    sp.add_argument("--embedding-model", default=None)
    sp.add_argument("--embedding-base-url", default=None)
    sp.set_defaults(func=cmd_evaluate_retrieval)

    sp = sub.add_parser("run", help="run one incident end-to-end")
    source = sp.add_mutually_exclusive_group()
    source.add_argument("--scenario", type=int, default=None)
    source.add_argument("--incident-file",
                        help="FM/PM/CMDB incident payload in canonical JSON format")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=2)
    sp.add_argument("--html", type=str, default=None,
                    help="write a self-contained HTML report to this path")
    sp.add_argument("--viz", type=str, default=None,
                    help="render the TACG to this path (.png or .svg)")
    sp.add_argument("--debate", action="store_true",
                    help="print the LLM-driven debate transcript")
    sp.add_argument("--llm-provider", choices=LLM_PROVIDER_CHOICES,
                    default=None,
                    help="LLM provider (default: TELCO_MARCO_LLM)")
    sp.add_argument("--llm-model", default=None,
                    help="model override (default: TELCO_MARCO_MODEL or provider default)")
    sp.add_argument("--llm-samples", type=int, default=1,
                    help="validated LLM self-consistency samples for diagnosis")
    sp.add_argument("--ewac-policy", default=None,
                    help="optional calibrated EWAC policy JSON")
    sp.add_argument(
        "--diagnostic-triage-policy",
        default=None,
        help="policy JSON from calibrate-diagnostic-triage",
    )
    _add_rag_runtime_args(sp)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("llm-check", help="send one lightweight provider request")
    sp.add_argument("--llm-provider", choices=LLM_PROVIDER_CHOICES,
                    default=None,
                    help="LLM provider (default: TELCO_MARCO_LLM)")
    sp.add_argument("--llm-model", default=None,
                    help="model override (default: TELCO_MARCO_MODEL or provider default)")
    sp.set_defaults(func=cmd_llm_check)

    sp = sub.add_parser("evaluate", help="run TELCO-MARCO evaluation")
    sp.add_argument("--trials", type=int, default=20)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="",
                    help="noise model: none|environment|red_herring|kpi_jitter|"
                         "stale_alarm|dropped_alarm|duplicate_storm|clock_skew|"
                         "missing_root|missing_root_evidence|hard")
    _add_llm_args(sp)
    sp.add_argument("--ewac-policy", default=None,
                    help="optional calibrated EWAC policy JSON")
    _add_rag_runtime_args(sp)
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser(
        "evaluate-active",
        help="benchmark abstain + active telemetry acquisition recovery",
    )
    sp.add_argument("--trials", type=int, default=20)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=2)
    _add_llm_args(sp)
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
    _add_llm_args(sp)
    sp.set_defaults(func=cmd_evaluate_risk)

    sp = sub.add_parser(
        "risk-coverage",
        help="selective risk-coverage / AURC analysis at matched coverage "
             "from a benchmark artifact",
    )
    sp.add_argument(
        "--results",
        required=True,
        help="path to an evaluate-dataset JSON artifact with per-case predictions",
    )
    sp.add_argument(
        "--error",
        default="root",
        choices=["root", "root_and_fault", "unsafe"],
        help="error type for selective risk (default: root)",
    )
    sp.add_argument(
        "--focus-method",
        default="telco_marco",
        help="method whose accept-coverage anchors the matched-coverage row",
    )
    sp.add_argument("--output", default=None, help="optional JSON artifact path")
    sp.add_argument(
        "--eligibility-key",
        choices=("diagnosis_accepted", "diagnostic_triage_eligible"),
        default=None,
        help="focus-method eligibility gate (default: diagnostic triage eligibility)",
    )
    sp.set_defaults(func=cmd_risk_coverage)

    sp = sub.add_parser(
        "calibrate-diagnostic-triage",
        help="select a conclusive-triage threshold on a calibration split",
    )
    sp.add_argument("--results", required=True,
                    help="evaluate-dataset JSON containing calibration rows")
    sp.add_argument("--output", required=True,
                    help="write the frozen diagnostic triage policy JSON")
    sp.add_argument("--method", default="telco_marco")
    sp.add_argument("--target-risk", type=float, default=0.10)
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--max-uncertainty", type=float, default=0.35)
    sp.set_defaults(func=cmd_calibrate_diagnostic_triage)

    sp = sub.add_parser(
        "calibration",
        help="confidence calibration (ECE/MCE/Brier/reliability) from a "
             "benchmark artifact",
    )
    sp.add_argument(
        "--results",
        required=True,
        help="path to an evaluate-dataset JSON artifact with per-case predictions",
    )
    sp.add_argument(
        "--target",
        default="root",
        choices=["root", "root_and_fault", "exact_root_set"],
        help="correctness target for calibration (default: root)",
    )
    sp.add_argument("--bins", type=int, default=10, help="number of reliability bins")
    sp.add_argument(
        "--methods",
        default=None,
        help="comma-separated subset of methods (default: all in artifact)",
    )
    sp.add_argument("--output", default=None, help="optional JSON artifact path")
    sp.set_defaults(func=cmd_calibration)

    sp = sub.add_parser(
        "reranker-generalization",
        help="cross-dataset (train-suite -> test-suite) reranker transfer audit "
             "from a benchmark artifact",
    )
    sp.add_argument(
        "--results",
        required=True,
        help="path to an evaluate-dataset JSON artifact with per-case rankings",
    )
    sp.add_argument(
        "--transferable-only",
        action="store_true",
        help="use only source-agnostic features (rank_only, fault_rank) so "
             "cross-dataset transfer is structurally possible",
    )
    sp.add_argument("--output", default=None, help="optional JSON artifact path")
    sp.set_defaults(func=cmd_generalization)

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
    _add_llm_args(sp)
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
    _add_llm_args(sp)
    sp.set_defaults(func=cmd_evaluate_risk_bound)

    sp = sub.add_parser(
        "calibrate-ewac",
        help="learn constrained EWAC-U weights and a risk-bound threshold",
    )
    sp.add_argument("--cal-trials", dest="cal_trials", type=int, default=60)
    sp.add_argument("--test-trials", dest="test_trials", type=int, default=60)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety",
                    help="noise model or mixed_safety")
    sp.add_argument("--thresholds", default=None,
                    help="comma-separated score thresholds, e.g. 0.35,0.45,0.55")
    sp.add_argument("--target-risk", type=float, default=0.10)
    sp.add_argument("--alpha", type=float, default=0.05,
                    help="one-sided error probability for the risk bound")
    sp.add_argument("--bins", type=int, default=10,
                    help="reliability bins for post-hoc calibration")
    sp.add_argument("--output", default=None,
                    help="write the calibrated EWAC policy JSON")
    _add_llm_args(sp)
    sp.set_defaults(func=cmd_calibrate_ewac)

    sp = sub.add_parser(
        "evaluate-ewac-policy",
        help="evaluate a saved calibrated EWAC-U policy on held-out incidents",
    )
    sp.add_argument("--policy", required=True,
                    help="EWAC policy JSON from calibrate-ewac")
    sp.add_argument("--test-trials", dest="test_trials", type=int, default=60)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--noise", type=str, default="mixed_safety",
                    help="noise model or mixed_safety")
    sp.add_argument("--bins", type=int, default=10,
                    help="reliability bins for evaluation metrics")
    sp.add_argument("--output", default=None,
                    help="write the policy evaluation JSON")
    _add_llm_args(sp)
    sp.set_defaults(func=cmd_evaluate_ewac_policy)

    sp = sub.add_parser(
        "evaluate-concurrent",
        help="benchmark safe escalation under concurrent independent faults",
    )
    sp.add_argument("--trials", type=int, default=20)
    sp.add_argument("--seed", type=int, default=7)
    _add_llm_args(sp)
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
    sp.add_argument("--llm-provider", choices=LLM_PROVIDER_CHOICES,
                    default=None,
                    help="LLM provider (default: TELCO_MARCO_LLM)")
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
    _add_llm_args(sp)
    sp.set_defaults(func=cmd_evaluate_sota_ablation)

    sp = sub.add_parser(
        "export-demo-bundle",
        help="export copilot report and SOTA artifacts for defense",
    )
    sp.add_argument("--output-dir", required=True,
                    help="destination directory for the demo bundle")
    sp.add_argument("--scenario", type=int, default=8)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=2)
    sp.add_argument("--readiness-trials", type=int, default=3)
    sp.add_argument("--readiness-noise", default="")
    sp.add_argument("--ablation-trials", type=int, default=6)
    sp.add_argument("--ablation-noise", default="mixed_safety")
    sp.add_argument("--llm-provider", choices=LLM_PROVIDER_CHOICES,
                    default=None)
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
    sp.add_argument(
        "--llm-provider",
        choices=LLM_PROVIDER_CHOICES,
        default=None,
        help="backend for TELCO-MARCO",
    )
    sp.add_argument("--llm-model", default=None)
    sp.add_argument("--ewac-policy", default=None,
                    help="optional calibrated EWAC policy JSON")
    sp.add_argument(
        "--diagnostic-triage-policy",
        default=None,
        help="policy JSON from calibrate-diagnostic-triage",
    )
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
    sp.add_argument("--normal-window", type=int, default=300)
    sp.add_argument("--anomaly-window", type=int, default=300)
    sp.set_defaults(func=cmd_import_rcaeval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
