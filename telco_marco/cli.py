"""TELCO-MARCO command-line interface.

  python3 -m telco_marco.cli run        [--scenario N] [--seed S]
  python3 -m telco_marco.cli list
  python3 -m telco_marco.cli evaluate   [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-active [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-risk [--trials T] [--seed S]
  python3 -m telco_marco.cli evaluate-risk-control [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli evaluate-risk-bound [--cal-trials C] [--test-trials T]
  python3 -m telco_marco.cli evaluate-concurrent [--trials T] [--seed S]
  python3 -m telco_marco.cli benchmark-export --output FILE
  python3 -m telco_marco.cli evaluate-dataset --dataset FILE [--output FILE]
  python3 -m telco_marco.cli evaluate-calibrated-arbiter --dataset FILE --predictions FILE
  python3 -m telco_marco.cli import-rcaeval --source DIR --output FILE --baro-predictions FILE
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from telco_marco.benchmark import (BenchmarkCase, BenchmarkDataError,
                                   build_synthetic_benchmark_cases,
                                   run_calibrated_metric_arbiter,
                                   run_dataset_benchmark,
                                   write_benchmark_jsonl)
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.core.report import render_report
from telco_marco.data.adapters import DictAdapter, IncidentPayloadError
from telco_marco.data.generator import SCENARIO_LIBRARY, build_scenario
from telco_marco.data.rcaeval import (baro_prediction_records,
                                      load_re1_dataset)
from telco_marco.evaluation import (run_active_acquisition_evaluation,
                                    run_concurrent_fault_evaluation,
                                    run_direct_llm_evaluation, run_evaluation,
                                    run_risk_controlled_evaluation,
                                    run_selective_risk_evaluation,
                                    run_statistical_risk_bound_evaluation)
from telco_marco.llm.backend import (LLMConfigurationError, MockLLM,
                                     LLMRequestError, get_backend)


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
            include_direct_llm=args.include_direct_llm,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            confidence=args.confidence,
            prediction_paths=args.predictions,
        )
    except (BenchmarkDataError, ValueError) as exc:
        raise SystemExit(f"Benchmark error: {exc}") from exc
    except LLMRequestError as exc:
        raise SystemExit(f"LLM request failed: {_safe_error(exc)}") from exc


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
        public_cases = load_re1_dataset(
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
        prediction_output = Path(args.baro_predictions)
        prediction_output.parent.mkdir(parents=True, exist_ok=True)
        prediction_output.write_text(
            "\n".join(
                json.dumps(record, sort_keys=True)
                for record in baro_prediction_records(public_cases)
            ) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot import RCAEval: {exc}") from exc
    split_counts = {
        name: sum(case.split == name for case in public_cases)
        for name in ("calibration", "test")
    }
    print(f"RCAEval benchmark written to {dataset_output.resolve()}")
    print(f"BARO predictions written to {prediction_output.resolve()}")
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
        help="convert public RCAEval RE1 metric datasets into canonical benchmark JSONL",
    )
    sp.add_argument(
        "--source",
        required=True,
        help="directory containing RE1-OB/RE1-SS/RE1-TT or their parent",
    )
    sp.add_argument(
        "--systems",
        default=None,
        help="comma-separated systems to import, e.g. RE1-OB or "
             "RE1-OB,RE1-SS,RE1-TT; default: infer from source",
    )
    sp.add_argument("--output", required=True,
                    help="destination canonical benchmark JSONL")
    sp.add_argument(
        "--baro-predictions",
        required=True,
        help="destination JSONL for case-aligned public BARO baseline",
    )
    sp.add_argument("--normal-window", type=int, default=300)
    sp.add_argument("--anomaly-window", type=int, default=300)
    sp.set_defaults(func=cmd_import_rcaeval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
