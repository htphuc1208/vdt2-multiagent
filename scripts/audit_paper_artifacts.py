#!/usr/bin/env python3
"""Audit that paper-facing benchmark numbers are backed by JSON artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable


METHOD_LABELS = {
    "telco_marco": "TELCO-MARCO",
    "rcaeval_baro": "Official RCAEval BARO",
    "pc_causal": "PC-causal",
    "multi_source_baro": "Multi-source BARO proxy",
    "rcd_or_pc": "RCD-or-PC proxy",
    "torai": "TORAI proxy",
}


def _percent(value: float) -> str:
    return f"{value * 100:.1f}"


def _money(value: float) -> str:
    return f"{value:.6f}"


def _doc_text(paths: Iterable[Path]) -> str:
    chunks = []
    for path in paths:
        chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default="artifacts/rcaeval-official-baro-test-results.json",
    )
    parser.add_argument(
        "--manifest",
        default="artifacts/rcaeval-official-baro/manifest.json",
    )
    parser.add_argument(
        "--docs",
        nargs="*",
        default=[
            "docs/TELCO_MARCO_PAPER.tex",
            "docs/BENCHMARK_PROTOCOL.md",
            "README.md",
        ],
    )
    parser.add_argument(
        "--pending",
        nargs="*",
        default=[
            "artifacts/telco-case-study.pending.json",
        ],
    )
    parser.add_argument(
        "--llm-matrix",
        default="artifacts/llm-matrix.json",
    )
    args = parser.parse_args()

    result_path = Path(args.results)
    manifest_path = Path(args.manifest)
    llm_matrix_path = Path(args.llm_matrix)
    doc_paths = [Path(path) for path in args.docs]
    pending_paths = [Path(path) for path in args.pending]

    failures = []
    for path in [result_path, manifest_path, llm_matrix_path, *doc_paths, *pending_paths]:
        if not path.exists():
            failures.append(f"missing file: {path}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1

    results = json.loads(result_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    llm_matrix = json.loads(llm_matrix_path.read_text(encoding="utf-8"))
    docs = _doc_text(doc_paths)

    if manifest.get("case_count") != 468:
        failures.append("official BARO manifest case_count is not 468")
    if manifest.get("failures") or manifest.get("method_failures"):
        failures.append("official BARO manifest contains failures")

    dataset = results.get("dataset", {})
    sha = dataset.get("sha256")
    if dataset.get("case_count") != 468:
        failures.append("result artifact dataset.case_count is not 468")
    if sha not in docs:
        failures.append("dataset SHA is not cited in audited docs")

    metrics = results.get("metrics", {})
    for method, label in METHOD_LABELS.items():
        row = metrics.get(method)
        if not row:
            failures.append(f"missing metrics for {method}")
            continue
        if label not in docs:
            failures.append(f"method label not found in docs: {label}")
        expected_values = [
            _percent(row["diagnostic_root_accuracy"]),
            _percent(row["fault_class_accuracy"]),
            _percent(row["root_and_fault_accuracy"]),
            _percent(row["automation_coverage"]),
            _percent(row["unsafe_acceptance_rate"]),
        ]
        for value in expected_values:
            if value not in docs:
                failures.append(f"{method} value {value}% not found in audited docs")

    llm_protocol = llm_matrix.get("protocol", {})
    if llm_protocol.get("status") != "complete":
        failures.append("LLM matrix artifact is not complete")
    if llm_protocol.get("case_limit") != 30:
        failures.append("LLM matrix case_limit is not 30")
    if "diagnosis_gvl_single_iteration_no_debate_action_brief" not in docs:
        failures.append("LLM matrix runtime scope is not cited in audited docs")
    if str(llm_matrix_path) not in docs:
        failures.append(f"LLM matrix artifact path not cited in audited docs: {llm_matrix_path}")
    llm_dataset = llm_matrix.get("dataset", {})
    if llm_dataset.get("sha256") != sha:
        failures.append("LLM matrix dataset SHA does not match RCAEval benchmark SHA")
    if llm_dataset.get("case_count") != 30:
        failures.append("LLM matrix dataset.case_count is not 30")

    required_llm = {
        "openai:gpt-4o-mini": "GPT-4o-mini",
        "deepseek:deepseek-v4-pro": "DeepSeek",
    }
    provider_rows = llm_matrix.get("providers", {})
    for provider_key, label in required_llm.items():
        row = provider_rows.get(provider_key)
        if not row:
            failures.append(f"missing LLM matrix provider: {provider_key}")
            continue
        if label not in docs:
            failures.append(f"LLM provider label not found in docs: {label}")
        if row.get("n") != 30:
            failures.append(f"{provider_key} n is not 30")
        if row.get("completed_cases") != 30:
            failures.append(f"{provider_key} completed_cases is not 30")
        if row.get("case_errors") != 0:
            failures.append(f"{provider_key} has case_errors")
        if int(row.get("calls", 0)) <= 0:
            failures.append(f"{provider_key} has no metered calls")
        expected_values = [
            _percent(row["diagnostic_root_accuracy"]),
            _percent(row["fault_class_accuracy"]),
            _percent(row["root_and_fault_accuracy"]),
            _percent(row["automation_coverage"]),
            _percent(row["unsafe_acceptance_rate"]),
            _percent(row["gvl_rejection_rate"]),
            _percent(row["guardrail_rejection_rate"]),
            _money(row["estimated_cost_per_incident_usd"]),
        ]
        for value in expected_values:
            if value not in docs:
                failures.append(
                    f"{provider_key} LLM value {value} not found in audited docs"
                )

    for path in pending_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        status = str(payload.get("status", ""))
        if not status.startswith("blocked_by_"):
            failures.append(f"pending artifact has unexpected status: {path}")
        if str(path) not in docs:
            failures.append(f"pending artifact path not cited in audited docs: {path}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("Paper artifact audit: OK")
    print(f"dataset_sha256={sha}")
    print(f"official_baro_cases={manifest['case_count']}")
    print(f"llm_matrix={llm_matrix_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
