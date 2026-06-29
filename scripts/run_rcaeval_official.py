#!/usr/bin/env python3
"""Run case-aligned RCAEval reference baselines on a canonical benchmark."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


GRAPH_METHODS = {"pc_pagerank", "pc_randomwalk", "circa"}
SUPPORTED_METHODS = {"baro", *GRAPH_METHODS}


def _reference_modules(source: str):
    source_path = str(Path(source).resolve())
    if source_path not in sys.path:
        sys.path.insert(0, source_path)

    # Loading RCAEval.e2e/__init__.py imports every optional method. A minimal
    # package shell lets this bridge load only the explicitly requested,
    # unmodified reference modules and their declared dependencies.
    package = types.ModuleType("RCAEval.e2e")
    package.__path__ = [str(Path(source_path) / "RCAEval" / "e2e")]
    package.rca = lambda function: function
    sys.modules["RCAEval.e2e"] = package

    from RCAEval.e2e.baro import baro
    from RCAEval.graph_construction.pc import pc_default
    from RCAEval.graph_heads.random_walk import random_walk
    from RCAEval.graph_heads.rht import rht
    from RCAEval.io.time_series import preprocess

    return baro, pc_default, random_walk, rht, preprocess


def _load_window(case_path: Path, length_minutes: int):
    import numpy as np
    import pandas as pd

    candidates = (
        case_path / "simple_metrics.csv",
        case_path / "simple_data.csv",
        case_path / "data.csv",
    )
    metric_path = next((path for path in candidates if path.is_file()), None)
    if metric_path is None:
        raise FileNotFoundError(f"no normalized metric input in {case_path}")
    data = pd.read_csv(metric_path)
    if "time" in data.columns:
        data = data[["time", *[column for column in data.columns if not column.startswith("time")]]]
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    inject_time = int((case_path / "inject_time.txt").read_text().strip())
    points = length_minutes * 60 // 2
    normal = data[data["time"] < inject_time].tail(points)
    anomalous = data[data["time"] >= inject_time].head(points)
    data = pd.concat([normal, anomalous], ignore_index=True)
    data = data.rename(columns={
        column: column.replace("_latency-90", "_latency")
        for column in data.columns
        if column.endswith("_latency-90")
    })
    return data, inject_time


def _pc_pagerank(adj, node_names: Sequence[str]) -> List[str]:
    import networkx as nx
    import numpy as np
    from sknetwork.ranking import PageRank

    graph = nx.DiGraph()
    for left in range(len(adj)):
        for right in range(len(adj)):
            if adj[left, right] == -1:
                graph.add_edge(left, right)
            if adj[left, right] == 1:
                graph.add_edge(right, left)
    nodes = sorted(graph.nodes())
    if not nodes:
        return list(node_names)
    matrix = np.asarray(nx.to_numpy_matrix(graph, nodelist=nodes))
    pagerank = PageRank()
    if hasattr(pagerank, "fit_transform"):
        scores = pagerank.fit_transform(matrix.T)
    else:
        scores = pagerank.fit_predict(matrix.T)
    ranked = sorted(
        zip((node_names[index] for index in nodes), scores),
        key=lambda item: item[1],
        reverse=True,
    )
    return [name for name, _score in ranked]


def _prediction_from_ranks(case_id: str, method: str, ranks: Iterable, latency_ms: float):
    from telco_marco.data.rcaeval import split_metric_name

    root = ""
    fault = "unknown_fault"
    for candidate in ranks or []:
        metric = str(candidate[0] if isinstance(candidate, (list, tuple)) else candidate)
        service, family = split_metric_name(metric)
        if not service and "_" in metric:
            service, family = metric.split("_", 1)
        if not service:
            continue
        root = service.replace("-db", "")
        fault = family or "unknown_fault"
        break
    return {
        "case_id": case_id,
        "method": f"rcaeval_{method}",
        "root": root or "UNKNOWN",
        "roots": [root] if root else [],
        "fault_class": fault,
        "accepted": bool(root),
        "confidence": 0.0,
        "latency_ms": latency_ms,
    }


def _failed_prediction(case_id: str, method: str, latency_ms: float, error: BaseException):
    return {
        "case_id": case_id,
        "method": f"rcaeval_{method}",
        "root": "UNKNOWN",
        "roots": [],
        "fault_class": "unknown_fault",
        "accepted": False,
        "confidence": 0.0,
        "latency_ms": latency_ms,
        "status": "algorithm_failed",
        "error": repr(error),
    }


def _run_case(job: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    source = str(job["rcaeval_source"])
    methods = list(job["methods"])
    dataset_name = str(job["system"]).lower()
    case_path = Path(str(job["case_path"]))
    data, inject_time = _load_window(case_path, int(job["length_minutes"]))
    baro, pc_default, random_walk, rht, preprocess = _reference_modules(source)
    output: Dict[str, Dict[str, object]] = {}

    if "baro" in methods:
        started = time.perf_counter()
        try:
            ranks = baro(
                data.copy(),
                inject_time,
                dataset=dataset_name,
                dk_select_useful=False,
            )["ranks"]
            output["baro"] = _prediction_from_ranks(
                str(job["case_id"]),
                "baro",
                ranks,
                (time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:
            output["baro"] = _failed_prediction(
                str(job["case_id"]),
                "baro",
                (time.perf_counter() - started) * 1000.0,
                exc,
            )

    graph_methods = GRAPH_METHODS.intersection(methods)
    if graph_methods:
        started = time.perf_counter()
        try:
            metric_data = preprocess(
                data.copy(),
                dataset=dataset_name,
                dk_select_useful=False,
            )
            node_names = metric_data.columns.to_list()
            adj = pc_default(metric_data, show_progress=False)
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            for method in graph_methods:
                output[method] = _failed_prediction(
                    str(job["case_id"]),
                    method,
                    latency_ms,
                    exc,
                )
            return output
        graph_latency_ms = (time.perf_counter() - started) * 1000.0

        if "pc_pagerank" in graph_methods:
            rank_started = time.perf_counter()
            try:
                ranks = _pc_pagerank(adj, node_names)
                output["pc_pagerank"] = _prediction_from_ranks(
                    str(job["case_id"]),
                    "pc_pagerank",
                    ranks,
                    graph_latency_ms + (time.perf_counter() - rank_started) * 1000.0,
                )
            except Exception as exc:
                output["pc_pagerank"] = _failed_prediction(
                    str(job["case_id"]),
                    "pc_pagerank",
                    graph_latency_ms + (time.perf_counter() - rank_started) * 1000.0,
                    exc,
                )
        if "pc_randomwalk" in graph_methods:
            rank_started = time.perf_counter()
            try:
                ranks = [
                    name for name, _score in random_walk(
                        adj,
                        node_names,
                        num_loop=len(node_names),
                    )
                ]
                output["pc_randomwalk"] = _prediction_from_ranks(
                    str(job["case_id"]),
                    "pc_randomwalk",
                    ranks,
                    graph_latency_ms + (time.perf_counter() - rank_started) * 1000.0,
                )
            except Exception as exc:
                output["pc_randomwalk"] = _failed_prediction(
                    str(job["case_id"]),
                    "pc_randomwalk",
                    graph_latency_ms + (time.perf_counter() - rank_started) * 1000.0,
                    exc,
                )
        if "circa" in graph_methods:
            rank_started = time.perf_counter()
            try:
                circa_data = metric_data.copy()
                circa_data["time"] = data["time"].to_numpy()
                ranks = [name for name, _score in rht(adj, inject_time, circa_data)]
                output["circa"] = _prediction_from_ranks(
                    str(job["case_id"]),
                    "circa",
                    ranks,
                    graph_latency_ms + (time.perf_counter() - rank_started) * 1000.0,
                )
            except Exception as exc:
                output["circa"] = _failed_prediction(
                    str(job["case_id"]),
                    "circa",
                    graph_latency_ms + (time.perf_counter() - rank_started) * 1000.0,
                    exc,
                )
    return output


def _git_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rcaeval-source", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", default="baro,pc_pagerank,pc_randomwalk,circa")
    parser.add_argument("--length", type=int, default=20)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--case-offset", type=int, default=0)
    parser.add_argument("--case-limit", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    unknown = set(methods) - SUPPORTED_METHODS
    if unknown:
        parser.error("unsupported methods: " + ", ".join(sorted(unknown)))

    from telco_marco.benchmark import load_benchmark_jsonl

    dataset = load_benchmark_jsonl(
        args.benchmark,
        split=None if args.split == "all" else args.split,
    )
    if args.case_offset < 0:
        parser.error("--case-offset must be non-negative")
    candidates = dataset.cases[args.case_offset:]
    selected = candidates[:args.case_limit] if args.case_limit else candidates
    root = Path(args.dataset_root)
    jobs = []
    for case in selected:
        system = case.source.removeprefix("RCAEval-")
        prefix = f"RCAEval-{system}-"
        case_name = case.case_id.removeprefix(prefix)
        fault_dir, instance = case_name.rsplit("-", 1)
        case_path = root / system / fault_dir / instance
        if not any(
            (case_path / filename).is_file()
            for filename in ("simple_metrics.csv", "simple_data.csv", "data.csv")
        ):
            raise SystemExit(f"normalized RCAEval case not found: {case_path}")
        jobs.append({
            "case_id": case.case_id,
            "system": system,
            "case_path": str(case_path.resolve()),
            "methods": methods,
            "length_minutes": args.length,
            "rcaeval_source": str(Path(args.rcaeval_source).resolve()),
        })

    started = time.perf_counter()
    predictions = {method: [] for method in methods}
    failures = []
    method_failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_run_case, job): job for job in jobs}
        completed = 0
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                for method in methods:
                    prediction = result[method]
                    predictions[method].append(prediction)
                    if prediction.get("status") == "algorithm_failed":
                        method_failures.append({
                            "case_id": prediction["case_id"],
                            "method": prediction["method"],
                            "error": prediction.get("error", ""),
                        })
            except Exception as exc:
                failure = {
                    "case_id": job["case_id"],
                    "error": repr(exc),
                    "traceback": "".join(
                        traceback.format_exception(type(exc), exc, exc.__traceback__)
                    ),
                }
                failures.append(failure)
                print(
                    f"failure case={job['case_id']} error={failure['error']}",
                    flush=True,
                )
            completed += 1
            if completed % 25 == 0 or completed == len(jobs):
                print(f"completed={completed}/{len(jobs)} failures={len(failures)}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    case_order = {job["case_id"]: index for index, job in enumerate(jobs)}
    if not failures:
        for method, records in predictions.items():
            records.sort(key=lambda row: case_order[row["case_id"]])
            path = output_dir / f"rcaeval_{method}.jsonl"
            path.write_text(
                "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n",
                encoding="utf-8",
            )

    manifest = {
        "rcaeval_source": str(Path(args.rcaeval_source).resolve()),
        "rcaeval_commit": _git_commit(Path(args.rcaeval_source)),
        "benchmark_sha256": dataset.sha256,
        "split": args.split,
        "case_count": len(jobs),
        "case_offset": args.case_offset,
        "methods": methods,
        "length_minutes": args.length,
        "workers": args.workers,
        "shared_pc_graph": bool(GRAPH_METHODS.intersection(methods)),
        "elapsed_seconds": time.perf_counter() - started,
        "failures": failures,
        "method_failures": method_failures,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    if failures:
        print(f"failed={len(failures)}; prediction files were not published", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
