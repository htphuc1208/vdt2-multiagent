"""Cross-dataset generalization audit for the shortlist reranker.

The calibration-only shortlist reranker (and the fault-class corrector) learn
reliability statistics from a calibration split. A standard objection is that
such a corrector overfits the idiosyncrasies of one dataset family: if it is
trained and tested on cases drawn from the *same* RCAEval suite, an apparent
gain may not transfer.

This module measures transfer directly. It trains the reranker on the cases of
one RCAEval suite (e.g. RE1) and evaluates the reselected top-1 root accuracy on
the held-out cases of a *different* suite (e.g. RE3), comparing against
TELCO-MARCO's own top-1. A positive cross-suite lift is real generalization; a
gain that only appears in-suite but vanishes (or reverses) cross-suite is
overfitting, and is reported as such.

It operates on the per-case rows of a benchmark artifact (offline) and reuses
the production reranker fitting/selection code so the audited policy is the same
one the method would deploy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from telco_marco.benchmark import (
    PROFILE_RERANKER_FEATURES,
    _fit_profile_reranker,
)


def _suite_of(source: str) -> str:
    parts = source.split("-")
    if len(parts) >= 3 and parts[0] == "RCAEval" and parts[1] in {"RE1", "RE2", "RE3"}:
        return parts[1]
    return source


def _group_cases_by_suite(cases: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for case in cases:
        groups.setdefault(_suite_of(str(case["source"])), []).append(case)
    return groups


def _top1_accuracy(
    cases: Sequence[Mapping[str, Any]],
    method: str = "telco_marco",
) -> float:
    if not cases:
        return 0.0
    hits = 0
    for case in cases:
        truth = set(case["truth"]["roots"])
        root = case["predictions"].get(method, {}).get("root", "")
        hits += int(root in truth)
    return hits / len(cases)


def _reranked_accuracy(
    policy,
    cases: Sequence[Mapping[str, Any]],
) -> float:
    if not cases:
        return 0.0
    hits = 0
    for case in cases:
        truth = set(case["truth"]["roots"])
        selection = policy.select(case)
        hits += int(str(selection.candidate.get("root", "")) in truth)
    return hits / len(cases)


def _transfer_diagnostics(policy, cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """How often the reranker found a supported calibration bucket on a split."""
    selected_by: Dict[str, int] = {}
    for case in cases:
        selection = policy.select(case)
        selected_by[selection.selected_by] = (
            selected_by.get(selection.selected_by, 0) + 1
        )
    total = sum(selected_by.values()) or 1
    fallback = selected_by.get("rank_fallback", 0) + selected_by.get(
        "telco_fallback", 0
    )
    return {
        "selected_by_counts": selected_by,
        "fallback_rate": round(fallback / total, 4),
    }


def cross_suite_matrix(
    cases: Sequence[Mapping[str, Any]],
    feature_order: Sequence[str] = PROFILE_RERANKER_FEATURES,
    top_k: int = 3,
    min_support: int = 2,
    scoring_mode: str = "sum_logodds",
) -> Dict[str, Any]:
    """Train on each suite, test on every suite; report top-1 accuracy + lift."""
    groups = _group_cases_by_suite(cases)
    suites = sorted(groups)

    baseline = {s: _top1_accuracy(groups[s]) for s in suites}

    matrix: Dict[str, Dict[str, Any]] = {}
    for train_suite in suites:
        policy = _fit_profile_reranker(
            groups[train_suite],
            top_k=top_k,
            min_support=min_support,
            feature_order=feature_order,
            scoring_mode=scoring_mode,
        )
        row: Dict[str, Any] = {}
        for test_suite in suites:
            acc = _reranked_accuracy(policy, groups[test_suite])
            diag = _transfer_diagnostics(policy, groups[test_suite])
            row[test_suite] = {
                "reranked_top1": round(acc, 4),
                "reference_top1": round(baseline[test_suite], 4),
                "lift": round(acc - baseline[test_suite], 4),
                "in_suite": train_suite == test_suite,
                "fallback_rate": diag["fallback_rate"],
                "n": len(groups[test_suite]),
            }
        matrix[train_suite] = row

    # Summary: average in-suite vs cross-suite lift across all pairs.
    in_suite_lifts = [
        matrix[s][s]["lift"] for s in suites if matrix[s][s]["n"] > 0
    ]
    cross_lifts = [
        matrix[a][b]["lift"]
        for a in suites for b in suites
        if a != b and matrix[a][b]["n"] > 0
    ]

    def _mean(values: List[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "suites": suites,
        "reference_top1": {s: round(baseline[s], 4) for s in suites},
        "matrix": matrix,
        "mean_in_suite_lift": _mean(in_suite_lifts),
        "mean_cross_suite_lift": _mean(cross_lifts),
        "feature_order": list(feature_order),
        "scoring_mode": scoring_mode,
        "top_k": top_k,
        "min_support": min_support,
    }


def analyze_artifact(
    artifact: Mapping[str, Any],
    feature_order: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    cases = artifact.get("cases", [])
    if not cases:
        raise ValueError(
            "artifact has no per-case 'cases'; re-run evaluate-dataset to "
            "produce per-case predictions with rankings"
        )
    return cross_suite_matrix(
        cases,
        feature_order=feature_order or PROFILE_RERANKER_FEATURES,
        **kwargs,
    )


def run_generalization_analysis(
    results_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    transferable_only: bool = False,
) -> Dict[str, Any]:
    artifact = json.loads(Path(results_path).read_text(encoding="utf-8"))
    feature_order = (
        ("rank_only", "fault_rank") if transferable_only
        else PROFILE_RERANKER_FEATURES
    )
    analysis = analyze_artifact(artifact, feature_order=feature_order)
    report = {
        "source_artifact": str(Path(results_path).resolve()),
        "dataset_sha256": artifact.get("dataset", {}).get("sha256", ""),
        "transferable_only": transferable_only,
        "analysis": analysis,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    suites = analysis["suites"]
    print(
        "\nCross-dataset reranker generalization · features="
        f"{'transferable-only' if transferable_only else 'all'}\n"
    )
    print("Top-1 root accuracy after reranking (train suite -> test suite).")
    print("Positive cross-suite lift = real transfer; in-suite-only gain = overfit.\n")
    header = f"{'train\\test':<12}" + "".join(f"{s:>12}" for s in suites)
    print(header)
    print("-" * len(header))
    for train_suite in suites:
        cells = ""
        for test_suite in suites:
            cell = analysis["matrix"][train_suite][test_suite]
            tag = "*" if cell["in_suite"] else " "
            cells += f"{cell['reranked_top1']*100:>10.1f}{tag} "
        print(f"{train_suite:<12}{cells}")
    print()
    print(f"reference top-1 (no rerank): " + ", ".join(
        f"{s}={analysis['reference_top1'][s]*100:.1f}%" for s in suites
    ))
    print(f"mean in-suite lift   : {analysis['mean_in_suite_lift']*100:+.2f} pp")
    print(f"mean cross-suite lift: {analysis['mean_cross_suite_lift']*100:+.2f} pp")
    print("(* = in-suite cell, i.e. train and test on the same suite)\n")
    if output_path is not None:
        print(f"Artifact: {Path(output_path).resolve()}\n")
    return report
