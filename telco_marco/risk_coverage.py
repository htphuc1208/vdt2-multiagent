"""Selective risk-coverage analysis (AURC) for RCA methods.

Motivation
----------
Reporting a single operating point (e.g. "0.9% unsafe at 3.6% coverage") cannot
establish that a selective policy is good: a method that abstains on almost
everything trivially has near-zero accepted error. The scientifically correct
question is comparative and curve-based:

    *At the same coverage, which method has lower selective risk?*

This module computes, for every method, the selective risk-coverage curve and
its area under the curve (AURC), then reports risk at matched coverage points.
It consumes the per-case rows already written by the dataset benchmark
(``cases[].predictions[method]``), so it is fully offline and reuses the exact
label-isolated predictions.

Each case carries a per-method ``confidence``. Cases are ranked by confidence
descending; at coverage ``c`` the top ``c`` fraction is "accepted" and selective
risk is the error rate among them. ``error`` defaults to root-cause error
(``not root_correct``); ``unsafe`` uses ``unsafe_accept`` (accepted-and-wrong on
the exact root set), which is the operationally relevant conclusive-triage risk.

A method whose confidence is constant (e.g. published BARO predictions exported
with ``confidence=0``) cannot reorder its cases, so its curve is flat at the
full-coverage error rate: it has *no* selective ability without an added score.
That is reported honestly rather than hidden.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union


def _case_error(prediction: Mapping[str, Any], error_key: str) -> int:
    if error_key == "unsafe":
        # A conclusive-triage error: accepted-and-wrong on the exact
        # root set. We evaluate the *selective* question, so treat acceptance as
        # "selected by the confidence gate", not the method's own accept flag.
        return int(not bool(prediction.get("exact_root_set_correct")))
    if error_key == "root_and_fault":
        return int(not bool(prediction.get("root_and_fault_correct")))
    # default: root-cause error
    return int(not bool(prediction.get("root_correct")))


def _is_eligible(
    prediction: Mapping[str, Any],
    eligibility_key: Optional[str],
) -> bool:
    if eligibility_key is None:
        return True
    return bool(prediction.get(eligibility_key, False))


def _expected_prefix_risks(
    scored: Sequence[tuple[float, int]],
) -> List[float]:
    """Tie-aware expected risk for every ranked prefix.

    Stable sorting makes the result depend on dataset order whenever several
    cases share a confidence value.  Within a tie block, the expected number of
    errors in a partial prefix is the sampled fraction of that block's errors.
    """
    groups: List[tuple[float, List[int]]] = []
    for confidence, error in sorted(scored, key=lambda pair: pair[0], reverse=True):
        if groups and abs(groups[-1][0] - confidence) <= 1e-12:
            groups[-1][1].append(error)
        else:
            groups.append((confidence, [error]))

    risks: List[float] = []
    prior_count = 0
    prior_errors = 0.0
    for _confidence, errors in groups:
        group_count = len(errors)
        group_errors = float(sum(errors))
        for taken in range(1, group_count + 1):
            expected_errors = (
                prior_errors + group_errors * (taken / group_count)
            )
            risks.append(expected_errors / (prior_count + taken))
        prior_count += group_count
        prior_errors += group_errors
    return risks


def risk_coverage_curve(
    rows: Sequence[Mapping[str, Any]],
    error_key: str = "root",
    grid: int = 100,
    eligibility_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Risk-coverage curve + AURC for one method.

    ``rows`` is a list of per-case prediction dicts (already scored). Returns a
    coverage grid, selective risk at each coverage, AURC, and the full-coverage
    risk for reference.
    """
    n = len(rows)
    if n == 0:
        return {"n": 0, "aurc": 0.0, "coverage": [], "risk": [],
                "full_coverage_risk": 0.0, "constant_confidence": True,
                "eligible": 0, "max_coverage": 0.0, "aurc_area": 0.0}

    scored = [
        (float(row.get("confidence", 0.0)), _case_error(row, error_key))
        for row in rows if _is_eligible(row, eligibility_key)
    ]
    eligible = len(scored)
    if eligible == 0:
        return {
            "n": n,
            "eligible": 0,
            "max_coverage": 0.0,
            "aurc": 0.0,
            "aurc_area": 0.0,
            "coverage": [],
            "risk": [],
            "full_coverage_risk": 0.0,
            "constant_confidence": True,
        }
    confidences = [c for c, _ in scored]
    constant_confidence = len(set(round(c, 6) for c in confidences)) <= 1

    base_error_rate = sum(err for _, err in scored) / eligible

    if constant_confidence:
        # A constant confidence cannot reorder cases, so the gate selects a
        # random subset at every coverage. In expectation the selective risk is
        # the base error rate at all coverages: there is no selective ability.
        # We report this flat curve rather than letting arbitrary dataset order
        # manufacture a spurious low-coverage advantage.
        risk_at_k = [base_error_rate] * eligible
        aurc = base_error_rate
        full_coverage_risk = base_error_rate
    else:
        risk_at_k = _expected_prefix_risks(scored)

        # AURC: mean selective risk over all coverage levels (Geifman & El-Yaniv).
        aurc = sum(risk_at_k) / eligible
        full_coverage_risk = risk_at_k[-1]

    max_coverage = eligible / n
    # Down-sample only over coverages attainable without relaxing hard gates.
    coverage_grid: List[float] = []
    risk_grid: List[float] = []
    grid_points = min(grid, eligible)
    for g in range(1, grid_points + 1):
        k = max(1, min(eligible, round(g * eligible / grid_points)))
        c = k / n
        coverage_grid.append(round(c, 6))
        risk_grid.append(round(risk_at_k[k - 1], 6))

    return {
        "n": n,
        "eligible": eligible,
        "max_coverage": round(max_coverage, 6),
        "aurc": round(aurc, 6),
        "aurc_area": round(sum(risk_at_k) / n, 6),
        "full_coverage_risk": round(full_coverage_risk, 6),
        "constant_confidence": constant_confidence,
        "coverage": coverage_grid,
        "risk": risk_grid,
    }


def risk_at_coverage(
    rows: Sequence[Mapping[str, Any]],
    coverage: float,
    error_key: str = "root",
    eligibility_key: Optional[str] = None,
) -> Optional[float]:
    """Selective risk when the top-``coverage`` fraction (by confidence) is accepted."""
    n = len(rows)
    if n == 0 or coverage <= 0.0:
        return None
    scored = [
        (float(row.get("confidence", 0.0)), _case_error(row, error_key))
        for row in rows if _is_eligible(row, eligibility_key)
    ]
    eligible = len(scored)
    if eligible == 0 or coverage > (eligible / n) + 1e-12:
        return None
    base_error_rate = sum(err for _, err in scored) / eligible
    # Constant confidence => no selective ability; expected selective risk at
    # any coverage is the base error rate. Do not let dataset order fabricate a
    # low-coverage advantage.
    if len(set(round(c, 6) for c, _ in scored)) <= 1:
        return round(base_error_rate, 6)
    k = max(1, min(eligible, round(coverage * n)))
    risks = _expected_prefix_risks(scored)
    return round(risks[k - 1], 6)


def analyze_artifact(
    artifact: Mapping[str, Any],
    error_key: str = "root",
    matched_coverages: Sequence[float] = (0.10, 0.20, 0.50, 0.80, 1.00),
    focus_method: str = "telco_marco",
    eligibility_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute risk-coverage curves, AURC and matched-coverage risk per method."""
    cases = artifact.get("cases", [])
    if not cases:
        raise ValueError(
            "artifact has no per-case 'cases'; re-run evaluate-dataset to "
            "produce per-case predictions"
        )
    method_names = list(cases[0]["predictions"].keys())
    per_method: Dict[str, List[Mapping[str, Any]]] = {
        name: [case["predictions"][name] for case in cases]
        for name in method_names
    }

    eligibility_keys = {
        name: (
            eligibility_key
            if name == focus_method and eligibility_key is not None
            else "diagnostic_triage_eligible"
            if name == focus_method and any(
                "diagnostic_triage_eligible" in row for row in rows
            )
            else "diagnosis_accepted"
            if name == focus_method and any(
                "diagnosis_accepted" in row for row in rows
            )
            else "selection_eligible"
            if name == focus_method and any(
                "selection_eligible" in row for row in rows
            )
            else "accepted"
            if name == focus_method
            else None
        )
        for name, rows in per_method.items()
    }
    curves = {
        name: risk_coverage_curve(
            rows,
            error_key=error_key,
            eligibility_key=eligibility_keys[name],
        )
        for name, rows in per_method.items()
    }

    # The coverage the focus method actually accepts at, for a like-for-like
    # comparison against every baseline forced to that same coverage.
    focus_rows = per_method.get(focus_method, [])
    focus_accept_coverage = (
        sum(bool(r.get("diagnosis_accepted", r.get("accepted"))) for r in focus_rows)
        / len(focus_rows)
        if focus_rows else 0.0
    )
    coverage_points = sorted(set(
        list(matched_coverages)
        + ([round(focus_accept_coverage, 4)] if focus_accept_coverage else [])
    ))

    matched = {
        name: {
            f"{c:.2f}": risk_at_coverage(rows, c, error_key=error_key)
            if eligibility_keys[name] is None
            else risk_at_coverage(
                rows,
                c,
                error_key=error_key,
                eligibility_key=eligibility_keys[name],
            )
            for c in coverage_points
        }
        for name, rows in per_method.items()
    }

    return {
        "error_key": error_key,
        "focus_method": focus_method,
        "focus_accept_coverage": round(focus_accept_coverage, 4),
        "eligibility_key": eligibility_keys,
        "max_policy_coverage": {
            name: curves[name]["max_coverage"] for name in method_names
        },
        "coverage_points": coverage_points,
        "aurc": {name: curves[name]["aurc"] for name in method_names},
        "constant_confidence": {
            name: curves[name]["constant_confidence"] for name in method_names
        },
        "full_coverage_risk": {
            name: curves[name]["full_coverage_risk"] for name in method_names
        },
        "risk_at_matched_coverage": matched,
        "curves": curves,
    }


def run_risk_coverage_analysis(
    results_path: Union[str, Path],
    error_key: str = "root",
    output_path: Optional[Union[str, Path]] = None,
    focus_method: str = "telco_marco",
    eligibility_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Load a benchmark artifact, compute AURC/matched-coverage risk, print a table."""
    artifact = json.loads(Path(results_path).read_text(encoding="utf-8"))
    analysis = analyze_artifact(
        artifact,
        error_key=error_key,
        focus_method=focus_method,
        eligibility_key=eligibility_key,
    )
    dataset_sha = artifact.get("dataset", {}).get("sha256", "")
    report = {
        "source_artifact": str(Path(results_path).resolve()),
        "dataset_sha256": dataset_sha,
        "analysis": analysis,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    methods = list(analysis["aurc"].keys())
    cov_points = analysis["coverage_points"]
    print(
        f"\nSelective risk-coverage analysis · error='{error_key}'"
        f" · focus={focus_method} accepts at coverage="
        f"{analysis['focus_accept_coverage']*100:.1f}%\n"
    )
    print("Lower AURC and lower risk-at-matched-coverage are better.")
    print("'flat' = constant confidence => no selective ability (curve is flat).\n")
    header = f"{'method':<24}{'AURC':>8}{'flat':>6}  " + "".join(
        f"r@{int(c*100):>3}%" for c in cov_points
    )
    print(header)
    print("-" * len(header))
    for name in methods:
        flat = "yes" if analysis["constant_confidence"][name] else "no"
        risks = analysis["risk_at_matched_coverage"][name]
        cells = "".join(
            (
                f"{risks[f'{c:.2f}']*100:>6.1f}"
                if risks[f"{c:.2f}"] is not None else f"{'-':>6}"
            )
            for c in cov_points
        )
        print(f"{name:<24}{analysis['aurc'][name]:>8.4f}{flat:>6}  {cells}")
    print()
    if output_path is not None:
        print(f"Artifact: {Path(output_path).resolve()}\n")
    return report
