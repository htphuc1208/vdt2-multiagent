"""Confidence calibration analysis for EWAC-U scores.

The method describes ``C(H)`` as a "calibrated confidence". Calibration is a
measurable property, not a naming choice: a score is calibrated if, among cases
predicted with confidence ``p``, a fraction ``p`` are actually correct. This
module measures that directly from a benchmark artifact's per-case predictions
(fully offline), reporting:

- Expected Calibration Error (ECE) with equal-width bins;
- Maximum Calibration Error (MCE);
- Brier score (mean squared error of confidence vs correctness);
- a reliability table (per-bin confidence vs empirical accuracy);
- overconfidence = mean(confidence) - mean(accuracy).

If ECE is large, the honest conclusion is that the raw EWAC score is *not* a
calibrated probability; it is a ranking/gating signal. The acceptance gates
(verification, uncertainty, margin, threshold) are what deliver selective
safety, and that is what should be claimed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union


def _correct_flag(prediction: Mapping[str, Any], target: str) -> int:
    if target == "root_and_fault":
        return int(bool(prediction.get("root_and_fault_correct")))
    if target == "exact_root_set":
        return int(bool(prediction.get("exact_root_set_correct")))
    return int(bool(prediction.get("root_correct")))


def calibration_metrics(
    rows: Sequence[Mapping[str, Any]],
    target: str = "root",
    bins: int = 10,
) -> Dict[str, Any]:
    """Compute ECE/MCE/Brier and a reliability table for one method."""
    pairs = [
        (float(row.get("confidence", 0.0)), _correct_flag(row, target))
        for row in rows
    ]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "ece": 0.0, "mce": 0.0, "brier": 0.0,
                "mean_confidence": 0.0, "accuracy": 0.0, "overconfidence": 0.0,
                "reliability": [], "constant_confidence": True}

    mean_conf = sum(c for c, _ in pairs) / n
    accuracy = sum(y for _, y in pairs) / n
    brier = sum((c - y) ** 2 for c, y in pairs) / n
    constant_confidence = len(set(round(c, 6) for c, _ in pairs)) <= 1

    buckets: List[List] = [[] for _ in range(bins)]
    for conf, correct in pairs:
        idx = min(bins - 1, int(conf * bins))
        buckets[idx].append((conf, correct))

    reliability: List[Dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for b_index, bucket in enumerate(buckets):
        lo = b_index / bins
        hi = (b_index + 1) / bins
        if not bucket:
            reliability.append({
                "bin_lo": round(lo, 3), "bin_hi": round(hi, 3),
                "count": 0, "mean_confidence": None, "accuracy": None,
                "gap": None,
            })
            continue
        bn = len(bucket)
        bconf = sum(c for c, _ in bucket) / bn
        bacc = sum(y for _, y in bucket) / bn
        gap = abs(bconf - bacc)
        ece += (bn / n) * gap
        mce = max(mce, gap)
        reliability.append({
            "bin_lo": round(lo, 3), "bin_hi": round(hi, 3),
            "count": bn,
            "mean_confidence": round(bconf, 4),
            "accuracy": round(bacc, 4),
            "gap": round(gap, 4),
        })

    return {
        "n": n,
        "ece": round(ece, 4),
        "mce": round(mce, 4),
        "brier": round(brier, 4),
        "mean_confidence": round(mean_conf, 4),
        "accuracy": round(accuracy, 4),
        "overconfidence": round(mean_conf - accuracy, 4),
        "constant_confidence": constant_confidence,
        "reliability": reliability,
    }


def analyze_artifact(
    artifact: Mapping[str, Any],
    target: str = "root",
    bins: int = 10,
    methods: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    cases = artifact.get("cases", [])
    if not cases:
        raise ValueError(
            "artifact has no per-case 'cases'; re-run evaluate-dataset to "
            "produce per-case predictions"
        )
    available = list(cases[0]["predictions"].keys())
    selected = [m for m in (methods or available) if m in available]
    return {
        "target": target,
        "bins": bins,
        "metrics": {
            name: calibration_metrics(
                [case["predictions"][name] for case in cases],
                target=target,
                bins=bins,
            )
            for name in selected
        },
    }


def run_calibration_analysis(
    results_path: Union[str, Path],
    target: str = "root",
    bins: int = 10,
    methods: Optional[Sequence[str]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    artifact = json.loads(Path(results_path).read_text(encoding="utf-8"))
    analysis = analyze_artifact(artifact, target=target, bins=bins, methods=methods)
    report = {
        "source_artifact": str(Path(results_path).resolve()),
        "dataset_sha256": artifact.get("dataset", {}).get("sha256", ""),
        "analysis": analysis,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nConfidence calibration analysis · target='{target}' · bins={bins}\n"
    )
    print("Lower ECE/MCE/Brier = better calibrated. |overconf|>~0.1 means the")
    print("raw confidence is NOT a calibrated probability (it is a ranking score).\n")
    header = (
        f"{'method':<24}{'n':>5}{'ECE':>8}{'MCE':>8}{'Brier':>8}"
        f"{'meanConf':>10}{'accuracy':>10}{'overconf':>10}{'flat':>6}"
    )
    print(header)
    print("-" * len(header))
    for name, m in analysis["metrics"].items():
        flat = "yes" if m["constant_confidence"] else "no"
        print(
            f"{name:<24}{m['n']:>5}{m['ece']:>8.3f}{m['mce']:>8.3f}"
            f"{m['brier']:>8.3f}{m['mean_confidence']:>10.3f}"
            f"{m['accuracy']:>10.3f}{m['overconfidence']:>10.3f}{flat:>6}"
        )
    print()
    if output_path is not None:
        print(f"Artifact: {Path(output_path).resolve()}\n")
    return report
