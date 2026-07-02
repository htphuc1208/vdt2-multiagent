"""Calibration-selected diagnostic triage for copilot handoff.

This module is intentionally offline and label-isolated at runtime.  It learns
only a confidence threshold from a calibration artifact that already contains
scored predictions, then applies the frozen policy to future benchmark rows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


POLICY_TYPE = "diagnostic_triage_v1"
DEFAULT_TARGET_RISK = 0.10
DEFAULT_ALPHA = 0.05
DEFAULT_MAX_UNCERTAINTY = 0.35


class DiagnosticTriagePolicyError(ValueError):
    """Raised when a diagnostic triage policy/artifact is invalid."""


def _binomial_cdf(k: int, n: int, p: float) -> float:
    if n <= 0:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    q = 1.0 - p
    term = q ** n
    total = term if k >= 0 else 0.0
    for i in range(0, k):
        term *= (n - i) / (i + 1) * p / q
        total += term
    return max(0.0, min(1.0, total))


def clopper_pearson_upper(errors: int, total: int, alpha: float = DEFAULT_ALPHA) -> float:
    """One-sided exact binomial upper confidence bound for an error rate."""
    if total <= 0:
        return 1.0
    if errors >= total:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _binomial_cdf(errors, total, mid) < alpha:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


@dataclass(frozen=True)
class DiagnosticTriagePolicy:
    threshold: float
    target_risk: float = DEFAULT_TARGET_RISK
    alpha: float = DEFAULT_ALPHA
    max_uncertainty: float = DEFAULT_MAX_UNCERTAINTY
    feasible: bool = True
    policy_id: str = "diagnostic-triage-v1"
    dataset_sha256: str = ""

    @classmethod
    def from_json(cls, value: Union[str, Path, Mapping[str, Any]]) -> "DiagnosticTriagePolicy":
        if isinstance(value, (str, Path)):
            try:
                raw = json.loads(Path(value).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise DiagnosticTriagePolicyError(f"cannot load policy: {exc}") from exc
        else:
            raw = dict(value)
        if raw.get("policy_type") != POLICY_TYPE:
            raise DiagnosticTriagePolicyError("unsupported diagnostic triage policy_type")
        if raw.get("feasible") is False:
            return cls(
                threshold=1.0,
                target_risk=float(raw.get("target_risk", DEFAULT_TARGET_RISK)),
                alpha=float(raw.get("alpha", DEFAULT_ALPHA)),
                max_uncertainty=float(
                    raw.get("gates", {}).get("max_uncertainty", DEFAULT_MAX_UNCERTAINTY)
                ),
                feasible=False,
                policy_id=str(raw.get("policy_id", "diagnostic-triage-infeasible")),
                dataset_sha256=str(raw.get("dataset_sha256", "")),
            )
        try:
            threshold = float(raw["threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DiagnosticTriagePolicyError("policy threshold is missing or invalid") from exc
        if not 0.0 <= threshold <= 1.0:
            raise DiagnosticTriagePolicyError("policy threshold must be in [0,1]")
        target_risk = float(raw.get("target_risk", DEFAULT_TARGET_RISK))
        alpha = float(raw.get("alpha", DEFAULT_ALPHA))
        max_uncertainty = float(
            raw.get("gates", {}).get(
                "max_uncertainty", DEFAULT_MAX_UNCERTAINTY
            )
        )
        if not 0.0 <= target_risk <= 1.0:
            raise DiagnosticTriagePolicyError("target_risk must be in [0,1]")
        if not 0.0 < alpha < 1.0:
            raise DiagnosticTriagePolicyError("alpha must be in (0,1)")
        if not 0.0 <= max_uncertainty <= 1.0:
            raise DiagnosticTriagePolicyError("max_uncertainty must be in [0,1]")
        return cls(
            threshold=threshold,
            target_risk=target_risk,
            alpha=alpha,
            max_uncertainty=max_uncertainty,
            feasible=True,
            policy_id=str(raw.get("policy_id", "diagnostic-triage-v1")),
            dataset_sha256=str(raw.get("dataset_sha256", "")),
        )


def _top_candidate(prediction: Mapping[str, Any]) -> Mapping[str, Any]:
    ranking = prediction.get("ranking")
    if isinstance(ranking, list) and ranking and isinstance(ranking[0], Mapping):
        return ranking[0]
    return prediction


def diagnostic_triage_eligibility(
    prediction: Mapping[str, Any],
    max_uncertainty: float = DEFAULT_MAX_UNCERTAINTY,
) -> Tuple[bool, List[str]]:
    """Return diagnostic-triage eligibility independent of automation gates."""
    reasons: List[str] = []
    root = str(prediction.get("root", "") or "")
    roots = [str(item) for item in prediction.get("roots", []) if str(item)]
    if not root and roots:
        root = roots[0]
    if not root:
        reasons.append("missing_root_candidate")
    if len(set(roots or [root])) > 1 and not prediction.get("root_set_decomposed"):
        reasons.append("multi_root_not_decomposed")

    top = _top_candidate(prediction)
    try:
        uncertainty = float(top.get("uncertainty", prediction.get("uncertainty", 1.0)))
    except (TypeError, ValueError):
        uncertainty = 1.0
    if uncertainty > max_uncertainty:
        reasons.append("uncertainty_above_gate")

    verified = bool(top.get("verified", prediction.get("verified", False)))
    profile_based = bool(
        top.get("profile_based", prediction.get("profile_based", False))
        or prediction.get("diagnostic_profile_support", False)
    )
    if not (verified or profile_based):
        reasons.append("missing_verified_or_profile_support")

    return not reasons, reasons


def apply_diagnostic_triage(
    prediction: Dict[str, Any],
    policy: Optional[DiagnosticTriagePolicy],
) -> Dict[str, Any]:
    """Annotate a prediction with copilot triage fields."""
    if policy is None:
        accepted = bool(prediction.get("accepted", False))
        prediction["diagnostic_triage_eligible"] = accepted
        prediction["diagnostic_triage_threshold"] = None
        prediction["diagnostic_triage_reason"] = (
            "legacy EWAC verdict used because no diagnostic triage policy was loaded"
        )
        prediction["diagnosis_accepted"] = accepted
        prediction["triage_status"] = "conclusive_triage" if accepted else "inconclusive"
        return prediction

    eligible, reasons = diagnostic_triage_eligibility(
        prediction,
        max_uncertainty=policy.max_uncertainty,
    )
    confidence = float(prediction.get("confidence", 0.0) or 0.0)
    conclusive = bool(policy.feasible and eligible and confidence >= policy.threshold)
    prediction["diagnostic_triage_eligible"] = bool(policy.feasible and eligible)
    prediction["diagnostic_triage_threshold"] = policy.threshold if policy.feasible else None
    prediction["diagnostic_triage_policy_id"] = policy.policy_id
    if not policy.feasible:
        reason = "diagnostic triage policy infeasible on calibration split"
    elif not eligible:
        reason = "; ".join(reasons)
    elif confidence < policy.threshold:
        reason = f"confidence {confidence:.3f} below threshold {policy.threshold:.3f}"
    else:
        reason = f"confidence {confidence:.3f} meets calibrated threshold"
    prediction["diagnostic_triage_reason"] = reason
    prediction["diagnosis_accepted"] = conclusive
    prediction["triage_status"] = "conclusive_triage" if conclusive else "inconclusive"
    return prediction


def _case_rows(
    artifact: Mapping[str, Any],
    split: Optional[str],
    method: str,
) -> List[Mapping[str, Any]]:
    rows = []
    for case in artifact.get("cases", []):
        if split is not None and case.get("split") != split:
            continue
        prediction = case.get("predictions", {}).get(method)
        if prediction is None:
            continue
        rows.append(case)
    return rows


def _evaluate_policy(
    cases: Sequence[Mapping[str, Any]],
    policy: DiagnosticTriagePolicy,
    method: str,
) -> Dict[str, Any]:
    selected = 0
    correct = 0
    eligible = 0
    for case in cases:
        pred = dict(case["predictions"][method])
        apply_diagnostic_triage(pred, policy)
        if pred.get("diagnostic_triage_eligible"):
            eligible += 1
        if pred.get("diagnosis_accepted"):
            selected += 1
            roots = {
                str(item) for item in pred.get("roots", []) if str(item)
            }
            is_correct = (
                bool(pred.get("exact_root_set_correct"))
                if len(roots) > 1 else bool(pred.get("root_correct"))
            )
            correct += int(is_correct)
    errors = selected - correct
    total = len(cases)
    risk = errors / selected if selected else 0.0
    return {
        "n": total,
        "eligible": eligible,
        "accepted": selected,
        "correct": correct,
        "errors": errors,
        "coverage": selected / total if total else 0.0,
        "precision": correct / selected if selected else 0.0,
        "empirical_risk": risk,
        "risk_upper_bound": clopper_pearson_upper(errors, selected, policy.alpha)
        if selected else 1.0,
    }


def calibrate_diagnostic_triage_policy(
    results_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    method: str = "telco_marco",
    target_risk: float = DEFAULT_TARGET_RISK,
    alpha: float = DEFAULT_ALPHA,
    max_uncertainty: float = DEFAULT_MAX_UNCERTAINTY,
) -> Dict[str, Any]:
    """Select a diagnostic triage threshold from calibration rows only."""
    artifact = json.loads(Path(results_path).read_text(encoding="utf-8"))
    calibration_cases = _case_rows(artifact, "calibration", method)
    if not calibration_cases:
        raise DiagnosticTriagePolicyError(
            "diagnostic triage calibration requires an evaluate-dataset artifact "
            "with split='calibration' rows"
        )

    eligible_cases = []
    for case in calibration_cases:
        pred = case["predictions"][method]
        eligible, _reasons = diagnostic_triage_eligibility(
            pred,
            max_uncertainty=max_uncertainty,
        )
        if eligible:
            eligible_cases.append(case)

    thresholds = sorted({
        round(float(case["predictions"][method].get("confidence", 0.0)), 12)
        for case in eligible_cases
    }, reverse=True)
    candidates = []
    for threshold in thresholds:
        selected = [
            case for case in eligible_cases
            if float(case["predictions"][method].get("confidence", 0.0)) >= threshold
        ]
        accepted = len(selected)
        if accepted == 0:
            continue
        errors = 0
        for case in selected:
            prediction = case["predictions"][method]
            roots = {
                str(item)
                for item in prediction.get("roots", [])
                if str(item)
            }
            correct = (
                bool(prediction.get("exact_root_set_correct"))
                if len(roots) > 1
                else bool(prediction.get("root_correct"))
            )
            errors += int(not correct)
        empirical_risk = errors / accepted
        upper = clopper_pearson_upper(errors, accepted, alpha)
        feasible = upper <= target_risk
        candidates.append({
            "threshold": threshold,
            "accepted": accepted,
            "coverage": accepted / len(calibration_cases),
            "errors": errors,
            "empirical_risk": empirical_risk,
            "risk_upper_bound": upper,
            "feasible": feasible,
        })

    feasible = [candidate for candidate in candidates if candidate["feasible"]]
    selected = None
    if feasible:
        selected = max(
            feasible,
            key=lambda item: (
                item["coverage"],
                -item["empirical_risk"],
                item["threshold"],
            ),
        )
    threshold = float(selected["threshold"]) if selected else 1.0
    policy = DiagnosticTriagePolicy(
        threshold=threshold,
        target_risk=target_risk,
        alpha=alpha,
        max_uncertainty=max_uncertainty,
        feasible=bool(selected),
    )
    test_cases = _case_rows(artifact, "test", method)
    policy_json: Dict[str, Any] = {
        "policy_type": POLICY_TYPE,
        "policy_id": (
            f"diagnostic-triage-cp-{target_risk:.2f}"
            if selected else "diagnostic-triage-infeasible"
        ),
        "method": method,
        "feasible": bool(selected),
        "threshold": threshold if selected else None,
        "target_risk": target_risk,
        "alpha": alpha,
        "selected_gate_family": (
            "root_candidate + single_root_or_decomposed + uncertainty + "
            "verified_or_profile_support"
        ),
        "gates": {
            "max_uncertainty": max_uncertainty,
            "requires_automation_modality": False,
        },
        "dataset_sha256": artifact.get("dataset", {}).get("sha256", ""),
        "source_artifact": str(Path(results_path).resolve()),
        "calibration": {
            "n": len(calibration_cases),
            "eligible": len(eligible_cases),
            "selected": selected,
            "candidate_count": len(candidates),
        },
        "heldout": _evaluate_policy(test_cases, policy, method) if test_cases else None,
        "candidates": candidates,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(policy_json, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return policy_json


def load_diagnostic_triage_policy(
    value: Optional[
        Union[str, Path, Mapping[str, Any], DiagnosticTriagePolicy]
    ],
) -> Optional[DiagnosticTriagePolicy]:
    if value is None:
        return None
    if isinstance(value, DiagnosticTriagePolicy):
        return value
    return DiagnosticTriagePolicy.from_json(value)
