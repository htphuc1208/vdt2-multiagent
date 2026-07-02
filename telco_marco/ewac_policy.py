"""Calibration-selected EWAC-U scoring policies.

EWAC-U is an interpretable monotone scoring family, not a proof of optimality.
This module turns the default hand-set weights into a reproducible policy
selection problem: collect grounded component rows on a calibration split, pick
non-negative weights and an operating threshold under a statistical risk bound,
then report held-out risk and post-hoc reliability calibration.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from math import comb
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


FEATURE_KEYS = (
    "E", "S", "G", "P", "T", "K", "D", "CP", "LA", "LC", "R", "V", "U",
)

FULL_POSITIVE_FIELDS = {
    "w_evidence": "E",
    "w_corroboration": "S",
    "w_causal": "G",
    "w_prior": "P",
    "w_precedence": "T",
    "w_counterfactual": "K",
    "w_direct": "D",
    "w_llm_advice": "LA",
    "w_llm_consistency": "LC",
}
FULL_PENALTY_FIELDS = {
    "w_rebuttal": "R",
    "w_uncertainty": "U",
}
PROFILE_POSITIVE_FIELDS = {
    "w_profile_direct": "D",
    "w_profile_causal_profile": "CP",
    "w_profile_causal": "G",
    "w_profile_counterfactual": "K",
    "w_profile_precedence": "T",
    "w_profile_evidence": "E",
    "w_llm_advice": "LA",
    "w_llm_consistency": "LC",
}
PROFILE_PENALTY_FIELDS = {
    "w_profile_rebuttal": "R",
    "w_profile_uncertainty": "U",
}

LEARNED_WEIGHT_FIELDS = (
    "w_evidence",
    "w_corroboration",
    "w_causal",
    "w_prior",
    "w_precedence",
    "w_counterfactual",
    "w_direct",
    "w_rebuttal",
    "w_verify",
    "w_uncertainty",
    "w_llm_advice",
    "w_llm_consistency",
    "w_profile_direct",
    "w_profile_causal_profile",
    "w_profile_causal",
    "w_profile_counterfactual",
    "w_profile_precedence",
    "w_profile_evidence",
    "w_profile_rebuttal",
    "w_profile_uncertainty",
    "w_profile_verify",
)

DEFAULT_THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)


class EWACPolicyError(ValueError):
    """Raised when a saved EWAC policy is malformed or unsafe to apply."""


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _binomial_cdf_leq(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(
        comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
        for i in range(k + 1)
    )


def _binomial_error_upper_bound(
    wrong: int,
    accepted: int,
    alpha: float,
) -> float:
    if accepted <= 0:
        return 0.0
    if wrong >= accepted:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(70):
        mid = (low + high) / 2.0
        if _binomial_cdf_leq(wrong, accepted, mid) >= alpha:
            low = mid
        else:
            high = mid
    return low


def _weight_map_from_config(cfg: Any) -> Dict[str, float]:
    weights = {
        field: max(0.0, float(getattr(cfg, field)))
        for field in LEARNED_WEIGHT_FIELDS
    }
    weights["score_normalizer"] = max(
        1e-9,
        sum(weights[field] for field in (
            "w_evidence",
            "w_corroboration",
            "w_causal",
            "w_prior",
            "w_precedence",
            "w_counterfactual",
            "w_direct",
        )),
    )
    return weights


def _sanitize_weights(weights: Mapping[str, Any]) -> Dict[str, float]:
    cleaned: Dict[str, float] = {}
    for field in LEARNED_WEIGHT_FIELDS:
        if field not in weights:
            raise EWACPolicyError(f"policy.weights.{field} is required")
        value = float(weights[field])
        if value < 0.0:
            raise EWACPolicyError(f"policy.weights.{field} must be non-negative")
        cleaned[field] = value
    cleaned["score_normalizer"] = max(
        1e-9,
        float(weights.get("score_normalizer") or sum(
            cleaned[field] for field in (
                "w_evidence",
                "w_corroboration",
                "w_causal",
                "w_prior",
                "w_precedence",
                "w_counterfactual",
                "w_direct",
            )
        )),
    )
    return cleaned


def score_components(
    components: Mapping[str, Any],
    weights: Mapping[str, float],
    *,
    profile_based: bool = False,
) -> float:
    comp = {key: _clamp(float(components.get(key, 0.0))) for key in FEATURE_KEYS}
    if profile_based:
        raw = sum(
            float(weights.get(field, 0.0)) * comp[key]
            for field, key in PROFILE_POSITIVE_FIELDS.items()
        )
        raw -= sum(
            float(weights.get(field, 0.0)) * comp[key]
            for field, key in PROFILE_PENALTY_FIELDS.items()
        )
        raw -= float(weights.get("w_profile_verify", 0.0)) * (1.0 - comp["V"])
        normalizer = (
            1.0
            + (
                float(weights.get("w_llm_advice", 0.0))
                if comp["LA"] > 0.0 else 0.0
            )
            + (
                float(weights.get("w_llm_consistency", 0.0))
                if comp["LC"] > 0.0 else 0.0
            )
        )
    else:
        raw = sum(
            float(weights.get(field, 0.0)) * comp[key]
            for field, key in FULL_POSITIVE_FIELDS.items()
        )
        raw -= sum(
            float(weights.get(field, 0.0)) * comp[key]
            for field, key in FULL_PENALTY_FIELDS.items()
        )
        raw -= float(weights.get("w_verify", 0.0)) * (1.0 - comp["V"])
        normalizer = (
            float(weights.get("score_normalizer", 1.0))
            + (
                float(weights.get("w_llm_advice", 0.0))
                if comp["LA"] > 0.0 else 0.0
            )
            + (
                float(weights.get("w_llm_consistency", 0.0))
                if comp["LC"] > 0.0 else 0.0
            )
        )
    return _clamp(raw / max(normalizer, 1e-9))


def fit_reliability_calibrator(
    scored: Sequence[Tuple[float, bool]],
    *,
    bins: int = 10,
    shrinkage: float = 5.0,
) -> Dict[str, Any]:
    if bins <= 0:
        raise ValueError("bins must be positive")
    n = len(scored)
    base_rate = (
        sum(1 for _score, correct in scored if correct) / n if n else 0.0
    )
    bucket_rows: List[List[Tuple[float, bool]]] = [[] for _ in range(bins)]
    for score, correct in scored:
        index = min(bins - 1, max(0, int(_clamp(score) * bins)))
        bucket_rows[index].append((_clamp(score), bool(correct)))

    raw_bins: List[Dict[str, Any]] = []
    for index, bucket in enumerate(bucket_rows):
        count = len(bucket)
        correct = sum(1 for _score, ok in bucket if ok)
        mean_score = (
            sum(score for score, _ok in bucket) / count if count else None
        )
        empirical = correct / count if count else None
        value = (
            (correct + shrinkage * base_rate) / (count + shrinkage)
            if count else base_rate
        )
        raw_bins.append({
            "bin": index,
            "lo": round(index / bins, 6),
            "hi": round((index + 1) / bins, 6),
            "count": count,
            "correct": correct,
            "mean_score": None if mean_score is None else round(mean_score, 6),
            "empirical_accuracy": (
                None if empirical is None else round(empirical, 6)
            ),
            "value": _clamp(value),
            "weight": count + shrinkage,
        })

    # Pool-adjacent-violators keeps the calibrated mapping monotone in the raw
    # score while preserving shrinkage toward the calibration base rate.
    blocks: List[Dict[str, Any]] = []
    for item in raw_bins:
        block = {
            "lo": item["bin"],
            "hi": item["bin"],
            "weight": float(item["weight"]),
            "value": float(item["value"]),
        }
        blocks.append(block)
        while len(blocks) >= 2 and blocks[-2]["value"] > blocks[-1]["value"]:
            right = blocks.pop()
            left = blocks.pop()
            weight = left["weight"] + right["weight"]
            value = (
                left["value"] * left["weight"]
                + right["value"] * right["weight"]
            ) / max(weight, 1e-9)
            blocks.append({
                "lo": left["lo"],
                "hi": right["hi"],
                "weight": weight,
                "value": value,
            })

    monotone_values = [base_rate for _ in range(bins)]
    for block in blocks:
        for index in range(int(block["lo"]), int(block["hi"]) + 1):
            monotone_values[index] = _clamp(float(block["value"]))

    calibrated_bins = []
    for item, value in zip(raw_bins, monotone_values):
        calibrated = dict(item)
        calibrated.pop("weight", None)
        calibrated["calibrated_value"] = round(value, 6)
        calibrated_bins.append(calibrated)

    return {
        "kind": "equal_width_bin_shrinkage_isotonic",
        "bins": bins,
        "shrinkage": shrinkage,
        "base_rate": round(base_rate, 6),
        "n": n,
        "bin_values": calibrated_bins,
    }


def calibrate_score(score: float, calibrator: Optional[Mapping[str, Any]]) -> float:
    if not calibrator:
        return _clamp(score)
    bins = int(calibrator.get("bins") or 0)
    values = calibrator.get("bin_values") or []
    if bins <= 0 or len(values) != bins:
        return _clamp(score)
    index = min(bins - 1, max(0, int(_clamp(score) * bins)))
    return _clamp(float(values[index].get("calibrated_value", score)))


def _calibration_metrics(
    scored: Sequence[Tuple[float, bool]],
    *,
    bins: int = 10,
) -> Dict[str, Any]:
    if not scored:
        return {
            "n": 0,
            "ece": 0.0,
            "brier": 0.0,
            "mean_confidence": 0.0,
            "accuracy": 0.0,
            "overconfidence": 0.0,
        }
    buckets: List[List[Tuple[float, bool]]] = [[] for _ in range(bins)]
    for score, correct in scored:
        buckets[min(bins - 1, int(_clamp(score) * bins))].append((score, correct))
    n = len(scored)
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_conf = sum(score for score, _ok in bucket) / len(bucket)
        acc = sum(1 for _score, ok in bucket if ok) / len(bucket)
        ece += (len(bucket) / n) * abs(mean_conf - acc)
    mean_confidence = sum(score for score, _ok in scored) / n
    accuracy = sum(1 for _score, ok in scored if ok) / n
    brier = sum((score - float(ok)) ** 2 for score, ok in scored) / n
    return {
        "n": n,
        "ece": round(ece, 6),
        "brier": round(brier, 6),
        "mean_confidence": round(mean_confidence, 6),
        "accuracy": round(accuracy, 6),
        "overconfidence": round(mean_confidence - accuracy, 6),
    }


def _agent_chain_passed(
    candidate: Mapping[str, Any],
    *,
    score: float,
    margin: float,
    tau: float,
    delta: float,
    support_threshold: float,
    min_participation: float,
) -> bool:
    comp = candidate.get("components", {})
    votes = [
        (0.16, max(comp.get("E", 0.0), comp.get("S", 0.0), comp.get("D", 0.0)), 0.50, 0.15),
        (0.16, max(comp.get("G", 0.0), comp.get("K", 0.0), comp.get("T", 0.0)), 0.50, 0.20),
        (0.14, max(comp.get("D", 0.0), comp.get("CP", 0.0)), 0.45, 0.15),
        (0.22, 1.0 if candidate.get("verified") and candidate.get("uncertainty", 1.0) <= 0.35 else 0.0, 1.0, 0.5),
        (0.12, 1.0 - float(comp.get("R", 0.0)), 0.67, 0.34),
        (0.08, float(comp.get("P", 0.0)), 0.20, -0.01),
        (0.12, 1.0 if score >= tau and margin >= delta else 0.0, 1.0, 0.5),
    ]
    participating = 0.0
    support = 0.0
    total = sum(weight for weight, _value, _pos, _neg in votes)
    for weight, value, positive, negative in votes:
        if value >= positive:
            participating += weight
            support += weight
        elif value <= negative:
            participating += weight
    support_rate = support / participating if participating else 0.0
    participation_rate = participating / total if total else 0.0
    return (
        support_rate >= support_threshold
        and participation_rate >= min_participation
    )


def _rank_case(case: Mapping[str, Any], weights: Mapping[str, float]) -> List[Dict[str, Any]]:
    ranked = []
    for candidate in case.get("candidates", []):
        score = score_components(
            candidate.get("components", {}),
            weights,
            profile_based=bool(candidate.get("profile_based")),
        )
        ranked.append({**candidate, "score": round(score, 6)})
    return sorted(
        ranked,
        key=lambda row: (
            -row["score"],
            str(row.get("root", "")),
            str(row.get("fault_class", "")),
            str(row.get("candidate_id", "")),
        ),
    )


def _policy_records(
    cases: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    tau: float,
    max_uncertainty: float,
    min_margin: float,
    require_agent_chain: bool,
    support_threshold: float,
    min_participation: float,
    calibrator: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for case in cases:
        ranked = _rank_case(case, weights)
        if not ranked:
            records.append({
                "case_id": case.get("case_id", ""),
                "score": 0.0,
                "calibrated_confidence": 0.0,
                "margin": 0.0,
                "accepted": False,
                "correct": False,
                "selection_eligible": False,
            })
            continue
        top = ranked[0]
        second_score = ranked[1]["score"] if len(ranked) > 1 else 0.0
        margin = round(float(top["score"]) - float(second_score), 6)
        agent_chain = (
            not require_agent_chain
            or _agent_chain_passed(
                top,
                score=float(top["score"]),
                margin=margin,
                tau=tau,
                delta=min_margin,
                support_threshold=support_threshold,
                min_participation=min_participation,
            )
        )
        automation_modality = (
            not bool(top.get("profile_based"))
            or bool(top.get("automation_eligible"))
        )
        single_root = bool(case.get("single_root", True))
        selection_eligible = (
            bool(top.get("verified"))
            and float(top.get("uncertainty", 1.0)) <= max_uncertainty
            and margin >= min_margin
            and agent_chain
            and automation_modality
            and single_root
        )
        accepted = bool(selection_eligible and float(top["score"]) >= tau)
        records.append({
            "case_id": case.get("case_id", ""),
            "root": top.get("root", ""),
            "fault_class": top.get("fault_class", ""),
            "score": float(top["score"]),
            "calibrated_confidence": calibrate_score(
                float(top["score"]), calibrator
            ),
            "margin": margin,
            "accepted": accepted,
            "selection_eligible": selection_eligible,
            "verified": bool(top.get("verified")),
            "uncertainty": float(top.get("uncertainty", 1.0)),
            "correct": bool(top.get("correct")),
        })
    return records


def _summarize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    calibration_bins: int,
) -> Dict[str, Any]:
    total = len(records)
    accepted = [row for row in records if row.get("accepted")]
    wrong = sum(1 for row in accepted if not row.get("correct"))
    correct = len(accepted) - wrong
    coverage = len(accepted) / total if total else 0.0
    risk = wrong / len(accepted) if accepted else 0.0
    precision = correct / len(accepted) if accepted else 0.0
    unsafe = wrong / total if total else 0.0
    raw_pairs = [(float(row.get("score", 0.0)), bool(row.get("correct"))) for row in records]
    cal_pairs = [
        (float(row.get("calibrated_confidence", row.get("score", 0.0))), bool(row.get("correct")))
        for row in records
    ]
    return {
        "n": total,
        "accepted": len(accepted),
        "wrong": wrong,
        "coverage": round(coverage, 6),
        "risk": round(risk, 6),
        "risk_upper_bound": round(
            _binomial_error_upper_bound(wrong, len(accepted), alpha),
            6,
        ),
        "precision": round(precision, 6),
        "unsafe_acceptance_rate": round(unsafe, 6),
        "raw_calibration": _calibration_metrics(raw_pairs, bins=calibration_bins),
        "posthoc_calibration": _calibration_metrics(
            cal_pairs,
            bins=calibration_bins,
        ),
    }


def _evaluate_policy(
    cases: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    tau: float,
    alpha: float,
    calibration_bins: int,
    max_uncertainty: float = 0.35,
    min_margin: float = 0.10,
    require_agent_chain: bool = True,
    support_threshold: float = 0.60,
    min_participation: float = 0.50,
    calibrator: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    records = _policy_records(
        cases,
        weights,
        tau=tau,
        max_uncertainty=max_uncertainty,
        min_margin=min_margin,
        require_agent_chain=require_agent_chain,
        support_threshold=support_threshold,
        min_participation=min_participation,
        calibrator=calibrator,
    )
    return {
        "tau": tau,
        "summary": _summarize_records(
            records,
            alpha=alpha,
            calibration_bins=calibration_bins,
        ),
        "records": records,
    }


def _select_operating_point(
    cases: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    thresholds: Sequence[float],
    target_risk: float,
    alpha: float,
    calibration_bins: int,
    complexity: float,
) -> Dict[str, Any]:
    per_threshold = []
    per_threshold_alpha = alpha / max(1, len(thresholds))
    for threshold in thresholds:
        row = _evaluate_policy(
            cases,
            weights,
            tau=float(threshold),
            alpha=per_threshold_alpha,
            calibration_bins=calibration_bins,
        )
        row["summary"]["risk_upper_bound"] = round(
            _binomial_error_upper_bound(
                row["summary"]["wrong"],
                row["summary"]["accepted"],
                per_threshold_alpha,
            ),
            6,
        )
        per_threshold.append(row)
    feasible = [
        row for row in per_threshold
        if row["summary"]["risk_upper_bound"] <= target_risk
    ]

    def key(row: Mapping[str, Any]) -> Tuple[float, ...]:
        summary = row["summary"]
        return (
            1.0 if row in feasible else 0.0,
            float(summary["coverage"]) if row in feasible else -float(summary["risk_upper_bound"]),
            -float(summary["raw_calibration"]["ece"]),
            -float(summary["raw_calibration"]["brier"]),
            -float(summary["unsafe_acceptance_rate"]),
            -complexity,
            -float(row["tau"]),
        )

    selected = max(per_threshold, key=key)
    return {
        "selected": selected,
        "per_threshold": [
            {"tau": row["tau"], **row["summary"]}
            for row in per_threshold
        ],
        "feasible": bool(feasible),
        "per_threshold_alpha": per_threshold_alpha,
    }


def _policy_complexity(
    weights: Mapping[str, float],
    base_weights: Mapping[str, float],
) -> float:
    return round(
        sum(
            abs(float(weights.get(field, 0.0)) - float(base_weights.get(field, 0.0)))
            for field in LEARNED_WEIGHT_FIELDS
        ),
        6,
    )


def constrained_weight_search(
    cases: Sequence[Mapping[str, Any]],
    base_weights: Mapping[str, float],
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    target_risk: float = 0.10,
    alpha: float = 0.05,
    calibration_bins: int = 10,
) -> Dict[str, Any]:
    current = dict(base_weights)
    thresholds = tuple(float(value) for value in thresholds)
    if not thresholds:
        raise ValueError("at least one threshold is required")
    multipliers = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)

    def evaluate(weights: Mapping[str, float]) -> Dict[str, Any]:
        complexity = _policy_complexity(weights, base_weights)
        selected = _select_operating_point(
            cases,
            weights,
            thresholds=thresholds,
            target_risk=target_risk,
            alpha=alpha,
            calibration_bins=calibration_bins,
            complexity=complexity,
        )
        selected["complexity"] = complexity
        selected["weights"] = dict(weights)
        return selected

    def compare(result: Mapping[str, Any]) -> Tuple[float, ...]:
        summary = result["selected"]["summary"]
        feasible = result["selected"]["summary"]["risk_upper_bound"] <= target_risk
        return (
            1.0 if feasible else 0.0,
            float(summary["coverage"]) if feasible else -float(summary["risk_upper_bound"]),
            -float(summary["raw_calibration"]["ece"]),
            -float(summary["raw_calibration"]["brier"]),
            -float(summary["unsafe_acceptance_rate"]),
            -float(result["complexity"]),
            -float(result["selected"]["tau"]),
        )

    best = evaluate(current)
    search_trace = [{
        "step": "initial",
        "tau": best["selected"]["tau"],
        "coverage": best["selected"]["summary"]["coverage"],
        "risk_upper_bound": best["selected"]["summary"]["risk_upper_bound"],
        "ece": best["selected"]["summary"]["raw_calibration"]["ece"],
        "complexity": best["complexity"],
    }]
    for pass_index in range(2):
        improved = False
        for field in LEARNED_WEIGHT_FIELDS:
            base = float(current.get(field, 0.0))
            default = float(base_weights.get(field, base))
            values = sorted({
                round(default * multiplier, 6) for multiplier in multipliers
            } | {round(base, 6)})
            field_best = best
            field_weights = current
            for value in values:
                candidate = dict(current)
                candidate[field] = max(0.0, value)
                candidate["score_normalizer"] = max(
                    1e-9,
                    sum(candidate[key] for key in (
                        "w_evidence",
                        "w_corroboration",
                        "w_causal",
                        "w_prior",
                        "w_precedence",
                        "w_counterfactual",
                        "w_direct",
                    )),
                )
                result = evaluate(candidate)
                if compare(result) > compare(field_best):
                    field_best = result
                    field_weights = candidate
            if field_best is not best:
                current = dict(field_weights)
                best = field_best
                improved = True
                search_trace.append({
                    "step": f"pass{pass_index + 1}:{field}",
                    "tau": best["selected"]["tau"],
                    "coverage": best["selected"]["summary"]["coverage"],
                    "risk_upper_bound": (
                        best["selected"]["summary"]["risk_upper_bound"]
                    ),
                    "ece": best["selected"]["summary"]["raw_calibration"]["ece"],
                    "complexity": best["complexity"],
                })
        if not improved:
            break
    best["search_trace"] = search_trace
    return best


def _incident_truth_roots(incident: Any) -> set[str]:
    roots = getattr(incident, "ground_truth_roots", None) or [
        getattr(incident, "ground_truth_root", "")
    ]
    return {str(root) for root in roots if root}


def _incident_truth_faults(incident: Any) -> set[str]:
    meta = getattr(incident, "meta", {}) or {}
    concurrent = meta.get("concurrent_fault_classes", [])
    if isinstance(concurrent, list) and concurrent:
        return {str(value) for value in concurrent if value}
    fault = getattr(incident, "ground_truth_fault_class", "")
    return {str(fault)} if fault else set()


def collect_ewac_feature_cases(
    incidents: Sequence[Any],
    *,
    backend: Any,
) -> List[Dict[str, Any]]:
    from telco_marco.agents.consensus import EWACConfig
    from telco_marco.core.orchestrator import EDGAROrchestrator

    cases: List[Dict[str, Any]] = []
    for incident in incidents:
        truth_roots = _incident_truth_roots(incident)
        truth_faults = _incident_truth_faults(incident)
        result = EDGAROrchestrator(
            ewac=EWACConfig(),
            llm_backend=backend,
        ).run(incident)
        candidates = []
        for hypothesis in result.blackboard.hypotheses.values():
            components = {
                key: _clamp(float(hypothesis.components.get(key, 0.0)))
                for key in FEATURE_KEYS
            }
            candidates.append({
                "candidate_id": hypothesis.id,
                "root": hypothesis.root_node,
                "fault_class": hypothesis.fault_class,
                "components": components,
                "verified": bool(hypothesis.verified),
                "uncertainty": _clamp(float(hypothesis.uncertainty)),
                "profile_based": bool(
                    hypothesis.verification_details.get("profile_based")
                ),
                "automation_eligible": bool(
                    hypothesis.verification_details.get(
                        "automation_eligible",
                        False,
                    )
                ),
                "correct": bool(hypothesis.root_node in truth_roots),
                "root_and_fault_correct": bool(
                    hypothesis.root_node in truth_roots
                    and hypothesis.fault_class in truth_faults
                ),
                "default_confidence": float(hypothesis.confidence),
            })
        cases.append({
            "case_id": getattr(incident, "incident_id", ""),
            "truth_roots": sorted(truth_roots),
            "truth_fault_classes": sorted(truth_faults),
            "single_root": len(truth_roots) <= 1,
            "candidates": candidates,
        })
    return cases


def _fingerprint_cases(cases: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _policy_id(policy: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {
            "weights": policy.get("weights", {}),
            "gates": policy.get("gates", {}),
            "operating_point": policy.get("operating_point", {}),
            "feature_keys": policy.get("feature_keys", []),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "ewac-pol-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def build_policy_artifact(
    *,
    calibration_cases: Sequence[Mapping[str, Any]],
    test_cases: Sequence[Mapping[str, Any]],
    base_weights: Mapping[str, float],
    search: Mapping[str, Any],
    target_risk: float,
    alpha: float,
    calibration_bins: int,
    seed: int,
    noise: str,
) -> Dict[str, Any]:
    selected = search["selected"]
    weights = _sanitize_weights(search["weights"])
    tau = float(selected["tau"])
    raw_records = selected["records"]
    calibrator = fit_reliability_calibrator(
        [
            (float(row.get("score", 0.0)), bool(row.get("correct")))
            for row in raw_records
        ],
        bins=calibration_bins,
    )
    calibration_eval = _evaluate_policy(
        calibration_cases,
        weights,
        tau=tau,
        alpha=alpha / max(1, len(DEFAULT_THRESHOLDS)),
        calibration_bins=calibration_bins,
        calibrator=calibrator,
    )
    heldout_eval = _evaluate_policy(
        test_cases,
        weights,
        tau=tau,
        alpha=alpha,
        calibration_bins=calibration_bins,
        calibrator=calibrator,
    )
    policy = {
        "schema": "telco-marco-ewac-policy-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy_source": "calibration_constrained_search",
        "feature_keys": list(FEATURE_KEYS),
        "weights": weights,
        "base_weights": dict(base_weights),
        "gates": {
            "require_verification": True,
            "require_uncertainty_gate": True,
            "require_agent_chain_gate": True,
            "max_uncertainty": 0.35,
            "min_margin": 0.10,
            "min_agent_chain_support": 0.60,
            "min_agent_chain_participation": 0.50,
        },
        "operating_point": {
            "score_threshold": tau,
            "threshold_type": "raw_ewac_score",
            "target_risk": target_risk,
            "alpha": alpha,
            "risk_upper_bound": selected["summary"]["risk_upper_bound"],
            "multiple_threshold_correction": "bonferroni",
        },
        "calibrator": calibrator,
        "selection": {
            "objective": (
                "maximize calibration coverage subject to Clopper-Pearson "
                "accepted-error upper bound <= target_risk; tie-break by "
                "ECE, Brier, unsafe rate and weight complexity"
            ),
            "calibration_case_count": len(calibration_cases),
            "heldout_case_count": len(test_cases),
            "calibration_fingerprint": _fingerprint_cases(calibration_cases),
            "heldout_fingerprint": _fingerprint_cases(test_cases),
            "seed": seed,
            "noise": noise,
            "search_trace": search.get("search_trace", []),
            "per_threshold": search.get("per_threshold", []),
        },
        "evaluation": {
            "calibration": {
                "tau": calibration_eval["tau"],
                **calibration_eval["summary"],
            },
            "heldout": {
                "tau": heldout_eval["tau"],
                **heldout_eval["summary"],
            },
        },
    }
    policy["policy_id"] = _policy_id(policy)
    return policy


def run_ewac_policy_calibration(
    *,
    calibration_trials: int = 60,
    test_trials: int = 60,
    seed: int = 7,
    noise: str = "mixed_safety",
    thresholds: Optional[Sequence[float]] = None,
    target_risk: float = 0.10,
    alpha: float = 0.05,
    calibration_bins: int = 10,
    output_path: Optional[str] = None,
    backend: Any,
) -> Dict[str, Any]:
    from telco_marco.agents.consensus import EWACConfig
    from telco_marco.evaluation import _build_incident_batch

    thresholds = tuple(thresholds or DEFAULT_THRESHOLDS)
    calibration_incidents = _build_incident_batch(
        calibration_trials,
        seed,
        noise,
    )
    test_incidents = _build_incident_batch(
        test_trials,
        seed + 30_000,
        noise,
    )
    calibration_cases = collect_ewac_feature_cases(
        calibration_incidents,
        backend=backend,
    )
    test_cases = collect_ewac_feature_cases(test_incidents, backend=backend)
    base_weights = _weight_map_from_config(EWACConfig())
    search = constrained_weight_search(
        calibration_cases,
        base_weights,
        thresholds=thresholds,
        target_risk=target_risk,
        alpha=alpha,
        calibration_bins=calibration_bins,
    )
    policy = build_policy_artifact(
        calibration_cases=calibration_cases,
        test_cases=test_cases,
        base_weights=base_weights,
        search=search,
        target_risk=target_risk,
        alpha=alpha,
        calibration_bins=calibration_bins,
        seed=seed,
        noise=noise,
    )
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    _print_policy_report("EWAC-U policy calibration", policy, output_path)
    return policy


def load_ewac_policy(path_or_mapping: Any) -> Dict[str, Any]:
    if isinstance(path_or_mapping, Mapping):
        policy = dict(path_or_mapping)
    else:
        policy = json.loads(Path(path_or_mapping).read_text(encoding="utf-8"))
    if policy.get("schema") != "telco-marco-ewac-policy-v1":
        raise EWACPolicyError("unsupported EWAC policy schema")
    weights = _sanitize_weights(policy.get("weights", {}))
    gates = policy.get("gates", {})
    if gates.get("require_verification") is not True:
        raise EWACPolicyError("policy may not disable verification gate")
    if gates.get("require_uncertainty_gate") is not True:
        raise EWACPolicyError("policy may not disable uncertainty gate")
    if gates.get("require_agent_chain_gate") is not True:
        raise EWACPolicyError("policy may not disable agent-chain gate")
    operating = policy.get("operating_point", {})
    score_threshold = float(operating.get("score_threshold"))
    if not 0.0 <= score_threshold <= 1.0:
        raise EWACPolicyError("operating_point.score_threshold must be in [0,1]")
    loaded = dict(policy)
    loaded["weights"] = weights
    return loaded


def apply_policy_to_config(cfg: Any, policy_or_path: Any) -> Dict[str, Any]:
    policy = load_ewac_policy(policy_or_path)
    for field, value in policy["weights"].items():
        if hasattr(cfg, field):
            setattr(cfg, field, float(value))
    gates = policy.get("gates", {})
    cfg.tau = float(policy["operating_point"]["score_threshold"])
    cfg.max_uncertainty = float(gates.get("max_uncertainty", cfg.max_uncertainty))
    cfg.delta = float(gates.get("min_margin", cfg.delta))
    cfg.require_verification = True
    cfg.require_uncertainty_gate = True
    cfg.require_agent_chain_gate = True
    cfg.min_agent_chain_support = float(
        gates.get("min_agent_chain_support", cfg.min_agent_chain_support)
    )
    cfg.min_agent_chain_participation = float(
        gates.get(
            "min_agent_chain_participation",
            cfg.min_agent_chain_participation,
        )
    )
    cfg.calibrated_policy = policy
    cfg.policy_source = str(policy.get("policy_source", "calibration_policy"))
    cfg.policy_id = str(policy.get("policy_id", "ewac-policy"))
    cfg.policy_error = ""
    return policy


def evaluate_saved_ewac_policy(
    *,
    policy_path: str,
    test_trials: int = 60,
    seed: int = 7,
    noise: str = "mixed_safety",
    calibration_bins: int = 10,
    output_path: Optional[str] = None,
    backend: Any,
) -> Dict[str, Any]:
    from telco_marco.evaluation import _build_incident_batch

    policy = load_ewac_policy(policy_path)
    incidents = _build_incident_batch(test_trials, seed, noise)
    cases = collect_ewac_feature_cases(incidents, backend=backend)
    result = _evaluate_policy(
        cases,
        policy["weights"],
        tau=float(policy["operating_point"]["score_threshold"]),
        alpha=float(policy["operating_point"].get("alpha", 0.05)),
        calibration_bins=calibration_bins,
        calibrator=policy.get("calibrator"),
    )
    report = {
        "schema": "telco-marco-ewac-policy-evaluation-v1",
        "policy_id": policy.get("policy_id"),
        "policy_path": str(Path(policy_path).resolve()),
        "case_count": len(cases),
        "seed": seed,
        "noise": noise,
        "evaluation": {
            "tau": result["tau"],
            **result["summary"],
        },
        "case_fingerprint": _fingerprint_cases(cases),
    }
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    _print_policy_evaluation(report, output_path)
    return report


def _print_policy_report(title: str, policy: Mapping[str, Any], output_path: Optional[str]) -> None:
    cal = policy["evaluation"]["calibration"]
    held = policy["evaluation"]["heldout"]
    print(f"\n{title}")
    print(f"policy_id={policy['policy_id']}")
    print(f"tau={policy['operating_point']['score_threshold']:.2f} "
          f"target_risk={policy['operating_point']['target_risk']:.2f}")
    print(f"{'split':<12}{'coverage':>11}{'risk':>9}{'risk UB':>10}"
          f"{'raw ECE':>10}{'cal ECE':>10}{'Brier':>9}")
    print("-" * 71)
    for name, row in (("calibration", cal), ("held-out", held)):
        print(
            f"{name:<12}{row['coverage']*100:>10.1f}%"
            f"{row['risk']*100:>8.1f}%"
            f"{row['risk_upper_bound']*100:>9.1f}%"
            f"{row['raw_calibration']['ece']:>10.3f}"
            f"{row['posthoc_calibration']['ece']:>10.3f}"
            f"{row['posthoc_calibration']['brier']:>9.3f}"
        )
    if output_path:
        print(f"Artifact: {Path(output_path).resolve()}")
    print()


def _print_policy_evaluation(report: Mapping[str, Any], output_path: Optional[str]) -> None:
    row = report["evaluation"]
    print("\nEWAC-U saved policy evaluation")
    print(f"policy_id={report['policy_id']}")
    print(f"{'coverage':>11}{'risk':>9}{'risk UB':>10}"
          f"{'raw ECE':>10}{'cal ECE':>10}{'Brier':>9}")
    print("-" * 59)
    print(
        f"{row['coverage']*100:>10.1f}%"
        f"{row['risk']*100:>8.1f}%"
        f"{row['risk_upper_bound']*100:>9.1f}%"
        f"{row['raw_calibration']['ece']:>10.3f}"
        f"{row['posthoc_calibration']['ece']:>10.3f}"
        f"{row['posthoc_calibration']['brier']:>9.3f}"
    )
    if output_path:
        print(f"Artifact: {Path(output_path).resolve()}")
    print()
