"""Dataset-level benchmark protocol for reproducible TELCO-MARCO evaluation.

The synthetic evaluation harness is useful for mechanism tests, but a credible
comparison with published or operator baselines also needs a stable interchange
format, label isolation, uncertainty intervals, and machine-readable artifacts.

JSONL format
------------
Each non-empty line is either a canonical incident payload accepted by
``DictAdapter`` or a wrapper:

    {
      "case_id": "operator-A-001",
      "split": "test",
      "source": "operator-A",
      "tags": ["RAN", "hard"],
      "incident": { ... canonical incident payload ... }
    }

Ground-truth labels are required for benchmark cases but are removed from the
incident before any method is invoked. This makes label leakage structurally
impossible through the normal agent/orchestrator path.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from telco_marco import __version__
from telco_marco.baselines import METHODS
from telco_marco.agents.expert_arbiter import ReliabilityArbiterAgent
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.adapters import DictAdapter, IncidentPayloadError
from telco_marco.data.generator import Incident
from telco_marco.llm.backend import LLMBackend, LLMRequestError, MeteredLLM, MockLLM


ARBITER_POLICY_GRANULARITIES = (
    "source",
    "source_root",
    "source_confidence",
    "source_root_confidence",
)
PROFILE_RERANKER_METHOD = "telco_marco_reranked"
PROFILE_RERANKER_FEATURES = (
    "source_root_fault",
    "source_root",
    "source_rank",
)
LLM_BASELINE_METHODS = {"direct_llm", "cot_llm", "react_single_agent"}
PROFILE_RERANKER_SELECTION_FOLDS = 5
FAULT_CLASS_FEATURES = (
    "source_root_fault",
    "source_method_root_fault",
    "source_method_fault",
    "fault_signature",
    "combined_signature",
)


class BenchmarkDataError(ValueError):
    """Raised when a benchmark file violates the dataset contract."""


@dataclass
class BenchmarkCase:
    case_id: str
    split: str
    source: str
    tags: List[str]
    incident: Incident


@dataclass
class BenchmarkDataset:
    path: str
    sha256: str
    cases: List[BenchmarkCase] = field(default_factory=list)
    all_case_ids: List[str] = field(default_factory=list)


def _truth_roots(incident: Incident) -> set[str]:
    return {
        root for root in
        (incident.ground_truth_roots or [incident.ground_truth_root])
        if root
    }


def _truth_fault_classes(incident: Incident) -> set[str]:
    concurrent = incident.meta.get("concurrent_fault_classes", [])
    if isinstance(concurrent, list) and concurrent:
        return {str(value) for value in concurrent if value}
    return (
        {incident.ground_truth_fault_class}
        if incident.ground_truth_fault_class else set()
    )


def _inference_view(incident: Incident) -> Incident:
    """Deep-copy telemetry while stripping labels and evaluation-only metadata."""
    view = copy.deepcopy(incident)
    view.ground_truth_root = ""
    view.ground_truth_roots = []
    view.ground_truth_fault_class = ""
    view.meta = {
        key: value for key, value in view.meta.items()
        if key not in {"concurrent_fault_classes", "ground_truth"}
    }
    return view


def load_benchmark_jsonl(
    path_value: Union[str, Path],
    split: Optional[str] = "test",
) -> BenchmarkDataset:
    """Load and validate a canonical benchmark dataset.

    ``split=None`` loads all cases. Duplicate case IDs, missing labels, labels
    outside the topology, and malformed telemetry fail closed.
    """
    path = Path(path_value)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise BenchmarkDataError(f"benchmark file not found: {path}") from exc
    except OSError as exc:
        raise BenchmarkDataError(f"cannot read benchmark file {path}: {exc}") from exc

    cases: List[BenchmarkCase] = []
    all_case_ids: List[str] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(raw.decode("utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BenchmarkDataError(
                f"{path}:{line_number}: invalid JSON at column {exc.colno}"
            ) from exc
        if not isinstance(record, dict):
            raise BenchmarkDataError(
                f"{path}:{line_number}: each JSONL record must be an object"
            )

        wrapped = "incident" in record
        payload = record.get("incident") if wrapped else record
        if not isinstance(payload, dict):
            raise BenchmarkDataError(
                f"{path}:{line_number}: incident must be an object"
            )
        case_id = str(
            record.get("case_id") or payload.get("incident_id") or
            f"line-{line_number}"
        )
        case_split = str(record.get("split", "test")) if wrapped else "test"
        source = str(record.get("source", "unspecified")) if wrapped else "unspecified"
        tags = record.get("tags", []) if wrapped else []
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise BenchmarkDataError(
                f"{path}:{line_number}: tags must be a list of strings"
            )
        if case_id in seen_ids:
            raise BenchmarkDataError(
                f"{path}:{line_number}: duplicate case_id '{case_id}'"
            )
        seen_ids.add(case_id)
        all_case_ids.append(case_id)

        try:
            incident = DictAdapter(payload).build_incident()
        except (IncidentPayloadError, KeyError, TypeError, ValueError) as exc:
            raise BenchmarkDataError(
                f"{path}:{line_number}: invalid incident: {exc}"
            ) from exc

        roots = _truth_roots(incident)
        fault_classes = _truth_fault_classes(incident)
        topology_nodes = set(incident.topology.elements)
        if not roots:
            raise BenchmarkDataError(
                f"{path}:{line_number}: benchmark case has no root-cause label"
            )
        unknown_roots = roots - topology_nodes
        if unknown_roots:
            raise BenchmarkDataError(
                f"{path}:{line_number}: ground-truth root(s) outside topology: "
                + ", ".join(sorted(unknown_roots))
            )
        if not fault_classes:
            raise BenchmarkDataError(
                f"{path}:{line_number}: benchmark case has no fault-class label"
            )

        if split is None or case_split == split:
            cases.append(BenchmarkCase(
                case_id=case_id,
                split=case_split,
                source=source,
                tags=list(tags),
                incident=incident,
            ))

    if not cases:
        requested = "all splits" if split is None else f"split '{split}'"
        raise BenchmarkDataError(f"benchmark contains no cases for {requested}")
    return BenchmarkDataset(
        path=str(path.resolve()),
        sha256=hashlib.sha256(raw).hexdigest(),
        cases=cases,
        all_case_ids=all_case_ids,
    )


def _wilson_interval(
    successes: int,
    total: int,
    confidence: float,
) -> List[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [max(0.0, centre - radius), min(1.0, centre + radius)]


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _paired_bootstrap_delta(
    candidate: Sequence[bool],
    baseline: Sequence[bool],
    samples: int,
    seed: int,
    confidence: float,
) -> Dict[str, Any]:
    if len(candidate) != len(baseline):
        raise ValueError("paired result vectors must have the same length")
    n = len(candidate)
    observed = (
        sum(int(x) - int(y) for x, y in zip(candidate, baseline)) / n
        if n else 0.0
    )
    rng = random.Random(seed)
    boot = []
    if n:
        deltas = [int(x) - int(y) for x, y in zip(candidate, baseline)]
        for _ in range(max(0, samples)):
            boot.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    tail = (1.0 - confidence) / 2.0
    interval = (
        [_percentile(boot, tail), _percentile(boot, 1.0 - tail)]
        if boot else [observed, observed]
    )

    candidate_only = sum(
        1 for x, y in zip(candidate, baseline) if x and not y
    )
    baseline_only = sum(
        1 for x, y in zip(candidate, baseline) if y and not x
    )
    discordant = candidate_only + baseline_only
    if discordant:
        smaller = min(candidate_only, baseline_only)
        tail_probability = sum(
            math.comb(discordant, k) for k in range(smaller + 1)
        ) / (2 ** discordant)
        mcnemar_p = min(1.0, 2.0 * tail_probability)
    else:
        mcnemar_p = 1.0
    return {
        "delta": observed,
        "confidence_interval": interval,
        "candidate_only_correct": candidate_only,
        "baseline_only_correct": baseline_only,
        "mcnemar_exact_p": mcnemar_p,
    }


def _prediction(
    root: str,
    fault_class: str,
    roots: Optional[Iterable[str]] = None,
    accepted: bool = True,
    confidence: float = 0.0,
    latency_ms: float = 0.0,
) -> Dict[str, Any]:
    predicted_roots = sorted({value for value in (roots or [root]) if value})
    return {
        "root": root,
        "fault_class": fault_class,
        "roots": predicted_roots,
        "accepted": bool(accepted),
        "confidence": float(confidence),
        "latency_ms": float(latency_ms),
    }


def _wilson_lower_bound(
    successes: int,
    total: int,
    confidence: float,
) -> float:
    if total <= 0:
        return -1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return max(0.0, centre - radius)


def _ranking_feature_key(
    feature: str,
    source: str,
    candidate: Mapping[str, Any],
) -> tuple:
    root = str(candidate.get("root", ""))
    fault_class = str(candidate.get("fault_class", ""))
    rank = int(candidate.get("rank", 999))
    if feature == "source_root_fault":
        return (source, root, fault_class)
    if feature == "source_root":
        return (source, root)
    if feature == "source_rank":
        return (source, rank)
    raise ValueError(f"unknown reranker feature: {feature}")


def _logit(value: float) -> float:
    clipped = max(1e-6, min(1.0 - 1e-6, value))
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass
class ProfileRerankerSelection:
    candidate: Dict[str, Any]
    selected_by: str
    trust_score: float
    support: int
    calibration_accuracy: float
    rationale: str


@dataclass
class ProfileRerankerPolicy:
    """Calibration-only reranker for TELCO-MARCO's metric shortlist.

    Public RCAEval metric traces often put the true root in TELCO-MARCO's
    top-k shortlist even when top-1 is wrong. This policy learns, on the
    calibration split only, which shortlist candidates are reliable by source,
    root, fault class, and rank. It then reselects one root from the held-out
    shortlist while preserving automation abstention for metric-only evidence.
    """

    top_k: int
    min_support: int
    reliability_confidence: float
    feature_order: Sequence[str]
    scoring_mode: str
    beta: float
    rank_penalty: float
    counts: Dict[tuple, Dict[str, int]]
    prior_correct: int
    prior_total: int

    def _feature_counts(
        self,
        feature: str,
        source: str,
        candidate: Mapping[str, Any],
    ) -> Dict[str, int]:
        return self.counts.get(
            (feature, _ranking_feature_key(feature, source, candidate)),
            {"correct": 0, "total": 0},
        )

    def _candidate_feature_scores(
        self,
        source: str,
        candidate: Mapping[str, Any],
    ) -> List[tuple]:
        scores = []
        for feature in self.feature_order:
            counts = self._feature_counts(feature, source, candidate)
            if counts["total"] < self.min_support:
                continue
            accuracy = counts["correct"] / counts["total"]
            scores.append((
                _wilson_lower_bound(
                    counts["correct"],
                    counts["total"],
                    self.reliability_confidence,
                ),
                accuracy,
                counts["total"],
                feature,
            ))
        return scores

    def _candidate_score(
        self,
        source: str,
        candidate: Mapping[str, Any],
    ) -> tuple:
        rank = int(candidate.get("rank", 999))
        confidence = float(candidate.get("confidence", 0.0))
        feature_scores = self._candidate_feature_scores(source, candidate)
        if self.scoring_mode == "max_wilson":
            core = max((score[0] for score in feature_scores), default=0.0)
            support = max((score[2] for score in feature_scores), default=0)
            accuracy = max((score[1] for score in feature_scores), default=0.0)
        elif self.scoring_mode == "sum_logodds":
            prior_rate = (
                (self.prior_correct + self.beta)
                / (self.prior_total + 2.0 * self.beta)
                if self.prior_total else 0.5
            )
            core = _logit(prior_rate)
            support = 0
            accuracy = 0.0
            for feature in self.feature_order:
                counts = self._feature_counts(feature, source, candidate)
                if counts["total"] < self.min_support:
                    continue
                posterior = (
                    (counts["correct"] + self.beta)
                    / (counts["total"] + 2.0 * self.beta)
                )
                core += _logit(posterior) - _logit(prior_rate)
                support += counts["total"]
                accuracy += posterior
            if support > 0:
                accuracy /= len(feature_scores) if feature_scores else 1
        else:
            raise ValueError(f"unknown reranker scoring_mode: {self.scoring_mode}")
        return (
            core - self.rank_penalty * max(0, rank - 1),
            accuracy,
            support,
            -rank,
            confidence,
        )

    def select(self, case: Mapping[str, Any]) -> ProfileRerankerSelection:
        source = str(case["source"])
        ranking = list(
            case["predictions"].get("telco_marco", {}).get("ranking", [])
        )
        if not ranking:
            fallback = case["predictions"]["telco_marco"]
            candidate = {
                "root": fallback["root"],
                "fault_class": fallback["fault_class"],
                "confidence": fallback.get("confidence", 0.0),
                "rank": 1,
            }
            return ProfileRerankerSelection(
                candidate=candidate,
                selected_by="telco_fallback",
                trust_score=0.0,
                support=0,
                calibration_accuracy=0.0,
                rationale="TELCO shortlist missing; fallback to TELCO top-1",
            )

        candidates = ranking[: self.top_k]
        selected = dict(max(
            candidates,
            key=lambda candidate: self._candidate_score(source, candidate),
        ))
        feature_scores = self._candidate_feature_scores(source, selected)
        if not feature_scores:
            return ProfileRerankerSelection(
                candidate=selected,
                selected_by="rank_fallback",
                trust_score=0.0,
                support=0,
                calibration_accuracy=0.0,
                rationale=(
                    "No supported calibration bucket for shortlist candidate; "
                    "fallback to original rank/confidence order"
                ),
            )
        if self.scoring_mode == "sum_logodds":
            raw_score, accuracy, support, _rank, _confidence = (
                self._candidate_score(source, selected)
            )
            trust_score = _sigmoid(raw_score)
            feature = "combined_logodds"
        else:
            trust_score, accuracy, support, feature = max(feature_scores)
        return ProfileRerankerSelection(
            candidate=selected,
            selected_by=feature,
            trust_score=trust_score,
            support=support,
            calibration_accuracy=accuracy,
            rationale=(
                "Calibration-only shortlist reranking using "
                f"{feature}, top_k={self.top_k}, "
                f"min_support={self.min_support}, "
                f"scoring_mode={self.scoring_mode}"
            ),
        )

    def summary(self) -> Dict[str, Any]:
        by_feature: Dict[str, Dict[str, Any]] = {
            feature: {
                "bucket_count": 0,
                "total": 0,
                "correct": 0,
            }
            for feature in self.feature_order
        }
        for (feature, _key), counts in self.counts.items():
            row = by_feature.setdefault(
                feature,
                {"bucket_count": 0, "total": 0, "correct": 0},
            )
            row["bucket_count"] += 1
            row["total"] += counts["total"]
            row["correct"] += counts["correct"]
        for row in by_feature.values():
            row["accuracy"] = (
                row["correct"] / row["total"] if row["total"] else 0.0
            )
        return {
            "method": PROFILE_RERANKER_METHOD,
            "selection_method": "calibration_only_shortlist_reranker",
            "top_k": self.top_k,
            "min_support": self.min_support,
            "reliability_confidence": self.reliability_confidence,
            "feature_order": list(self.feature_order),
            "scoring_mode": self.scoring_mode,
            "beta": self.beta,
            "rank_penalty": self.rank_penalty,
            "prior_accuracy": (
                self.prior_correct / self.prior_total
                if self.prior_total else 0.0
            ),
            "prior_correct": self.prior_correct,
            "prior_total": self.prior_total,
            "by_feature": by_feature,
        }


@dataclass
class FaultClassSelection:
    fault_class: str
    selected_by: str
    support: int
    calibration_rate: float
    trust_score: float
    rationale: str


@dataclass
class FaultClassCalibrationPolicy:
    """Calibration-only fault-class corrector for metric RCA experts.

    Public metric-only traces can rank roots accurately while confusing fault
    labels such as cpu/mem/disk. This policy learns, from calibration/history
    only, how each observable prediction pattern maps to the true fault class.
    It does not change the selected root and does not enable automation.
    """

    candidate_methods: Sequence[str]
    min_support: int
    reliability_confidence: float
    feature_order: Sequence[str]
    counts: Dict[tuple, Dict[str, int]]
    prior_counts: Dict[str, int]

    def _feature_keys(self, case: Mapping[str, Any]) -> List[tuple]:
        source = str(case["source"])
        predictions = case["predictions"]
        keys = []
        for method in self.candidate_methods:
            prediction = predictions[method]
            root = str(prediction.get("root", ""))
            fault_class = str(prediction.get("fault_class", ""))
            if "source_root_fault" in self.feature_order:
                keys.append((
                    "source_root_fault",
                    (source, root, fault_class),
                ))
            if "source_method_root_fault" in self.feature_order:
                keys.append((
                    "source_method_root_fault",
                    (source, method, root, fault_class),
                ))
            if "source_method_fault" in self.feature_order:
                keys.append((
                    "source_method_fault",
                    (source, method, fault_class),
                ))
        if "fault_signature" in self.feature_order:
            keys.append((
                "fault_signature",
                (
                    source,
                    tuple(
                        (
                            method,
                            str(predictions[method].get("fault_class", "")),
                        )
                        for method in self.candidate_methods
                    ),
                ),
            ))
        if "combined_signature" in self.feature_order:
            keys.append((
                "combined_signature",
                (
                    source,
                    tuple(
                        (
                            method,
                            str(predictions[method].get("root", "")),
                            str(predictions[method].get("fault_class", "")),
                        )
                        for method in self.candidate_methods
                    ),
                ),
            ))
        return keys

    def select(
        self,
        case: Mapping[str, Any],
        fallback_fault_class: str,
    ) -> FaultClassSelection:
        best = None
        for feature, key in self._feature_keys(case):
            by_fault = self.counts.get((feature, key), {})
            support = sum(by_fault.values())
            if support < self.min_support:
                continue
            for fault_class, count in by_fault.items():
                rate = count / support if support else 0.0
                trust = _wilson_lower_bound(
                    count,
                    support,
                    self.reliability_confidence,
                )
                score = (
                    rate,
                    trust,
                    count,
                    support,
                    -self.feature_order.index(feature),
                    fault_class,
                )
                if best is None or score > best[0]:
                    best = (score, fault_class, feature, support, rate, trust)
        if best is None:
            return FaultClassSelection(
                fault_class=fallback_fault_class,
                selected_by="fallback_selected_expert",
                support=0,
                calibration_rate=0.0,
                trust_score=0.0,
                rationale=(
                    "No supported fault-class calibration bucket; fallback to "
                    "the root arbiter's selected diagnostic expert."
                ),
            )
        _score, fault_class, feature, support, rate, trust = best
        return FaultClassSelection(
            fault_class=fault_class,
            selected_by=feature,
            support=support,
            calibration_rate=rate,
            trust_score=trust,
            rationale=(
                "Calibration-only fault-class correction using "
                f"{feature}, min_support={self.min_support}"
            ),
        )

    def summary(self) -> Dict[str, Any]:
        by_feature: Dict[str, Dict[str, Any]] = {
            feature: {
                "bucket_count": 0,
                "total": 0,
                "majority_correct": 0,
            }
            for feature in self.feature_order
        }
        for (feature, _key), by_fault in self.counts.items():
            row = by_feature.setdefault(
                feature,
                {"bucket_count": 0, "total": 0, "majority_correct": 0},
            )
            support = sum(by_fault.values())
            row["bucket_count"] += 1
            row["total"] += support
            row["majority_correct"] += max(by_fault.values(), default=0)
        for row in by_feature.values():
            row["majority_accuracy"] = (
                row["majority_correct"] / row["total"]
                if row["total"] else 0.0
            )
        total_prior = sum(self.prior_counts.values())
        return {
            "selection_method": "calibration_only_fault_class_corrector",
            "candidate_methods": list(self.candidate_methods),
            "min_support": self.min_support,
            "reliability_confidence": self.reliability_confidence,
            "feature_order": list(self.feature_order),
            "prior_distribution": {
                fault_class: count / total_prior
                for fault_class, count in sorted(self.prior_counts.items())
            } if total_prior else {},
            "prior_total": total_prior,
            "by_feature": by_feature,
        }


def _fit_fault_class_calibrator(
    calibration_cases: Sequence[Mapping[str, Any]],
    candidate_methods: Sequence[str],
    min_support: int = 2,
    reliability_confidence: float = 0.80,
    feature_order: Sequence[str] = FAULT_CLASS_FEATURES,
) -> FaultClassCalibrationPolicy:
    seed_policy = FaultClassCalibrationPolicy(
        candidate_methods=candidate_methods,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
        feature_order=feature_order,
        counts={},
        prior_counts={},
    )
    counts: Dict[tuple, Dict[str, int]] = {}
    prior_counts: Dict[str, int] = {}
    for case in calibration_cases:
        truth_faults = list(case["truth"]["fault_classes"])
        if not truth_faults:
            continue
        # Current public RE1 cases are single-fault. For concurrent cases, each
        # true class contributes one count so the policy stays conservative.
        for truth_fault in truth_faults:
            prior_counts[truth_fault] = prior_counts.get(truth_fault, 0) + 1
            for feature, key in seed_policy._feature_keys(case):
                row = counts.setdefault((feature, key), {})
                row[truth_fault] = row.get(truth_fault, 0) + 1
    return FaultClassCalibrationPolicy(
        candidate_methods=candidate_methods,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
        feature_order=feature_order,
        counts=counts,
        prior_counts=prior_counts,
    )


def _select_fault_class_feature_order_by_calibration(
    calibration_cases: Sequence[Mapping[str, Any]],
    candidate_methods: Sequence[str],
    min_support: int = 2,
    reliability_confidence: float = 0.80,
) -> Dict[str, Any]:
    """Rank fault-corrector feature families using calibration labels only.

    This is deliberately lighter than a winner-takes-all hyperparameter search:
    it keeps the same interpretable feature families but orders them by
    calibration majority reliability, so tie-breaking is auditable and no
    held-out labels are consulted.
    """
    policy = _fit_fault_class_calibrator(
        calibration_cases,
        candidate_methods=candidate_methods,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
        feature_order=FAULT_CLASS_FEATURES,
    )
    by_feature = policy.summary()["by_feature"]
    original_index = {
        feature: index for index, feature in enumerate(FAULT_CLASS_FEATURES)
    }
    selected_order = sorted(
        FAULT_CLASS_FEATURES,
        key=lambda feature: (
            by_feature.get(feature, {}).get("majority_accuracy", 0.0),
            by_feature.get(feature, {}).get("majority_correct", 0),
            by_feature.get(feature, {}).get("total", 0),
            -original_index[feature],
        ),
        reverse=True,
    )
    return {
        "selection_method": "calibration_support_ranking",
        "uses_heldout_test_labels": False,
        "selected_feature_order": selected_order,
        "candidate_features": list(FAULT_CLASS_FEATURES),
        "min_support": min_support,
        "reliability_confidence": reliability_confidence,
        "scores": by_feature,
        "reason": (
            "feature order ranked by calibration majority accuracy and support; "
            "held-out labels are not used"
        ),
    }


def _fit_profile_reranker(
    calibration_cases: Sequence[Mapping[str, Any]],
    top_k: int = 3,
    min_support: int = 2,
    reliability_confidence: float = 0.80,
    feature_order: Sequence[str] = PROFILE_RERANKER_FEATURES,
    scoring_mode: str = "max_wilson",
    beta: float = 1.0,
    rank_penalty: float = 0.0,
) -> ProfileRerankerPolicy:
    counts: Dict[tuple, Dict[str, int]] = {}
    prior_correct = 0
    prior_total = 0
    for case in calibration_cases:
        source = str(case["source"])
        truth_roots = set(case["truth"]["roots"])
        ranking = case["predictions"].get("telco_marco", {}).get("ranking", [])
        for candidate in list(ranking)[:top_k]:
            correct = int(str(candidate.get("root", "")) in truth_roots)
            prior_correct += correct
            prior_total += 1
            for feature in feature_order:
                key = (feature, _ranking_feature_key(feature, source, candidate))
                row = counts.setdefault(key, {"correct": 0, "total": 0})
                row["correct"] += correct
                row["total"] += 1
    return ProfileRerankerPolicy(
        top_k=top_k,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
        feature_order=feature_order,
        scoring_mode=scoring_mode,
        beta=beta,
        rank_penalty=rank_penalty,
        counts=counts,
        prior_correct=prior_correct,
        prior_total=prior_total,
    )


def _profile_reranker_candidate_configs() -> List[Dict[str, Any]]:
    base_features = list(PROFILE_RERANKER_FEATURES)
    configs = [{
        "name": "legacy_max_wilson_top3",
        "top_k": 3,
        "min_support": 2,
        "reliability_confidence": 0.80,
        "feature_order": base_features,
        "scoring_mode": "max_wilson",
        "beta": 1.0,
        "rank_penalty": 0.0,
    }]
    for top_k in (3, 5):
        for min_support in (1, 2):
            for beta in (0.5, 1.0):
                for rank_penalty in (0.0, 0.1):
                    configs.append({
                        "name": (
                            "combined_logodds_"
                            f"top{top_k}_ms{min_support}_"
                            f"b{beta}_rp{rank_penalty}"
                        ),
                        "top_k": top_k,
                        "min_support": min_support,
                        "reliability_confidence": 0.80,
                        "feature_order": base_features,
                        "scoring_mode": "sum_logodds",
                        "beta": beta,
                        "rank_penalty": rank_penalty,
                    })
    return configs


def _select_profile_reranker_by_calibration_cv(
    calibration_cases: Sequence[Mapping[str, Any]],
    seed: int,
    folds: int = PROFILE_RERANKER_SELECTION_FOLDS,
) -> Dict[str, Any]:
    if len(calibration_cases) < 4:
        selected = _profile_reranker_candidate_configs()[0]
        return {
            "selection_method": "calibration_cv",
            "selected_config": selected,
            "candidate_count": 1,
            "folds": 0,
            "scores": {},
            "reason": "too few calibration cases for inner validation",
        }
    effective_folds = min(folds, len(calibration_cases))
    scores: Dict[str, Dict[str, Any]] = {}
    configs = _profile_reranker_candidate_configs()
    for config in configs:
        row = scores.setdefault(config["name"], {
            "correct": 0,
            "total": 0,
            "diagnostic_root_accuracy": 0.0,
            "config": config,
        })
        for fold in range(effective_folds):
            train_cases = [
                case for case in calibration_cases
                if _case_fold(case, effective_folds, seed + 17) != fold
            ]
            validation_cases = [
                case for case in calibration_cases
                if _case_fold(case, effective_folds, seed + 17) == fold
            ]
            if not train_cases or not validation_cases:
                continue
            policy = _fit_profile_reranker(
                train_cases,
                top_k=config["top_k"],
                min_support=config["min_support"],
                reliability_confidence=config["reliability_confidence"],
                feature_order=config["feature_order"],
                scoring_mode=config["scoring_mode"],
                beta=config["beta"],
                rank_penalty=config["rank_penalty"],
            )
            for case in validation_cases:
                selection = policy.select(case)
                row["correct"] += int(
                    str(selection.candidate.get("root", ""))
                    in set(case["truth"]["roots"])
                )
                row["total"] += 1
        row["diagnostic_root_accuracy"] = (
            row["correct"] / row["total"] if row["total"] else 0.0
        )
    selected_name = max(
        scores,
        key=lambda name: (
            scores[name]["diagnostic_root_accuracy"],
            scores[name]["correct"],
            1 if scores[name]["config"]["scoring_mode"] == "sum_logodds" else 0,
            scores[name]["config"]["min_support"],
            -scores[name]["config"]["top_k"],
            name,
        ),
    )
    return {
        "selection_method": "calibration_cv",
        "selected_config": scores[selected_name]["config"],
        "candidate_count": len(configs),
        "folds": effective_folds,
        "scores": scores,
        "reason": (
            "selected by inner cross-validation on calibration split only"
        ),
    }


def _inject_profile_reranker_predictions(
    artifact: Dict[str, Any],
    policy: ProfileRerankerPolicy,
    confidence: float,
) -> Dict[str, Any]:
    rows = []
    selected_by_counts: Dict[str, int] = {}
    selected_rank_counts: Dict[str, int] = {}
    for case in artifact["cases"]:
        selection = policy.select(case)
        candidate = selection.candidate
        rank = int(candidate.get("rank", 999))
        prediction = _prediction(
            root=str(candidate.get("root", "")),
            fault_class=str(candidate.get("fault_class", "")),
            roots=[str(candidate.get("root", ""))],
            accepted=False,
            confidence=float(candidate.get("confidence", 0.0)),
            latency_ms=float(
                case["predictions"].get("telco_marco", {}).get(
                    "latency_ms", 0.0
                )
            ),
        )
        prediction["reranker_selected_by"] = selection.selected_by
        prediction["reranker_trust_score"] = selection.trust_score
        prediction["reranker_support"] = selection.support
        prediction["reranker_calibration_accuracy"] = (
            selection.calibration_accuracy
        )
        prediction["reranker_rationale"] = selection.rationale
        prediction["reranker_rank"] = rank
        scored = _score_prediction(
            prediction,
            set(case["truth"]["roots"]),
            set(case["truth"]["fault_classes"]),
        )
        case["predictions"][PROFILE_RERANKER_METHOD] = scored
        rows.append(scored)
        selected_by_counts[selection.selected_by] = (
            selected_by_counts.get(selection.selected_by, 0) + 1
        )
        rank_key = str(rank)
        selected_rank_counts[rank_key] = selected_rank_counts.get(rank_key, 0) + 1
    artifact["metrics"][PROFILE_RERANKER_METHOD] = _aggregate_method(
        rows, confidence
    )
    return {
        "selected_by_counts": selected_by_counts,
        "selected_rank_counts": selected_rank_counts,
    }


def _shortlist_recall_audit(
    cases: Sequence[Mapping[str, Any]],
    method: str = "telco_marco",
    top_ks: Sequence[int] = (1, 2, 3, 5),
) -> Dict[str, Any]:
    """Post-hoc audit for whether the true root is present in a shortlist.

    This audit uses held-out labels only for reporting. It is deliberately kept
    separate from reranker fitting/selection so the artifact can defend the
    motivation for reranking without leaking test labels into the decision rule.
    """

    def _empty_row() -> Dict[str, Any]:
        return {
            str(k): {"hits": 0, "total": 0, "recall": 0.0}
            for k in top_ks
        }

    overall = _empty_row()
    by_source: Dict[str, Dict[str, Any]] = {}
    for case in cases:
        source = str(case["source"])
        source_row = by_source.setdefault(source, _empty_row())
        truth_roots = set(case["truth"]["roots"])
        prediction = case["predictions"].get(method, {})
        ranking = list(prediction.get("ranking", []))
        if not ranking and prediction.get("root"):
            ranking = [{"root": prediction["root"], "rank": 1}]
        ranked_roots = [str(candidate.get("root", "")) for candidate in ranking]
        for k in top_ks:
            key = str(k)
            hit = bool(set(ranked_roots[:k]) & truth_roots)
            for row in (overall[key], source_row[key]):
                row["hits"] += int(hit)
                row["total"] += 1

    for rows in [overall, *by_source.values()]:
        for row in rows.values():
            row["recall"] = row["hits"] / row["total"] if row["total"] else 0.0

    return {
        "method": method,
        "purpose": (
            "Post-hoc held-out audit explaining reranker headroom; labels are "
            "not used for reranker fitting or arbiter selection."
        ),
        "top_ks": list(top_ks),
        "overall": overall,
        "by_source": by_source,
    }


def load_external_predictions(
    paths: Sequence[Union[str, Path]],
    expected_case_ids: Iterable[str],
    allowed_case_ids: Optional[Iterable[str]] = None,
) -> tuple:
    """Load complete, case-aligned predictions from external/SOTA methods.

    Each JSONL record must contain ``case_id``, ``method``, ``root`` (or
    ``roots``), and may include ``fault_class``, ``accepted``, ``confidence``,
    and ``latency_ms``. Every imported method must predict every selected case;
    partial files fail closed to prevent accidental cherry-picking.
    """
    expected = set(expected_case_ids)
    allowed = set(allowed_case_ids or expected)
    predictions: Dict[str, Dict[str, Dict[str, Any]]] = {}
    manifests = []
    for path_value in paths:
        path = Path(path_value)
        try:
            raw = path.read_bytes()
        except FileNotFoundError as exc:
            raise BenchmarkDataError(
                f"prediction file not found: {path}"
            ) from exc
        except OSError as exc:
            raise BenchmarkDataError(
                f"cannot read prediction file {path}: {exc}"
            ) from exc
        manifests.append({
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        for line_number, raw_line in enumerate(
            raw.decode("utf-8").splitlines(), 1
        ):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BenchmarkDataError(
                    f"{path}:{line_number}: invalid prediction JSON"
                ) from exc
            if not isinstance(record, dict):
                raise BenchmarkDataError(
                    f"{path}:{line_number}: prediction must be an object"
                )
            method = str(record.get("method", "")).strip()
            case_id = str(record.get("case_id", "")).strip()
            if not method or not case_id:
                raise BenchmarkDataError(
                    f"{path}:{line_number}: method and case_id are required"
                )
            if case_id not in allowed:
                raise BenchmarkDataError(
                    f"{path}:{line_number}: case_id '{case_id}' is not in "
                    "the benchmark dataset"
                )
            if case_id not in expected:
                # A prediction artifact may cover all dataset splits while this
                # run scores only one held-out split.
                continue
            method_predictions = predictions.setdefault(method, {})
            if case_id in method_predictions:
                raise BenchmarkDataError(
                    f"{path}:{line_number}: duplicate prediction for "
                    f"method='{method}', case_id='{case_id}'"
                )
            roots = record.get("roots", [])
            if roots is None:
                roots = []
            if not isinstance(roots, list) or any(
                not isinstance(root, str) for root in roots
            ):
                raise BenchmarkDataError(
                    f"{path}:{line_number}: roots must be a list of strings"
                )
            root = str(record.get("root", "")).strip()
            if not root and roots:
                root = roots[0]
            accepted = record.get("accepted")
            if accepted is None:
                accepted = bool(root or roots)
            method_predictions[case_id] = _prediction(
                root=root,
                fault_class=str(record.get("fault_class", "")).strip(),
                roots=roots or [root],
                accepted=bool(accepted),
                confidence=float(record.get("confidence", 0.0)),
                latency_ms=float(record.get("latency_ms", 0.0)),
            )

    for method, method_predictions in predictions.items():
        missing = expected - set(method_predictions)
        if missing:
            preview = ", ".join(sorted(missing)[:5])
            raise BenchmarkDataError(
                f"external method '{method}' is missing {len(missing)} "
                f"selected case(s): {preview}"
            )
    return predictions, manifests


def _run_telco_marco(
    incident: Incident,
    backend: Optional[LLMBackend],
) -> Dict[str, Any]:
    started = time.perf_counter()
    result = EDGAROrchestrator(
        llm_backend=backend or MockLLM(),
        strict_llm=False,
    ).run(incident)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    verdict = result.verdict
    root = ""
    fault_class = ""
    confidence = 0.0
    if verdict and verdict.chosen_hypothesis_id:
        chosen = result.blackboard.hypotheses[verdict.chosen_hypothesis_id]
        root = chosen.root_node
        fault_class = chosen.fault_class
        confidence = verdict.confidence
    root_set = result.blackboard.root_cause_set
    roots = (
        [component.root_node for component in root_set.components]
        if root_set and root_set.components else [root]
    )
    prediction = _prediction(
        root=root,
        fault_class=fault_class,
        roots=roots,
        accepted=bool(verdict and verdict.accepted),
        confidence=confidence,
        latency_ms=elapsed_ms,
    )
    ranking = []
    seen_roots = set()
    for hypothesis in result.blackboard.ranked_hypotheses():
        if hypothesis.root_node in seen_roots:
            continue
        seen_roots.add(hypothesis.root_node)
        ranking.append({
            "rank": len(ranking) + 1,
            "root": hypothesis.root_node,
            "fault_class": hypothesis.fault_class,
            "confidence": hypothesis.confidence,
            "verified": hypothesis.verified,
            "uncertainty": hypothesis.uncertainty,
        })
    prediction["ranking"] = ranking
    return prediction


def _score_prediction(
    prediction: Dict[str, Any],
    truth_roots: set[str],
    truth_fault_classes: set[str],
) -> Dict[str, Any]:
    predicted_roots = set(prediction["roots"])
    root_correct = bool(prediction["root"] in truth_roots)
    exact_root_set_correct = predicted_roots == truth_roots
    fault_class_correct = prediction["fault_class"] in truth_fault_classes
    root_and_fault_correct = bool(root_correct and fault_class_correct)
    # Automation is safe only if the complete root set is correct. A partial
    # single-root answer to a concurrent incident therefore counts as unsafe.
    accepted_correct = bool(prediction["accepted"] and exact_root_set_correct)
    unsafe_accept = bool(prediction["accepted"] and not exact_root_set_correct)
    return {
        **prediction,
        "root_correct": root_correct,
        "fault_class_correct": fault_class_correct,
        "root_and_fault_correct": root_and_fault_correct,
        "exact_root_set_correct": exact_root_set_correct,
        "accepted_correct": accepted_correct,
        "unsafe_accept": unsafe_accept,
    }


def _aggregate_method(
    rows: Sequence[Dict[str, Any]],
    confidence: float,
) -> Dict[str, Any]:
    total = len(rows)
    accepted = sum(bool(row["accepted"]) for row in rows)
    accepted_correct = sum(bool(row["accepted_correct"]) for row in rows)
    root_hits = sum(bool(row["root_correct"]) for row in rows)
    fault_hits = sum(bool(row["fault_class_correct"]) for row in rows)
    root_fault_hits = sum(bool(row["root_and_fault_correct"]) for row in rows)
    exact_hits = sum(bool(row["exact_root_set_correct"]) for row in rows)
    unsafe = sum(bool(row["unsafe_accept"]) for row in rows)

    def rate(value: int, denominator: int = total) -> float:
        return value / denominator if denominator else 0.0

    return {
        "n": total,
        "diagnostic_root_accuracy": rate(root_hits),
        "diagnostic_root_accuracy_ci": _wilson_interval(
            root_hits, total, confidence
        ),
        "fault_class_accuracy": rate(fault_hits),
        "fault_class_accuracy_ci": _wilson_interval(
            fault_hits, total, confidence
        ),
        "root_and_fault_accuracy": rate(root_fault_hits),
        "root_and_fault_accuracy_ci": _wilson_interval(
            root_fault_hits, total, confidence
        ),
        "exact_root_set_accuracy": rate(exact_hits),
        "exact_root_set_accuracy_ci": _wilson_interval(
            exact_hits, total, confidence
        ),
        "automation_coverage": rate(accepted),
        "automation_coverage_ci": _wilson_interval(
            accepted, total, confidence
        ),
        "accepted_precision": rate(accepted_correct, accepted),
        "accepted_precision_ci": _wilson_interval(
            accepted_correct, accepted, confidence
        ),
        "unsafe_acceptance_rate": rate(unsafe),
        "unsafe_acceptance_rate_ci": _wilson_interval(
            unsafe, total, confidence
        ),
        "mean_latency_ms": (
            sum(float(row["latency_ms"]) for row in rows) / total
            if total else 0.0
        ),
        "accepted": accepted,
        "unsafe_accepts": unsafe,
    }


def run_dataset_benchmark(
    dataset_path: Union[str, Path],
    split: Optional[str] = "test",
    output_path: Optional[Union[str, Path]] = None,
    backend: Optional[LLMBackend] = None,
    include_direct_llm: bool = False,
    bootstrap_samples: int = 1000,
    seed: int = 7,
    confidence: float = 0.95,
    prediction_paths: Optional[Sequence[Union[str, Path]]] = None,
    include_baselines: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all deterministic baselines and TELCO-MARCO on a JSONL dataset."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    explicit_baseline_selection = bool(include_baselines)
    requested_baselines = [
        value.strip() for value in (include_baselines or []) if value.strip()
    ]
    if include_direct_llm and "direct_llm" not in requested_baselines:
        requested_baselines.append("direct_llm")
    requested_llm_baselines = [
        name for name in requested_baselines if name in LLM_BASELINE_METHODS
    ]
    if requested_llm_baselines and (backend is None or isinstance(backend, MockLLM)):
        raise ValueError("direct-LLM baseline requires a real LLM backend")

    dataset = load_benchmark_jsonl(dataset_path, split=split)
    external_predictions, prediction_manifests = load_external_predictions(
        prediction_paths or [],
        (case.case_id for case in dataset.cases),
        dataset.all_case_ids,
    )
    deterministic_methods = {
        name: function for name, function in METHODS.items()
        if name != "telco_marco"
    }
    if explicit_baseline_selection:
        unknown = (
            set(requested_baselines)
            - set(deterministic_methods)
            - LLM_BASELINE_METHODS
        )
        if unknown:
            raise ValueError(
                "unknown baseline(s): " + ", ".join(sorted(unknown))
            )
        baseline_methods = {
            name: deterministic_methods[name]
            for name in requested_baselines
            if name in deterministic_methods
        }
    else:
        baseline_methods = deterministic_methods
    reserved = set(baseline_methods) | {"telco_marco", "direct_llm"}
    reserved |= LLM_BASELINE_METHODS
    collisions = reserved & set(external_predictions)
    if collisions:
        raise BenchmarkDataError(
            "external prediction method name collides with built-in method(s): "
            + ", ".join(sorted(collisions))
        )
    method_names = (
        list(baseline_methods)
        + sorted(external_predictions)
        + requested_llm_baselines
        + ["telco_marco"]
    )

    per_method: Dict[str, List[Dict[str, Any]]] = {
        name: [] for name in method_names
    }
    case_rows = []
    for case in dataset.cases:
        truth_roots = _truth_roots(case.incident)
        truth_fault_classes = _truth_fault_classes(case.incident)
        predictions: Dict[str, Dict[str, Any]] = {}

        for name, function in baseline_methods.items():
            inference_incident = _inference_view(case.incident)
            started = time.perf_counter()
            root, fault_class = function(inference_incident)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            accepted = bool(root and root != "UNKNOWN")
            predictions[name] = _prediction(
                root=root,
                fault_class=fault_class,
                accepted=accepted,
                latency_ms=elapsed_ms,
            )

        for name, by_case in external_predictions.items():
            predictions[name] = by_case[case.case_id]

        for llm_method in requested_llm_baselines:
            from telco_marco.llm.rca_baseline import (
                predict_cot_llm,
                predict_direct_llm,
                predict_react_single_agent,
            )
            predictors = {
                "direct_llm": predict_direct_llm,
                "cot_llm": predict_cot_llm,
                "react_single_agent": predict_react_single_agent,
            }
            inference_incident = _inference_view(case.incident)
            started = time.perf_counter()
            try:
                direct = predictors[llm_method](inference_incident, backend)
            except Exception as exc:
                raise LLMRequestError(
                    f"{llm_method} baseline failed for case '{case.case_id}': {exc}"
                ) from exc
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            predictions[llm_method] = _prediction(
                root=direct.root_node,
                fault_class=direct.fault_class,
                accepted=not direct.abstained,
                confidence=direct.confidence,
                latency_ms=elapsed_ms,
            )

        predictions["telco_marco"] = _run_telco_marco(
            _inference_view(case.incident), backend
        )
        scored = {
            name: _score_prediction(
                prediction, truth_roots, truth_fault_classes
            )
            for name, prediction in predictions.items()
        }
        for name, result in scored.items():
            per_method[name].append(result)
        case_rows.append({
            "case_id": case.case_id,
            "split": case.split,
            "source": case.source,
            "tags": case.tags,
            "truth": {
                "roots": sorted(truth_roots),
                "fault_classes": sorted(truth_fault_classes),
            },
            "predictions": scored,
        })

    aggregates = {
        name: _aggregate_method(rows, confidence)
        for name, rows in per_method.items()
    }
    source_indexes: Dict[str, List[int]] = {}
    suite_indexes: Dict[str, List[int]] = {}
    for index, case in enumerate(dataset.cases):
        source_indexes.setdefault(case.source, []).append(index)
        source_parts = case.source.split("-")
        suite = (
            source_parts[1]
            if len(source_parts) >= 3
            and source_parts[0] == "RCAEval"
            and source_parts[1] in {"RE1", "RE2", "RE3"}
            else case.source
        )
        suite_indexes.setdefault(suite, []).append(index)

    def aggregate_groups(groups: Mapping[str, Sequence[int]]) -> Dict[str, Any]:
        return {
            group: {
                method: _aggregate_method(
                    [per_method[method][index] for index in indexes],
                    confidence,
                )
                for method in method_names
            }
            for group, indexes in groups.items()
        }

    metrics_by_source = aggregate_groups(source_indexes)
    metrics_by_suite = aggregate_groups(suite_indexes)
    comparisons = {}
    candidate_root = [
        bool(row["root_correct"]) for row in per_method["telco_marco"]
    ]
    candidate_exact = [
        bool(row["exact_root_set_correct"]) for row in per_method["telco_marco"]
    ]
    candidate_fault = [
        bool(row["fault_class_correct"]) for row in per_method["telco_marco"]
    ]
    candidate_root_fault = [
        bool(row["root_and_fault_correct"])
        for row in per_method["telco_marco"]
    ]
    for index, name in enumerate(method_names):
        if name == "telco_marco":
            continue
        comparisons[name] = {
            "diagnostic_root_accuracy": _paired_bootstrap_delta(
                candidate_root,
                [bool(row["root_correct"]) for row in per_method[name]],
                bootstrap_samples,
                seed + index * 101,
                confidence,
            ),
            "exact_root_set_accuracy": _paired_bootstrap_delta(
                candidate_exact,
                [
                    bool(row["exact_root_set_correct"])
                    for row in per_method[name]
                ],
                bootstrap_samples,
                seed + index * 101 + 1,
                confidence,
            ),
            "fault_class_accuracy": _paired_bootstrap_delta(
                candidate_fault,
                [
                    bool(row["fault_class_correct"])
                    for row in per_method[name]
                ],
                bootstrap_samples,
                seed + index * 101 + 2,
                confidence,
            ),
            "root_and_fault_accuracy": _paired_bootstrap_delta(
                candidate_root_fault,
                [
                    bool(row["root_and_fault_correct"])
                    for row in per_method[name]
                ],
                bootstrap_samples,
                seed + index * 101 + 3,
                confidence,
            ),
        }

    split_counts: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    for case in dataset.cases:
        split_counts[case.split] = split_counts.get(case.split, 0) + 1
        source_counts[case.source] = source_counts.get(case.source, 0) + 1
    artifact = {
        "protocol": {
            "name": "TELCO-MARCO external benchmark protocol",
            "version": "1.0",
            "software_version": __version__,
            "python_version": platform.python_version(),
            "label_isolation": True,
                "llm_backend": {
                    "provider": getattr(backend, "name", "mock"),
                    "model": getattr(backend, "model", "deterministic"),
                    "direct_llm_included": "direct_llm" in requested_llm_baselines,
                    "included_baselines": list(method_names),
                },
            "confidence": confidence,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": seed,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "external_prediction_files": prediction_manifests,
        },
        "dataset": {
            "path": dataset.path,
            "sha256": dataset.sha256,
            "selected_split": split,
            "case_count": len(dataset.cases),
            "split_counts": split_counts,
            "source_counts": source_counts,
        },
        "metrics": aggregates,
        "metrics_by_source": metrics_by_source,
        "metrics_by_suite": metrics_by_suite,
        "paired_comparisons_vs_telco_marco": comparisons,
        "cases": case_rows,
    }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(artifact, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(
        "\nExternal dataset benchmark"
        f" · cases={len(dataset.cases)} split={split or 'all'}"
        f" confidence={confidence*100:.1f}%\n"
    )
    print(
        f"{'method':<20}{'root acc':>11}{'fault acc':>11}{'root+fault':>12}"
        f"{'root-set':>11}"
        f"{'coverage':>11}{'precision':>11}{'unsafe':>10}"
    )
    print("-" * 97)
    for name in method_names:
        row = aggregates[name]
        print(
            f"{name:<20}"
            f"{row['diagnostic_root_accuracy']*100:>10.1f}%"
            f"{row['fault_class_accuracy']*100:>10.1f}%"
            f"{row['root_and_fault_accuracy']*100:>11.1f}%"
            f"{row['exact_root_set_accuracy']*100:>10.1f}%"
            f"{row['automation_coverage']*100:>10.1f}%"
            f"{row['accepted_precision']*100:>10.1f}%"
            f"{row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
    print(f"\nDataset SHA-256: {dataset.sha256}")
    print("Label isolation: enabled (ground truth stripped before inference)")
    if output_path is not None:
        print(f"Artifact: {Path(output_path).resolve()}")
    print()
    return artifact


def _pricing_for(
    pricing: Optional[Mapping[str, Any]],
    provider: str,
    model: str,
) -> Dict[str, float]:
    if not pricing:
        return {}
    keys = [f"{provider}:{model}", model, provider]
    for key in keys:
        value = pricing.get(key)
        if isinstance(value, Mapping):
            return {
                "input_per_1m": float(
                    value.get("input_per_1m")
                    or value.get("prompt_per_1m")
                    or 0.0
                ),
                "output_per_1m": float(
                    value.get("output_per_1m")
                    or value.get("completion_per_1m")
                    or 0.0
                ),
            }
    return {}


def _llm_matrix_error(exc: Exception) -> str:
    """Return an artifact-safe provider error message."""
    message = str(exc)
    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "<redacted>")
    return message[:500]


def run_llm_matrix(
    dataset_path: Union[str, Path],
    providers: Sequence[tuple[str, Optional[str]]],
    backend_factory: Callable[[str, Optional[str]], LLMBackend],
    split: Optional[str] = "test",
    case_limit: int = 30,
    output_path: Optional[Union[str, Path]] = None,
    pricing: Optional[Mapping[str, Any]] = None,
    confidence: float = 0.95,
    seed: int = 7,
    continue_on_error: bool = False,
) -> Dict[str, Any]:
    """Run TELCO-MARCO with real/fake providers on the same bounded case set."""
    if case_limit <= 0:
        raise ValueError("case_limit must be positive")
    dataset = load_benchmark_jsonl(dataset_path, split=split)
    selected_cases = sorted(dataset.cases, key=lambda case: case.case_id)[:case_limit]
    if not selected_cases:
        raise BenchmarkDataError("LLM matrix selected no cases")

    case_rows = []
    provider_summaries = {}
    generated_at = datetime.now(timezone.utc).isoformat()

    def build_artifact(status: str) -> Dict[str, Any]:
        return {
            "protocol": {
                "name": "TELCO-MARCO LLM provider matrix",
                "version": "1.0",
                "software_version": __version__,
                "label_isolation": True,
                "case_limit": case_limit,
                "confidence": confidence,
                "seed": seed,
                "generated_at": generated_at,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "pricing_configured": bool(pricing),
                "continue_on_error": bool(continue_on_error),
                "orchestration_scope": (
                    "diagnosis_gvl_single_iteration_no_debate_action_brief"
                ),
                "max_iterations": 1,
                "status": status,
            },
            "dataset": {
                "path": dataset.path,
                "sha256": dataset.sha256,
                "selected_split": split,
                "case_count": len(selected_cases),
            },
            "providers": provider_summaries,
            "cases": case_rows,
        }

    def persist(status: str) -> Dict[str, Any]:
        artifact = build_artifact(status)
        if output_path is not None:
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(artifact, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return artifact

    for provider, model in providers:
        raw_backend = backend_factory(provider, model)
        model_name = getattr(raw_backend, "model", model or "default")
        provider_key = f"{provider}:{model_name}"
        metered = MeteredLLM(
            raw_backend,
            pricing=_pricing_for(pricing, provider, str(model_name)),
            provider_key=provider_key,
        )
        rows = []
        provider_case_block = {
            "provider": provider_key,
            "cases": [],
        }
        case_rows.append(provider_case_block)
        gvl_submitted = gvl_rejected = guardrail_rejected = 0
        case_errors = 0

        def update_provider_summary() -> None:
            aggregate = _aggregate_method(rows, confidence)
            calls = metered.meter.calls
            prompt_tokens = metered.meter.prompt_tokens
            completion_tokens = metered.meter.completion_tokens
            cost = metered.meter.estimated_cost_usd
            n = len(rows)
            aggregate.update({
                "provider": provider,
                "model": str(model_name),
                "provider_key": provider_key,
                "calls": calls,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "tokens_per_incident": (
                    (prompt_tokens + completion_tokens) / n if n else 0.0
                ),
                "estimated_cost_usd": cost,
                "estimated_cost_per_incident_usd": cost / n if n else 0.0,
                "gvl_submitted": gvl_submitted,
                "gvl_rejected": gvl_rejected,
                "gvl_rejection_rate": (
                    gvl_rejected / gvl_submitted if gvl_submitted else 0.0
                ),
                "guardrail_rejected": guardrail_rejected,
                "guardrail_rejection_rate": (
                    guardrail_rejected / calls if calls else 0.0
                ),
                "completed_cases": n - case_errors,
                "case_errors": case_errors,
                "case_error_rate": case_errors / n if n else 0.0,
            })
            provider_summaries[provider_key] = aggregate

        for case in selected_cases:
            truth_roots = _truth_roots(case.incident)
            truth_fault_classes = _truth_fault_classes(case.incident)
            inference_incident = _inference_view(case.incident)
            started = time.perf_counter()
            result = None
            error_record: Optional[Dict[str, str]] = None
            try:
                result = EDGAROrchestrator(
                    llm_backend=metered,
                    strict_llm=False,
                    max_iterations=1,
                    enable_debate=False,
                    enable_action_llm=False,
                    enable_operator_brief=False,
                    enable_llm_evidence_planner=False,
                ).run(inference_incident)
            except Exception as exc:
                if not continue_on_error:
                    raise LLMRequestError(
                        f"LLM matrix provider '{provider_key}' failed for "
                        f"case '{case.case_id}': {exc}"
                    ) from exc
                error_record = {
                    "type": type(exc).__name__,
                    "message": _llm_matrix_error(exc),
                }
                case_errors += 1
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            root = ""
            fault_class = ""
            confidence_value = 0.0
            accepted = False
            if result is not None and result.verdict:
                verdict = result.verdict
                accepted = bool(verdict.accepted)
            else:
                verdict = None
            if (
                result is not None
                and verdict
                and verdict.chosen_hypothesis_id
            ):
                chosen = result.blackboard.hypotheses[verdict.chosen_hypothesis_id]
                root = chosen.root_node
                fault_class = chosen.fault_class
                confidence_value = verdict.confidence
            prediction = _prediction(
                root=root,
                fault_class=fault_class,
                accepted=accepted,
                confidence=confidence_value,
                latency_ms=elapsed_ms,
            )
            scored = _score_prediction(
                prediction,
                truth_roots,
                truth_fault_classes,
            )
            rows.append(scored)
            if result is not None:
                audit = result.blackboard.llm_usage_audit
                gvl_submitted += audit.gvl_submitted if audit else 0
                gvl_rejected += audit.gvl_rejected if audit else 0
                guardrail_rejected += audit.guardrail_rejected if audit else 0
            case_record = {
                "case_id": case.case_id,
                "root": root,
                "fault_class": fault_class,
                "accepted": scored["accepted"],
                "root_correct": scored["root_correct"],
                "fault_class_correct": scored["fault_class_correct"],
                "root_and_fault_correct": scored["root_and_fault_correct"],
                "unsafe_accept": scored["unsafe_accept"],
                "latency_ms": elapsed_ms,
            }
            if error_record is not None:
                case_record["error"] = error_record
            provider_case_block["cases"].append(case_record)
            update_provider_summary()
            persist("running")

    artifact = persist("complete")

    print(
        "\nLLM provider matrix"
        f" · cases={len(selected_cases)} split={split or 'all'}\n"
    )
    print(
        f"{'provider':<28}{'root acc':>11}{'fault acc':>11}"
        f"{'unsafe':>10}{'lat ms':>10}{'cost/inc':>12}{'GVL rej':>10}"
    )
    print("-" * 92)
    for provider_key, row in provider_summaries.items():
        print(
            f"{provider_key:<28}"
            f"{row['diagnostic_root_accuracy']*100:>10.1f}%"
            f"{row['fault_class_accuracy']*100:>10.1f}%"
            f"{row['unsafe_acceptance_rate']*100:>9.1f}%"
            f"{row['mean_latency_ms']:>10.1f}"
            f"{row['estimated_cost_per_incident_usd']:>12.6f}"
            f"{row['gvl_rejection_rate']*100:>9.1f}%"
        )
    if output_path is not None:
        print(f"\nArtifact: {Path(output_path).resolve()}")
    print()
    return artifact


def _case_fold(case: Mapping[str, Any], folds: int, seed: int) -> int:
    key = f"{case['source']}|{case['case_id']}|{seed}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def _select_arbiter_policy_by_calibration_cv(
    calibration_cases: Sequence[Mapping[str, Any]],
    candidate_methods: Sequence[str],
    min_support: int,
    reliability_confidence: float,
    seed: int,
    folds: int = 5,
) -> Dict[str, Any]:
    """Select the arbiter policy using calibration data only.

    This is an audit/anti-cherry-pick mechanism: the held-out test split is not
    consulted. The final arbiter is still refit on all calibration cases after
    the policy is selected.
    """
    if len(calibration_cases) < 4:
        fallback = "source_root_confidence"
        return {
            "selection_method": "calibration_cv",
            "selected_policy": fallback,
            "candidate_policies": list(ARBITER_POLICY_GRANULARITIES),
            "folds": 0,
            "scores": {},
            "reason": "too few calibration cases for inner validation",
        }

    effective_folds = min(folds, len(calibration_cases))
    scores: Dict[str, Dict[str, Any]] = {
        policy: {
            "correct": 0,
            "total": 0,
            "diagnostic_root_accuracy": 0.0,
        }
        for policy in ARBITER_POLICY_GRANULARITIES
    }
    for fold in range(effective_folds):
        train_cases = [
            case for case in calibration_cases
            if _case_fold(case, effective_folds, seed) != fold
        ]
        validation_cases = [
            case for case in calibration_cases
            if _case_fold(case, effective_folds, seed) == fold
        ]
        if not train_cases or not validation_cases:
            continue
        for policy_name in ARBITER_POLICY_GRANULARITIES:
            policy = ReliabilityArbiterAgent(
                candidate_methods=candidate_methods,
                policy_granularity=policy_name,
                min_support=min_support,
                reliability_confidence=reliability_confidence,
                prefer_method="telco_marco",
            ).fit(train_cases)
            for case in validation_cases:
                selected = policy.select(case).method
                scores[policy_name]["correct"] += int(
                    bool(case["predictions"][selected]["root_correct"])
                )
                scores[policy_name]["total"] += 1

    for policy_name, row in scores.items():
        row["diagnostic_root_accuracy"] = (
            row["correct"] / row["total"] if row["total"] else 0.0
        )

    # Conservative tie-breaker: if validation cannot distinguish two policies,
    # prefer the simpler routing rule because it is easier to defend.
    simplicity_rank = {
        policy_name: len(ARBITER_POLICY_GRANULARITIES) - index
        for index, policy_name in enumerate(ARBITER_POLICY_GRANULARITIES)
    }
    selected_policy = max(
        ARBITER_POLICY_GRANULARITIES,
        key=lambda policy_name: (
            scores[policy_name]["diagnostic_root_accuracy"],
            scores[policy_name]["correct"],
            simplicity_rank[policy_name],
        ),
    )
    return {
        "selection_method": "calibration_cv",
        "selected_policy": selected_policy,
        "candidate_policies": list(ARBITER_POLICY_GRANULARITIES),
        "folds": effective_folds,
        "scores": scores,
        "reason": "selected by inner cross-validation on calibration split only",
    }


def run_calibrated_metric_arbiter(
    dataset_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    backend: Optional[LLMBackend] = None,
    calibration_split: str = "calibration",
    test_split: str = "test",
    bootstrap_samples: int = 1000,
    seed: int = 7,
    confidence: float = 0.95,
    prediction_paths: Optional[Sequence[Union[str, Path]]] = None,
    candidate_methods: Optional[Sequence[str]] = None,
    policy_granularity: str = "source_root_confidence",
    min_support: int = 2,
    reliability_confidence: float = 0.80,
) -> Dict[str, Any]:
    """Train a reliability-calibrated expert arbiter on calibration cases.

    The arbiter is intentionally simple and auditable. It estimates candidate
    method reliability on calibration cases, then freezes the trust policy on
    the held-out test split. ``policy_granularity='source'`` picks one expert
    per dataset source. ``'source_root'`` is more selective: for each test case
    and candidate method it looks up calibration reliability for the pair
    (dataset source, method-predicted root), falling back to source-level
    reliability if support is sparse. ``'source_confidence'`` calibrates each
    method's confidence buckets per source. ``'source_root_confidence'`` lets
    each method use the stronger supported source-root or source-confidence
    reliability bucket. The chosen expert supplies the diagnostic root ranking;
    a separate calibration-only fault-class corrector can adjust the fault label
    from observed expert prediction patterns. The arbiter still keeps
    metric-only automation disabled by setting ``accepted=False``. In operator
    deployments, ``source`` can map to a telco domain, vendor, region,
    telemetry stream, or specialist RCA tool.
    """
    requested_policy_granularity = policy_granularity
    if policy_granularity not in {
        *ARBITER_POLICY_GRANULARITIES,
        "auto",
    }:
        raise ValueError(
            "policy_granularity must be 'source', 'source_root', "
            "'source_confidence', 'source_root_confidence', or 'auto'"
        )
    if min_support < 1:
        raise ValueError("min_support must be >= 1")
    if not 0.0 < reliability_confidence < 1.0:
        raise ValueError("reliability_confidence must be between 0 and 1")
    calibration = run_dataset_benchmark(
        dataset_path=dataset_path,
        split=calibration_split,
        output_path=None,
        backend=backend,
        include_direct_llm=False,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        confidence=confidence,
        prediction_paths=prediction_paths,
    )
    test = run_dataset_benchmark(
        dataset_path=dataset_path,
        split=test_split,
        output_path=None,
        backend=backend,
        include_direct_llm=False,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        confidence=confidence,
        prediction_paths=prediction_paths,
    )
    profile_reranker_selection = _select_profile_reranker_by_calibration_cv(
        calibration["cases"],
        seed=seed,
    )
    selected_reranker_config = profile_reranker_selection["selected_config"]
    profile_reranker = _fit_profile_reranker(
        calibration["cases"],
        top_k=selected_reranker_config["top_k"],
        min_support=selected_reranker_config["min_support"],
        reliability_confidence=selected_reranker_config[
            "reliability_confidence"
        ],
        feature_order=selected_reranker_config["feature_order"],
        scoring_mode=selected_reranker_config["scoring_mode"],
        beta=selected_reranker_config["beta"],
        rank_penalty=selected_reranker_config["rank_penalty"],
    )
    calibration_reranker_summary = _inject_profile_reranker_predictions(
        calibration,
        profile_reranker,
        confidence,
    )
    test_reranker_summary = _inject_profile_reranker_predictions(
        test,
        profile_reranker,
        confidence,
    )
    shortlist_recall_audit = _shortlist_recall_audit(
        test["cases"],
        method="telco_marco",
        top_ks=(1, 2, 3, 5),
    )
    if candidate_methods:
        candidates = list(candidate_methods)
    else:
        built_in_baselines = set(METHODS) - {"telco_marco"}
        candidates = [
            method for method in calibration["metrics"]
            if method == "telco_marco"
            or method not in (built_in_baselines | {"direct_llm"})
        ]
    missing = [
        method for method in candidates
        if method not in calibration["metrics"] or method not in test["metrics"]
    ]
    if missing:
        raise BenchmarkDataError(
            "arbiter candidate method(s) not available in both splits: "
            + ", ".join(missing)
        )
    if not candidates:
        raise BenchmarkDataError("arbiter requires at least one candidate method")

    fault_class_policy_selection = _select_fault_class_feature_order_by_calibration(
        calibration["cases"],
        candidate_methods=candidates,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
    )
    fault_class_policy = _fit_fault_class_calibrator(
        calibration["cases"],
        candidate_methods=candidates,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
        feature_order=fault_class_policy_selection["selected_feature_order"],
    )

    if requested_policy_granularity == "auto":
        policy_selection = _select_arbiter_policy_by_calibration_cv(
            calibration_cases=calibration["cases"],
            candidate_methods=candidates,
            min_support=min_support,
            reliability_confidence=reliability_confidence,
            seed=seed,
        )
        policy_granularity = policy_selection["selected_policy"]
    else:
        policy_selection = {
            "selection_method": "fixed",
            "selected_policy": policy_granularity,
            "candidate_policies": list(ARBITER_POLICY_GRANULARITIES),
            "folds": 0,
            "scores": {},
            "reason": "policy specified by protocol",
        }

    arbiter = ReliabilityArbiterAgent(
        candidate_methods=candidates,
        policy_granularity=policy_granularity,
        min_support=min_support,
        reliability_confidence=reliability_confidence,
        prefer_method="telco_marco",
    )
    reliability_policy = arbiter.fit(calibration["cases"])
    policy_summary = reliability_policy.summary()

    arbiter_rows = []
    case_rows = []
    selection_summary: Dict[str, Any] = {
        "selected_method_counts": {},
        "selected_by_counts": {},
        "selected_feature_counts": {
            method: {}
            for method in candidates
        },
        "per_source_selected_method_counts": {},
    }
    fault_selection_summary: Dict[str, Any] = {
        "selected_by_counts": {},
        "selected_fault_class_counts": {},
    }

    def _increment(counter: Dict[str, int], key: str) -> None:
        counter[key] = counter.get(key, 0) + 1

    def _score_arbiter_variant(
        policy_name: str,
        variant_min_support: int,
        variant_reliability_confidence: float,
    ) -> Dict[str, Any]:
        policy = ReliabilityArbiterAgent(
            candidate_methods=candidates,
            policy_granularity=policy_name,
            min_support=variant_min_support,
            reliability_confidence=variant_reliability_confidence,
            prefer_method="telco_marco",
        ).fit(calibration["cases"])
        rows = []
        selected_method_counts: Dict[str, int] = {}
        selected_by_counts: Dict[str, int] = {}
        for case in test["cases"]:
            selection = policy.select(case)
            selected_prediction = case["predictions"][selection.method]
            fault_selection = fault_class_policy.select(
                case,
                fallback_fault_class=selected_prediction["fault_class"],
            )
            scored = _score_prediction(
                _prediction(
                    root=selected_prediction["root"],
                    fault_class=fault_selection.fault_class,
                    roots=selected_prediction["roots"],
                    accepted=False,
                    confidence=selected_prediction.get("confidence", 0.0),
                    latency_ms=selected_prediction.get("latency_ms", 0.0),
                ),
                set(case["truth"]["roots"]),
                set(case["truth"]["fault_classes"]),
            )
            rows.append(scored)
            _increment(selected_method_counts, selection.method)
            _increment(selected_by_counts, selection.selected_by)
        policy_metrics = _aggregate_method(rows, confidence)
        return {
            "diagnostic_root_accuracy": (
                policy_metrics["diagnostic_root_accuracy"]
            ),
            "fault_class_accuracy": policy_metrics["fault_class_accuracy"],
            "root_and_fault_accuracy": (
                policy_metrics["root_and_fault_accuracy"]
            ),
            "exact_root_set_accuracy": (
                policy_metrics["exact_root_set_accuracy"]
            ),
            "automation_coverage": policy_metrics["automation_coverage"],
            "unsafe_acceptance_rate": (
                policy_metrics["unsafe_acceptance_rate"]
            ),
            "selected_method_counts": selected_method_counts,
            "selected_by_counts": selected_by_counts,
        }

    def _score_policy_sensitivity(policy_name: str) -> Dict[str, Any]:
        return _score_arbiter_variant(
            policy_name,
            min_support,
            reliability_confidence,
        )

    def _score_fault_class_variant(
        variant_min_support: int,
        variant_reliability_confidence: float,
        variant_feature_order: Sequence[str],
    ) -> Dict[str, Any]:
        variant_policy = _fit_fault_class_calibrator(
            calibration["cases"],
            candidate_methods=candidates,
            min_support=variant_min_support,
            reliability_confidence=variant_reliability_confidence,
            feature_order=variant_feature_order,
        )
        rows = []
        selected_by_counts: Dict[str, int] = {}
        selected_fault_class_counts: Dict[str, int] = {}
        for case in test["cases"]:
            selection = reliability_policy.select(case)
            selected_prediction = case["predictions"][selection.method]
            fault_selection = variant_policy.select(
                case,
                fallback_fault_class=selected_prediction["fault_class"],
            )
            scored = _score_prediction(
                _prediction(
                    root=selected_prediction["root"],
                    fault_class=fault_selection.fault_class,
                    roots=selected_prediction["roots"],
                    accepted=False,
                    confidence=selected_prediction.get("confidence", 0.0),
                    latency_ms=selected_prediction.get("latency_ms", 0.0),
                ),
                set(case["truth"]["roots"]),
                set(case["truth"]["fault_classes"]),
            )
            rows.append(scored)
            _increment(selected_by_counts, fault_selection.selected_by)
            _increment(
                selected_fault_class_counts,
                fault_selection.fault_class,
            )
        variant_metrics = _aggregate_method(rows, confidence)
        return {
            "diagnostic_root_accuracy": (
                variant_metrics["diagnostic_root_accuracy"]
            ),
            "fault_class_accuracy": variant_metrics["fault_class_accuracy"],
            "root_and_fault_accuracy": (
                variant_metrics["root_and_fault_accuracy"]
            ),
            "exact_root_set_accuracy": (
                variant_metrics["exact_root_set_accuracy"]
            ),
            "automation_coverage": variant_metrics["automation_coverage"],
            "unsafe_acceptance_rate": (
                variant_metrics["unsafe_acceptance_rate"]
            ),
            "selected_by_counts": selected_by_counts,
            "selected_fault_class_counts": selected_fault_class_counts,
        }

    for case in test["cases"]:
        selection = reliability_policy.select(case)
        selected = selection.method
        selected_prediction = case["predictions"][selected]
        fault_selection = fault_class_policy.select(
            case,
            fallback_fault_class=selected_prediction["fault_class"],
        )
        prediction = _prediction(
            root=selected_prediction["root"],
            fault_class=fault_selection.fault_class,
            roots=selected_prediction["roots"],
            accepted=False,
            confidence=selected_prediction.get("confidence", 0.0),
            latency_ms=selected_prediction.get("latency_ms", 0.0),
        )
        scored = _score_prediction(
            prediction,
            set(case["truth"]["roots"]),
            set(case["truth"]["fault_classes"]),
        )
        scored["selected_method"] = selected
        scored["selected_by"] = selection.selected_by
        scored["arbiter_trust_scores"] = selection.trust_scores
        scored["arbiter_support"] = selection.support
        scored["arbiter_rationale"] = selection.rationale
        scored["arbiter_selected_features"] = selection.selected_features
        scored["fault_class_source_method"] = selected
        scored["fault_class_selected_by"] = fault_selection.selected_by
        scored["fault_class_support"] = fault_selection.support
        scored["fault_class_calibration_rate"] = (
            fault_selection.calibration_rate
        )
        scored["fault_class_trust_score"] = fault_selection.trust_score
        scored["fault_class_rationale"] = fault_selection.rationale
        arbiter_rows.append(scored)
        _increment(selection_summary["selected_method_counts"], selected)
        _increment(selection_summary["selected_by_counts"], selection.selected_by)
        _increment(
            fault_selection_summary["selected_by_counts"],
            fault_selection.selected_by,
        )
        _increment(
            fault_selection_summary["selected_fault_class_counts"],
            fault_selection.fault_class,
        )
        source_selection = selection_summary[
            "per_source_selected_method_counts"
        ].setdefault(str(case["source"]), {})
        _increment(source_selection, selected)
        for method, feature in selection.selected_features.items():
            _increment(
                selection_summary["selected_feature_counts"].setdefault(
                    method, {}
                ),
                feature,
            )
        merged_predictions = dict(case["predictions"])
        merged_predictions["calibrated_metric_arbiter"] = scored
        case_rows.append({
            **case,
            "predictions": merged_predictions,
        })

    metrics = dict(test["metrics"])
    metrics["calibrated_metric_arbiter"] = _aggregate_method(
        arbiter_rows, confidence
    )
    candidate_root = [bool(row["root_correct"]) for row in arbiter_rows]
    candidate_exact = [
        bool(row["exact_root_set_correct"]) for row in arbiter_rows
    ]
    candidate_fault = [
        bool(row["fault_class_correct"]) for row in arbiter_rows
    ]
    candidate_root_fault = [
        bool(row["root_and_fault_correct"]) for row in arbiter_rows
    ]
    comparisons = {}
    for index, method in enumerate(test["metrics"]):
        comparisons[method] = {
            "diagnostic_root_accuracy": _paired_bootstrap_delta(
                candidate_root,
                [
                    bool(case["predictions"][method]["root_correct"])
                    for case in test["cases"]
                ],
                bootstrap_samples,
                seed + index * 101,
                confidence,
            ),
            "exact_root_set_accuracy": _paired_bootstrap_delta(
                candidate_exact,
                [
                    bool(case["predictions"][method]["exact_root_set_correct"])
                    for case in test["cases"]
                ],
                bootstrap_samples,
                seed + index * 101 + 1,
                confidence,
            ),
            "fault_class_accuracy": _paired_bootstrap_delta(
                candidate_fault,
                [
                    bool(case["predictions"][method]["fault_class_correct"])
                    for case in test["cases"]
                ],
                bootstrap_samples,
                seed + index * 101 + 2,
                confidence,
            ),
            "root_and_fault_accuracy": _paired_bootstrap_delta(
                candidate_root_fault,
                [
                    bool(case["predictions"][method]["root_and_fault_correct"])
                    for case in test["cases"]
                ],
                bootstrap_samples,
                seed + index * 101 + 3,
                confidence,
            ),
        }

    policy_sensitivity = {
        "purpose": (
            "Post-hoc sensitivity audit. These held-out labels are used for "
            "reporting robustness, not for selecting the effective policy."
        ),
        "uses_heldout_test_labels_for_selection": False,
        "effective_policy_granularity": policy_granularity,
        "policies": {
            policy_name: _score_policy_sensitivity(policy_name)
            for policy_name in ARBITER_POLICY_GRANULARITIES
        },
    }
    min_support_grid = sorted({1, 2, 3, 4, 5, min_support})
    reliability_confidence_grid = sorted({
        0.50, 0.65, 0.80, 0.90, 0.95, reliability_confidence
    })
    operating_point_sensitivity = {
        "purpose": (
            "Post-hoc operating-point audit for the effective policy. "
            "Held-out labels are used for reporting robustness, not for "
            "selecting min_support or reliability_confidence."
        ),
        "uses_heldout_test_labels_for_selection": False,
        "effective_policy_granularity": policy_granularity,
        "default": {
            "min_support": min_support,
            "reliability_confidence": reliability_confidence,
        },
        "grid": {
            (
                f"min_support={variant_min_support}|"
                f"reliability_confidence={variant_reliability_confidence:.2f}"
            ): _score_arbiter_variant(
                policy_granularity,
                variant_min_support,
                variant_reliability_confidence,
            )
            for variant_min_support in min_support_grid
            for variant_reliability_confidence in reliability_confidence_grid
        },
    }
    fault_feature_sets = {
        "default": list(fault_class_policy.feature_order),
        "bucket_only": [
            "source_root_fault",
            "source_method_root_fault",
            "source_method_fault",
        ],
        "signature_only": [
            "fault_signature",
            "combined_signature",
        ],
        "combined_only": ["combined_signature"],
    }
    fault_class_sensitivity = {
        "purpose": (
            "Post-hoc fault-class corrector audit. Held-out labels are used "
            "for reporting robustness, not for selecting the effective "
            "fault-class policy."
        ),
        "uses_heldout_test_labels_for_selection": False,
        "default": {
            "min_support": min_support,
            "reliability_confidence": reliability_confidence,
            "feature_order": list(fault_class_policy.feature_order),
        },
        "feature_sets": fault_feature_sets,
        "grid": {
            (
                f"feature_set={feature_set_name}|"
                f"min_support={variant_min_support}|"
                f"reliability_confidence={variant_reliability_confidence:.2f}"
            ): _score_fault_class_variant(
                variant_min_support,
                variant_reliability_confidence,
                feature_order,
            )
            for feature_set_name, feature_order in fault_feature_sets.items()
            for variant_min_support in min_support_grid
            for variant_reliability_confidence in reliability_confidence_grid
        },
    }

    defense_card = {
        "claim_scope": (
            "Held-out diagnostic RCA on the selected benchmark split. "
            "This is not a broad SOTA claim across all RCAEval suites or "
            "operator data."
        ),
        "policy_selection": {
            "uses_heldout_test_labels": False,
            "requested_policy_granularity": requested_policy_granularity,
            "effective_policy_granularity": policy_granularity,
            "selection_method": policy_selection["selection_method"],
            "reason": policy_selection["reason"],
        },
        "safety_position": {
            "metric_only_automation_abstention": True,
            "automation_coverage": metrics[
                "calibrated_metric_arbiter"
            ]["automation_coverage"],
            "unsafe_acceptance_rate": metrics[
                "calibrated_metric_arbiter"
            ]["unsafe_acceptance_rate"],
            "rationale": (
                "Metric-only public traces can support diagnosis ranking, "
                "but remediation requires independent alarm/log evidence."
            ),
        },
        "paired_root_deltas": {
            method: comparisons[method]["diagnostic_root_accuracy"]
            for method in comparisons
        },
        "paired_fault_deltas": {
            method: comparisons[method]["fault_class_accuracy"]
            for method in comparisons
        },
        "paired_root_and_fault_deltas": {
            method: comparisons[method]["root_and_fault_accuracy"]
            for method in comparisons
        },
        "selection_summary": selection_summary,
        "fault_class_selection_summary": fault_selection_summary,
        "fault_class_policy_selection": fault_class_policy_selection,
        "shortlist_recall_audit": shortlist_recall_audit,
        "policy_sensitivity": policy_sensitivity,
        "operating_point_sensitivity": operating_point_sensitivity,
        "fault_class_sensitivity": fault_class_sensitivity,
        "recommended_defense_answer": (
            "The arbiter is not a blind ensemble. It freezes a calibration-only "
            "trust policy, records why each expert was selected, and keeps "
            "automation disabled on metric-only evidence."
        ),
    }

    artifact = {
        "protocol": {
            **test["protocol"],
            "name": "TELCO-MARCO reliability-calibrated expert arbiter protocol",
            "calibration_split": calibration_split,
            "test_split": test_split,
            "candidate_methods": candidates,
            "requested_policy_granularity": requested_policy_granularity,
            "policy_granularity": policy_granularity,
            "min_support": min_support,
            "reliability_confidence": reliability_confidence,
        },
        "dataset": {
            **test["dataset"],
            "calibration_case_count": calibration["dataset"]["case_count"],
        },
        "profile_reranker_policy": profile_reranker.summary(),
        "profile_reranker_policy_selection": profile_reranker_selection,
        "profile_reranker_summary": {
            "calibration": calibration_reranker_summary,
            "test": test_reranker_summary,
        },
        "profile_reranker_shortlist_audit": shortlist_recall_audit,
        "fault_class_calibration_policy": fault_class_policy.summary(),
        "fault_class_policy_selection": fault_class_policy_selection,
        "fault_class_selection_summary": fault_selection_summary,
        "calibration_policy": policy_summary,
        "policy_selection": policy_selection,
        "arbiter_selection_summary": selection_summary,
        "policy_sensitivity_audit": policy_sensitivity,
        "operating_point_sensitivity_audit": operating_point_sensitivity,
        "fault_class_sensitivity_audit": fault_class_sensitivity,
        "arbiter_defense_card": defense_card,
        "metrics": metrics,
        "paired_comparisons_vs_calibrated_metric_arbiter": comparisons,
        "cases": case_rows,
    }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(artifact, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(
        "\nReliability-calibrated expert arbiter"
        f" · calibration={calibration_split}"
        f" test={test_split}"
        f" cases={test['dataset']['case_count']}"
        f" confidence={confidence*100:.1f}%\n"
    )
    if requested_policy_granularity == "auto":
        print(
            "policy: auto → "
            f"{policy_granularity} "
            f"({policy_selection['reason']})"
        )
    else:
        print(f"policy: {policy_granularity} ({policy_selection['reason']})")
    for source, summary in sorted(policy_summary.items()):
        selected = summary["selected_method"]
        rates = ", ".join(
            f"{method}={summary['calibration_accuracy'][method]*100:.1f}%"
            for method in candidates
        )
        print(f"{source}: source_fallback={selected} ({rates})")
    print(
        "selection counts: "
        + ", ".join(
            f"{method}={count}"
            for method, count in sorted(
                selection_summary["selected_method_counts"].items()
            )
        )
    )
    print()
    print(
        f"{'method':<28}{'root acc':>11}{'fault acc':>11}{'root+fault':>12}"
        f"{'root-set':>11}"
        f"{'coverage':>11}{'precision':>11}{'unsafe':>10}"
    )
    print("-" * 105)
    for method in [*test["metrics"], "calibrated_metric_arbiter"]:
        row = metrics[method]
        print(
            f"{method:<28}"
            f"{row['diagnostic_root_accuracy']*100:>10.1f}%"
            f"{row['fault_class_accuracy']*100:>10.1f}%"
            f"{row['root_and_fault_accuracy']*100:>11.1f}%"
            f"{row['exact_root_set_accuracy']*100:>10.1f}%"
            f"{row['automation_coverage']*100:>10.1f}%"
            f"{row['accepted_precision']*100:>10.1f}%"
            f"{row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
    if output_path is not None:
        print(f"\nArtifact: {Path(output_path).resolve()}")
    print()
    return artifact


def incident_to_payload(incident: Incident) -> Dict[str, Any]:
    """Serialize an Incident to the canonical public benchmark representation."""
    roots = sorted(_truth_roots(incident))
    return {
        "incident_id": incident.incident_id,
        "title": incident.title,
        "topology": [
            {
                "id": element.id,
                "name": element.name,
                "domain": element.domain.value,
                "ne_type": element.ne_type,
                "parents": list(element.parents),
            }
            for element in incident.topology.elements.values()
        ],
        "alarms": [
            {
                "id": alarm.id,
                "ne_id": alarm.ne_id,
                "alarm_type": alarm.alarm_type,
                "severity": alarm.severity,
                "t": alarm.t,
            }
            for alarm in incident.alarms
        ],
        "kpis": [
            {
                "ne_id": point.ne_id,
                "kpi": point.kpi,
                "baseline": point.baseline,
                "value": point.value,
                "t": point.t,
                "anomaly_score": point.anomaly_score,
                "persistence": point.persistence,
                "metric_family": point.metric_family,
                "direction": point.direction,
            }
            for point in incident.kpis
        ],
        "logs": [
            {
                "ne_id": line.ne_id,
                "template": line.template,
                "severity": line.severity,
                "t": line.t,
            }
            for line in incident.logs
        ],
        "ground_truth_root": incident.ground_truth_root or (roots[0] if roots else ""),
        "ground_truth_roots": roots,
        "ground_truth_fault_class": incident.ground_truth_fault_class,
        "meta": copy.deepcopy(incident.meta),
    }


def write_benchmark_jsonl(
    cases: Iterable[BenchmarkCase],
    output_path: Union[str, Path],
) -> Path:
    """Write benchmark cases in deterministic JSONL order."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for case in cases:
        lines.append(json.dumps({
            "case_id": case.case_id,
            "split": case.split,
            "source": case.source,
            "tags": case.tags,
            "incident": incident_to_payload(case.incident),
        }, ensure_ascii=False, sort_keys=True))
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output


def build_synthetic_benchmark_cases(
    trials: int = 60,
    seed: int = 7,
    noise: str = "mixed_safety",
    calibration_fraction: float = 0.2,
) -> List[BenchmarkCase]:
    """Create a deterministic reference JSONL dataset for protocol smoke tests.

    This export is not a substitute for public/operator data. Its purpose is to
    make the exact same benchmark contract easy to inspect, share, and exercise
    before mapping an external dataset.
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0.0 <= calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in [0, 1)")
    from telco_marco.evaluation import _build_incident_batch

    incidents = _build_incident_batch(trials, seed, noise)
    calibration_count = min(
        trials - 1,
        int(round(trials * calibration_fraction)),
    )
    cases = []
    for index, incident in enumerate(incidents):
        split = "calibration" if index < calibration_count else "test"
        cases.append(BenchmarkCase(
            case_id=f"synthetic-{seed}-{index:05d}",
            split=split,
            source="telco-marco-bundled-simulator",
            tags=[
                "synthetic",
                noise or "default",
                incident.ground_truth_fault_class,
            ],
            incident=incident,
        ))
    return cases
