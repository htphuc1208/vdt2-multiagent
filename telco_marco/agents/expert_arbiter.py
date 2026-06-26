"""Reliability-calibrated expert routing for TELCO-MARCO.

The arbiter is a consensus-side agent: it does not vote blindly and it does not
average model scores. It learns, from calibration/history only, which RCA expert
is reliable for a domain/source, predicted root, and optionally calibrated
confidence bucket, then freezes that routing policy for held-out incidents. In
operator deployments, ``source`` can map to a telco domain, vendor, region,
telemetry stream, or specialist RCA tool.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, Mapping, Sequence, Tuple


Counts = Dict[str, int]
CountsByMethod = Dict[str, Counts]
CaseRow = Mapping[str, Any]
CONFIDENCE_BOUNDS = (0.50, 0.70, 0.80, 0.90, 0.95)


def _empty_counts() -> Counts:
    return {"correct": 0, "total": 0}


def _wilson_lower(successes: int, total: int, confidence: float) -> float:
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


def _rate(counts: Counts) -> float:
    return counts["correct"] / counts["total"] if counts["total"] else 0.0


def _confidence_bucket(prediction: Mapping[str, Any]) -> str:
    value = prediction.get("confidence")
    if value is None:
        return "missing"
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return "missing"
    if confidence <= 0.0:
        return "missing"
    if confidence < CONFIDENCE_BOUNDS[0]:
        return f"<{CONFIDENCE_BOUNDS[0]:.2f}"
    previous = CONFIDENCE_BOUNDS[0]
    for bound in CONFIDENCE_BOUNDS[1:]:
        if confidence < bound:
            return f"{previous:.2f}-{bound:.2f}"
        previous = bound
    return f">={CONFIDENCE_BOUNDS[-1]:.2f}"


@dataclass
class ExpertSelection:
    method: str
    selected_by: str
    trust_scores: Dict[str, float]
    support: Dict[str, int]
    rationale: str
    selected_features: Dict[str, str]


@dataclass
class ReliabilityPolicy:
    candidate_methods: Sequence[str]
    policy_granularity: str
    min_support: int
    reliability_confidence: float
    prefer_method: str
    source_counts: Dict[str, CountsByMethod]
    source_root_counts: Dict[Tuple[str, str], CountsByMethod]
    source_confidence_counts: Dict[Tuple[str, str], CountsByMethod]
    global_counts: CountsByMethod
    source_policy: Dict[str, str]

    def _trust_score(self, counts: Counts) -> float:
        return _wilson_lower(
            counts["correct"],
            counts["total"],
            self.reliability_confidence,
        )

    def _best_method(self, counts_by_method: CountsByMethod) -> str:
        return max(
            self.candidate_methods,
            key=lambda method: (
                self._trust_score(counts_by_method[method]),
                1 if method == self.prefer_method else 0,
                counts_by_method[method]["correct"],
                method,
            ),
        )

    def _counts_summary(self, counts: CountsByMethod) -> Dict[str, Any]:
        return {
            "selected_method": self._best_method(counts),
            "accuracy": {
                method: _rate(counts[method])
                for method in self.candidate_methods
            },
            "trust_score": {
                method: self._trust_score(counts[method])
                for method in self.candidate_methods
            },
            "correct": {
                method: counts[method]["correct"]
                for method in self.candidate_methods
            },
            "total": {
                method: counts[method]["total"]
                for method in self.candidate_methods
            },
        }

    def _confidence_bucket_summary(self, source: str) -> Dict[str, Any]:
        buckets = {}
        for (bucket_source, bucket), counts in self.source_confidence_counts.items():
            if bucket_source == source:
                buckets[bucket] = self._counts_summary(counts)
        return {
            bucket: buckets[bucket]
            for bucket in sorted(buckets)
        }

    def _confidence_bucket_summary_by_method(
        self,
        source: str,
    ) -> Dict[str, Dict[str, Any]]:
        by_method: Dict[str, Dict[str, Any]] = {
            method: {}
            for method in self.candidate_methods
        }
        for (bucket_source, bucket), counts in self.source_confidence_counts.items():
            if bucket_source != source:
                continue
            for method in self.candidate_methods:
                method_counts = counts[method]
                if method_counts["total"] <= 0:
                    continue
                by_method[method][bucket] = {
                    "accuracy": _rate(method_counts),
                    "trust_score": self._trust_score(method_counts),
                    "correct": method_counts["correct"],
                    "total": method_counts["total"],
                }
        return {
            method: {
                bucket: buckets[bucket]
                for bucket in sorted(buckets)
            }
            for method, buckets in by_method.items()
        }

    def summary(self) -> Dict[str, Dict[str, Any]]:
        return {
            source: {
                "selected_method": self.source_policy[source],
                "selected_by": "source",
                "calibration_accuracy": {
                    method: _rate(counts[method])
                    for method in self.candidate_methods
                },
                "calibration_trust_score": {
                    method: self._trust_score(counts[method])
                    for method in self.candidate_methods
                },
                "calibration_correct": {
                    method: counts[method]["correct"]
                    for method in self.candidate_methods
                },
                "calibration_total": {
                    method: counts[method]["total"]
                    for method in self.candidate_methods
                },
                "confidence_bucket_reliability": (
                    self._confidence_bucket_summary(source)
                ),
                "confidence_bucket_reliability_by_method": (
                    self._confidence_bucket_summary_by_method(source)
                ),
            }
            for source, counts in self.source_counts.items()
        }

    def select(self, case: CaseRow) -> ExpertSelection:
        source = str(case["source"])
        source_counts = self.source_counts.get(source, self.global_counts)
        selected_by = "source"
        rationale = (
            f"source-level reliability for {source}; "
            f"fallback={self.source_policy.get(source, self.prefer_method)}"
        )
        selected_features = {
            method: "source"
            for method in self.candidate_methods
        }
        if self.policy_granularity in {
            "source_root",
            "source_confidence",
            "source_root_confidence",
        }:
            method_counts: CountsByMethod = {}
            supported = False
            support = {}
            for method in self.candidate_methods:
                prediction = case["predictions"][method]
                candidate_buckets = []
                if self.policy_granularity in {
                    "source_root",
                    "source_root_confidence",
                }:
                    predicted_root = str(prediction["root"])
                    root_counts = self.source_root_counts.get(
                        (source, predicted_root), {}
                    ).get(method, _empty_counts())
                    if root_counts["total"] >= self.min_support:
                        candidate_buckets.append(("source_root", root_counts))
                if self.policy_granularity in {
                    "source_confidence",
                    "source_root_confidence",
                }:
                    confidence_bucket = _confidence_bucket(prediction)
                    if confidence_bucket != "missing":
                        confidence_counts = self.source_confidence_counts.get(
                            (source, confidence_bucket), {}
                        ).get(method, _empty_counts())
                        if confidence_counts["total"] >= self.min_support:
                            candidate_buckets.append(
                                ("source_confidence", confidence_counts)
                            )
                if candidate_buckets:
                    feature, counts = max(
                        candidate_buckets,
                        key=lambda item: (
                            self._trust_score(item[1]),
                            item[1]["correct"],
                            item[1]["total"],
                            item[0],
                        ),
                    )
                    method_counts[method] = counts
                    selected_features[method] = feature
                    supported = True
                else:
                    method_counts[method] = source_counts[method]
                support[method] = method_counts[method]["total"]
            if supported:
                selected = self._best_method(method_counts)
                selected_by = self.policy_granularity
                if self.policy_granularity == "source_root":
                    rationale = (
                        "source/predicted-root reliability met support threshold "
                        f"for source={source}, min_support={self.min_support}"
                    )
                elif self.policy_granularity == "source_confidence":
                    rationale = (
                        "source/confidence-bucket reliability met support "
                        f"threshold for source={source}, "
                        f"min_support={self.min_support}"
                    )
                else:
                    rationale = (
                        "source-root or source-confidence reliability met "
                        f"support threshold for source={source}, "
                        f"min_support={self.min_support}"
                    )
            else:
                selected = self.source_policy.get(
                    source, self._best_method(self.global_counts)
                )
                selected_by = "source_fallback"
                method_counts = source_counts
                rationale = (
                    f"{self.policy_granularity} support too sparse; "
                    f"falling back to source={source}"
                )
        else:
            selected = self.source_policy.get(
                source, self._best_method(self.global_counts)
            )
            method_counts = source_counts
            support = {
                method: method_counts[method]["total"]
                for method in self.candidate_methods
            }
        trust_scores = {
            method: self._trust_score(method_counts[method])
            for method in self.candidate_methods
        }
        return ExpertSelection(
            method=selected,
            selected_by=selected_by,
            trust_scores=trust_scores,
            support=support,
            rationale=rationale,
            selected_features=selected_features,
        )


class ReliabilityArbiterAgent:
    """Learns a held-out RCA expert routing policy from calibration cases."""

    name = "reliability_arbiter"

    def __init__(
        self,
        candidate_methods: Sequence[str],
        policy_granularity: str = "source_root",
        min_support: int = 2,
        reliability_confidence: float = 0.80,
        prefer_method: str = "telco_marco",
    ):
        if policy_granularity not in {
            "source",
            "source_root",
            "source_confidence",
            "source_root_confidence",
        }:
            raise ValueError(
                "policy_granularity must be 'source', 'source_root', "
                "'source_confidence', or 'source_root_confidence'"
            )
        if min_support < 1:
            raise ValueError("min_support must be >= 1")
        if not 0.0 < reliability_confidence < 1.0:
            raise ValueError("reliability_confidence must be between 0 and 1")
        if not candidate_methods:
            raise ValueError("candidate_methods must not be empty")
        self.candidate_methods = list(candidate_methods)
        self.policy_granularity = policy_granularity
        self.min_support = min_support
        self.reliability_confidence = reliability_confidence
        self.prefer_method = prefer_method

    def _counts_by_method(self) -> CountsByMethod:
        return {
            method: _empty_counts()
            for method in self.candidate_methods
        }

    def _best_method(self, counts_by_method: CountsByMethod) -> str:
        policy = ReliabilityPolicy(
            candidate_methods=self.candidate_methods,
            policy_granularity=self.policy_granularity,
            min_support=self.min_support,
            reliability_confidence=self.reliability_confidence,
            prefer_method=self.prefer_method,
            source_counts={},
            source_root_counts={},
            source_confidence_counts={},
            global_counts=counts_by_method,
            source_policy={},
        )
        return policy._best_method(counts_by_method)

    def fit(self, calibration_cases: Sequence[CaseRow]) -> ReliabilityPolicy:
        source_counts: Dict[str, CountsByMethod] = {}
        source_root_counts: Dict[Tuple[str, str], CountsByMethod] = {}
        source_confidence_counts: Dict[Tuple[str, str], CountsByMethod] = {}
        global_counts = self._counts_by_method()

        for case in calibration_cases:
            source = str(case["source"])
            per_source = source_counts.setdefault(
                source, self._counts_by_method()
            )
            for method in self.candidate_methods:
                prediction = case["predictions"][method]
                correct = int(bool(prediction["root_correct"]))
                predicted_root = str(prediction["root"])
                confidence_bucket = _confidence_bucket(prediction)
                per_source[method]["correct"] += correct
                per_source[method]["total"] += 1
                root_key = (source, predicted_root)
                per_root = source_root_counts.setdefault(
                    root_key, self._counts_by_method()
                )
                per_root[method]["correct"] += correct
                per_root[method]["total"] += 1
                if confidence_bucket != "missing":
                    confidence_key = (source, confidence_bucket)
                    per_confidence = source_confidence_counts.setdefault(
                        confidence_key, self._counts_by_method()
                    )
                    per_confidence[method]["correct"] += correct
                    per_confidence[method]["total"] += 1
                global_counts[method]["correct"] += correct
                global_counts[method]["total"] += 1

        source_policy = {
            source: self._best_method(counts)
            for source, counts in source_counts.items()
        }
        return ReliabilityPolicy(
            candidate_methods=self.candidate_methods,
            policy_granularity=self.policy_granularity,
            min_support=self.min_support,
            reliability_confidence=self.reliability_confidence,
            prefer_method=self.prefer_method,
            source_counts=source_counts,
            source_root_counts=source_root_counts,
            source_confidence_counts=source_confidence_counts,
            global_counts=global_counts,
            source_policy=source_policy,
        )
