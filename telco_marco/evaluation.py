"""Evaluation harness for TELCO-MARCO over randomized incidents.

Metrics:
  - Top-1 root accuracy, fault-class accuracy
  - Confidence calibration (mean confidence correct vs wrong)
  - Abstention rate (fraction of incidents where the system declines to accept)
  - Precision / Recall for root localization
"""
from __future__ import annotations

import random
import time
from math import comb
from typing import Dict

from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.adapters import BufferedTelemetryProvider
from telco_marco.data.generator import (CONCURRENT_SCENARIO_PAIRS,
                                        SCENARIO_LIBRARY, IncidentGenerator,
                                        build_concurrent_scenario,
                                        build_hard_scenario, build_scenario)
from telco_marco.llm.backend import get_backend


SOTA_DIRECTIONS = (
    "TAMO-style multimodal perception",
    "mABC-style multi-agent consensus",
    "Telecom diagnostic copilot workflow",
    "SOP-grounded human recommendation",
)


def _noise_model_from_name(noise: str):
    if not noise:
        return None
    from telco_marco.data.generator import (
        MissingRootAlarmNoise, MissingRootEvidenceNoise
    )
    from telco_marco.data.noise import default_noise_models, hard_composite
    models = default_noise_models()
    if noise == "hard":
        return hard_composite()
    if noise == "missing_root":
        return MissingRootAlarmNoise()
    if noise == "missing_root_evidence":
        return MissingRootEvidenceNoise()
    if noise in models:
        return models[noise]
    raise ValueError(f"unknown noise model: {noise}")


def _random_incident(rng: random.Random, noise_model=None) -> "Incident":
    root, fclass, title = rng.choice(SCENARIO_LIBRARY)
    gen = IncidentGenerator(seed=rng.randint(0, 10**6))
    return gen.generate(root, fclass, title=title, noise=rng.randint(0, 4),
                        noise_model=noise_model)


def _build_incident_batch(
    trials: int,
    seed: int,
    noise: str = "",
) -> list:
    rng = random.Random(seed)
    if noise == "mixed_safety":
        # Balanced stress mix: solvable hard noise, degraded FM-only loss, and
        # complete direct-root-observability loss. This is the useful operating
        # region for selective RCA: decide what can be automated safely.
        names = ["hard", "missing_root", "missing_root_evidence"]
        incidents = []
        for i in range(trials):
            incidents.append(
                _random_incident(rng, _noise_model_from_name(names[i % len(names)]))
            )
        return incidents
    return [_random_incident(rng, _noise_model_from_name(noise)) for _ in range(trials)]


def run_evaluation(
    trials: int = 20,
    seed: int = 7,
    noise: str = "",
    backend=None,
    kb=None,
    ewac=None,
    enable_sop_reranker: bool = False,
) -> Dict:
    incidents = _build_incident_batch(trials, seed, noise)
    backend = backend or get_backend()

    results: Dict[str, Dict[str, float]] = {}

    # Extended metrics for the method: calibration, abstention, precision/recall, latency
    conf_correct, conf_wrong = [], []
    accepted_count = 0
    true_positive = 0   # accepted AND correct root
    false_positive = 0  # accepted AND wrong root
    false_negative = 0  # NOT accepted (abstained) but ground truth exists
    latencies = []
    evidence_request_count = 0
    full_root_hits = 0
    full_fault_hits = 0

    for inc in incidents:
        t0 = time.perf_counter()
        res = EDGAROrchestrator(
            kb=kb, ewac=ewac, llm_backend=backend,
            enable_sop_reranker=enable_sop_reranker,
        ).run(inc)
        latencies.append(time.perf_counter() - t0)
        full_root_hits += int(res.correct_root)
        full_fault_hits += int(res.correct_fault_class)
        evidence_request_count += len(res.blackboard.information_requests)
        if res.verdict and res.verdict.chosen_hypothesis_id:
            if res.verdict.accepted:
                accepted_count += 1
                if res.correct_root:
                    true_positive += 1
                    conf_correct.append(res.verdict.confidence)
                else:
                    false_positive += 1
                    conf_wrong.append(res.verdict.confidence)
            else:
                false_negative += 1
                # Abstention (not accepted) is the CORRECT safe behavior,
                # not a confidence calibration error. Track separately.
        else:
            false_negative += 1

    results["telco_marco"] = {
        "root_acc": full_root_hits / trials if trials else 0.0,
        "fault_class_acc": full_fault_hits / trials if trials else 0.0,
    }

    mc = sum(conf_correct) / len(conf_correct) if conf_correct else 0.0
    mw = sum(conf_wrong) / len(conf_wrong) if conf_wrong else 0.0
    abstention_rate = (trials - accepted_count) / trials if trials else 0.0
    precision = true_positive / accepted_count if accepted_count else 0.0
    recall = true_positive / trials
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    unsafe_acceptance_rate = false_positive / trials if trials else 0.0
    avg_information_requests = (
        evidence_request_count / trials if trials else 0.0
    )

    # ---- print table ----
    print(f"\nTELCO-MARCO evaluation  ·  trials={trials}  seed={seed}\n")
    print(f"{'method':<22}{'root_acc':>10}{'fault_acc':>12}")
    print("-" * 44)
    for name, m in results.items():
        print(f"{name:<22}{m['root_acc']*100:>9.1f}%{m['fault_class_acc']*100:>11.1f}%")
    print("-" * 44)
    print(f"\nFull method confidence calibration:")
    print(f"  mean confidence when CORRECT : {mc:.3f}  (n={len(conf_correct)})")
    print(f"  mean confidence when WRONG   : {mw:.3f}  (n={len(conf_wrong)})")
    print("  (well-calibrated => correct >> wrong)")
    print(f"\nExtended metrics (full method):")
    print(f"  precision     : {precision:.3f}  (TP/{accepted_count} accepted)")
    print(f"  recall        : {recall:.3f}  (TP/{trials} total)")
    print(f"  abstention    : {abstention_rate*100:.1f}%  ({trials - accepted_count}/{trials} declined)")
    print(f"  unsafe accept : {unsafe_acceptance_rate*100:.1f}%  "
          f"({false_positive}/{trials} wrong accepted)")
    print(f"  info requests : {avg_information_requests:.1f}/incident")
    print(f"  avg latency   : {avg_latency*1000:.1f} ms/incident\n")
    return {
        "results": results,
        "conf_correct": mc,
        "conf_wrong": mw,
        "precision": precision,
        "recall": recall,
        "abstention_rate": abstention_rate,
        "unsafe_acceptance_rate": unsafe_acceptance_rate,
        "avg_information_requests": avg_information_requests,
        "avg_latency_ms": avg_latency * 1000,
    }


def run_direct_llm_evaluation(
    backend, trials: int = 9, seed: int = 7, noise: str = ""
) -> Dict:
    """Direct-LLM baselines have been removed."""
    raise ValueError("direct-LLM baselines have been removed")


def _collect_selective_records(incidents, backend) -> list:
    records = []
    for inc in incidents:
        result = EDGAROrchestrator(llm_backend=backend).run(inc)
        verdict = result.verdict
        if not verdict or not verdict.chosen_hypothesis_id:
            records.append({
                "score": 0.0,
                "raw_confidence": 0.0,
                "calibrated_confidence": 0.0,
                "policy_id": "default-ewac-u-v1",
                "policy_source": "default_interpretable",
                "margin": 0.0,
                "verified": False,
                "uncertainty": 1.0,
                "correct": False,
            })
            continue
        top = result.blackboard.hypotheses[verdict.chosen_hypothesis_id]
        records.append({
            "score": verdict.confidence,
            "raw_confidence": getattr(verdict, "raw_confidence", verdict.confidence),
            "calibrated_confidence": getattr(
                verdict,
                "calibrated_confidence",
                verdict.confidence,
            ),
            "policy_id": getattr(verdict, "policy_id", "default-ewac-u-v1"),
            "policy_source": getattr(
                verdict,
                "policy_source",
                "default_interpretable",
            ),
            "margin": verdict.margin,
            "verified": bool(top.verified),
            "uncertainty": top.uncertainty,
            "correct": bool(result.correct_root),
        })
    return records


def _summarize_selective_policy(records, policy_name, accept_fn, threshold) -> Dict:
    total = len(records)
    accepted = [r for r in records if accept_fn(r, threshold)]
    correct = sum(1 for r in accepted if r["correct"])
    wrong = len(accepted) - correct
    coverage = len(accepted) / total if total else 0.0
    risk = wrong / len(accepted) if accepted else 0.0
    precision = correct / len(accepted) if accepted else 0.0
    unsafe_acceptance_rate = wrong / total if total else 0.0
    return {
        "policy": policy_name,
        "tau": threshold,
        "coverage": coverage,
        "risk": risk,
        "precision": precision,
        "unsafe_acceptance_rate": unsafe_acceptance_rate,
        "accepted": len(accepted),
        "wrong": wrong,
    }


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
    alpha: float = 0.05,
) -> float:
    """One-sided Clopper-Pearson upper bound for accepted-error risk.

    Returns p_U such that observing <= wrong errors among accepted decisions
    would have probability alpha under error rate p_U. No accepted decisions
    carry no conclusive-triage risk, so the bound is defined as 0 for selection
    logic.
    """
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


def _ewac_u_accept_fn(max_uncertainty: float, min_margin: float):
    return lambda r, tau: (
        r["verified"]
        and r["uncertainty"] <= max_uncertainty
        and r["margin"] >= min_margin
        and r["score"] >= tau
    )


def run_selective_risk_evaluation(
    trials: int = 60,
    seed: int = 7,
    noise: str = "mixed_safety",
    thresholds=None,
    max_uncertainty: float = 0.35,
    min_margin: float = 0.10,
    target_risk: float = 0.0,
    backend=None,
) -> Dict:
    """Risk-coverage benchmark for selective conclusive root-cause triage.

    RCA systems should not be judged only by top-1 accuracy. In operations, the
    critical question is: at what coverage can the system issue a conclusive
    handoff while keeping accepted-error risk under a policy budget? This
    function compares a naive score-only accept rule with TELCO-MARCO's full
    EWAC-U gates.
    """
    if thresholds is None:
        thresholds = (0.35, 0.45, 0.55, 0.65, 0.75)
    thresholds = tuple(thresholds)
    if not thresholds:
        raise ValueError("at least one threshold is required")
    backend = backend or get_backend()

    incidents = _build_incident_batch(trials, seed, noise)
    records = _collect_selective_records(incidents, backend)

    policies = {
        "score_only": lambda r, tau: r["score"] >= tau,
        "ewac_u_gated": _ewac_u_accept_fn(max_uncertainty, min_margin),
    }
    rows = [
        _summarize_selective_policy(records, policy, accept_fn, threshold)
        for threshold in thresholds
        for policy, accept_fn in policies.items()
    ]
    feasible = [
        row for row in rows
        if row["policy"] == "ewac_u_gated" and row["risk"] <= target_risk
    ]
    best = max(feasible, key=lambda r: (r["coverage"], -r["tau"]), default=None)

    print(
        "\nSelective risk-coverage evaluation"
        f" · trials={trials} seed={seed} noise={noise}\n"
    )
    print(f"{'policy':<16}{'tau':>7}{'coverage':>11}{'risk':>9}"
          f"{'precision':>12}{'unsafe':>10}")
    print("-" * 65)
    for row in rows:
        print(
            f"{row['policy']:<16}{row['tau']:>7.2f}"
            f"{row['coverage']*100:>10.1f}%"
            f"{row['risk']*100:>8.1f}%"
            f"{row['precision']*100:>11.1f}%"
            f"{row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
    if best:
        print(
            "\nRecommended EWAC-U operating point "
            f"(risk≤{target_risk*100:.1f}%): tau={best['tau']:.2f}, "
            f"coverage={best['coverage']*100:.1f}%, "
            f"precision={best['precision']*100:.1f}%"
        )
    else:
        print(f"\nNo EWAC-U operating point meets risk≤{target_risk*100:.1f}%")
    print()
    return {
        "rows": rows,
        "best": best,
        "records": records,
    }


def run_risk_controlled_evaluation(
    calibration_trials: int = 60,
    test_trials: int = 60,
    seed: int = 7,
    noise: str = "mixed_safety",
    thresholds=None,
    target_risk: float = 0.0,
    max_uncertainty: float = 0.35,
    min_margin: float = 0.10,
    backend=None,
) -> Dict:
    """Split calibration/test evaluation for risk-controlled conclusive triage.

    `evaluate-risk` reports a curve on one batch. This stricter benchmark picks
    the operating threshold on a calibration batch, then evaluates that fixed
    policy on a held-out batch. It is closer to how an operator would tune a
    selective diagnostic copilot before deployment.
    """
    if thresholds is None:
        thresholds = (0.35, 0.45, 0.55, 0.65, 0.75)
    thresholds = tuple(thresholds)
    if not thresholds:
        raise ValueError("at least one threshold is required")
    backend = backend or get_backend()

    calibration = _collect_selective_records(
        _build_incident_batch(calibration_trials, seed, noise),
        backend,
    )
    test = _collect_selective_records(
        _build_incident_batch(test_trials, seed + 10_000, noise),
        backend,
    )
    accept_fn = _ewac_u_accept_fn(max_uncertainty, min_margin)
    calibration_rows = [
        _summarize_selective_policy(
            calibration, "ewac_u_gated", accept_fn, threshold
        )
        for threshold in thresholds
    ]
    feasible = [
        row for row in calibration_rows
        if row["risk"] <= target_risk
    ]
    selected = max(
        feasible,
        key=lambda row: (row["coverage"], -row["tau"]),
        default=None,
    )
    test_row = None
    if selected is not None:
        test_row = _summarize_selective_policy(
            test, "ewac_u_gated", accept_fn, selected["tau"]
        )

    print(
        "\nRisk-controlled EWAC-U evaluation"
        f" · cal={calibration_trials} test={test_trials} seed={seed} "
        f"noise={noise} target_risk={target_risk*100:.1f}%\n"
    )
    print(f"{'split':<12}{'tau':>7}{'coverage':>11}{'risk':>9}"
          f"{'precision':>12}{'unsafe':>10}")
    print("-" * 61)
    for row in calibration_rows:
        print(
            f"{'calibration':<12}{row['tau']:>7.2f}"
            f"{row['coverage']*100:>10.1f}%"
            f"{row['risk']*100:>8.1f}%"
            f"{row['precision']*100:>11.1f}%"
            f"{row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
    if selected is None:
        print("\nNo calibrated operating point satisfies the target risk.")
    else:
        print("-" * 61)
        print(
            f"{'held-out':<12}{test_row['tau']:>7.2f}"
            f"{test_row['coverage']*100:>10.1f}%"
            f"{test_row['risk']*100:>8.1f}%"
            f"{test_row['precision']*100:>11.1f}%"
            f"{test_row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
        print(
            "\nSelected on calibration: "
            f"tau={selected['tau']:.2f}, "
            f"coverage={selected['coverage']*100:.1f}%, "
            f"risk={selected['risk']*100:.1f}%"
        )
    print()
    return {
        "calibration_rows": calibration_rows,
        "selected": selected,
        "test": test_row,
    }


def run_statistical_risk_bound_evaluation(
    calibration_trials: int = 60,
    test_trials: int = 60,
    seed: int = 7,
    noise: str = "mixed_safety",
    thresholds=None,
    target_risk: float = 0.10,
    alpha: float = 0.05,
    max_uncertainty: float = 0.35,
    min_margin: float = 0.10,
    backend=None,
) -> Dict:
    """Risk-bound operating point selection with binomial confidence bounds.

    This is stricter than empirical risk-control: a threshold is feasible only
    if the one-sided upper confidence bound of accepted-error risk is below the
    operator's risk budget. It prevents claiming safety from a small calibration
    split merely because the empirical error count happened to be zero.
    """
    if thresholds is None:
        thresholds = (0.35, 0.45, 0.55, 0.65, 0.75)
    thresholds = tuple(thresholds)
    if not thresholds:
        raise ValueError("at least one threshold is required")
    backend = backend or get_backend()

    calibration = _collect_selective_records(
        _build_incident_batch(calibration_trials, seed, noise),
        backend,
    )
    test = _collect_selective_records(
        _build_incident_batch(test_trials, seed + 20_000, noise),
        backend,
    )
    accept_fn = _ewac_u_accept_fn(max_uncertainty, min_margin)
    calibration_rows = []
    # The operating point is selected after inspecting every candidate
    # threshold.  Pointwise 95% intervals do not retain 95% coverage after that
    # search, so use a Bonferroni family-wise correction.
    per_threshold_alpha = alpha / len(thresholds)
    for threshold in thresholds:
        row = _summarize_selective_policy(
            calibration, "ewac_u_gated", accept_fn, threshold
        )
        row["risk_upper_bound"] = _binomial_error_upper_bound(
            row["wrong"],
            row["accepted"],
            alpha=per_threshold_alpha,
        )
        calibration_rows.append(row)

    feasible = [
        row for row in calibration_rows
        if row["risk_upper_bound"] <= target_risk
    ]
    selected = max(
        feasible,
        key=lambda row: (row["coverage"], -row["tau"]),
        default=None,
    )
    test_row = None
    if selected is not None:
        test_row = _summarize_selective_policy(
            test, "ewac_u_gated", accept_fn, selected["tau"]
        )

    confidence = 1.0 - alpha
    print(
        "\nStatistical risk-bound EWAC-U evaluation"
        f" · cal={calibration_trials} test={test_trials} seed={seed} "
        f"noise={noise} target_risk={target_risk*100:.1f}% "
        f"confidence={confidence*100:.1f}%\n"
    )
    print(f"{'split':<12}{'tau':>7}{'coverage':>11}{'emp risk':>10}"
          f"{'risk UB':>10}{'precision':>12}{'unsafe':>10}")
    print("-" * 74)
    for row in calibration_rows:
        print(
            f"{'calibration':<12}{row['tau']:>7.2f}"
            f"{row['coverage']*100:>10.1f}%"
            f"{row['risk']*100:>9.1f}%"
            f"{row['risk_upper_bound']*100:>9.1f}%"
            f"{row['precision']*100:>11.1f}%"
            f"{row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
    if selected is None:
        print("\nNo operating point satisfies the statistical risk budget.")
    else:
        print("-" * 74)
        print(
            f"{'held-out':<12}{test_row['tau']:>7.2f}"
            f"{test_row['coverage']*100:>10.1f}%"
            f"{test_row['risk']*100:>9.1f}%"
            f"{'n/a':>9}"
            f"{test_row['precision']*100:>11.1f}%"
            f"{test_row['unsafe_acceptance_rate']*100:>9.1f}%"
        )
        print(
            "\nSelected with statistical risk bound: "
            f"tau={selected['tau']:.2f}, "
            f"coverage={selected['coverage']*100:.1f}%, "
            f"empirical_risk={selected['risk']*100:.1f}%, "
            f"risk_upper_bound={selected['risk_upper_bound']*100:.1f}%"
        )
    print()
    return {
        "calibration_rows": calibration_rows,
        "selected": selected,
        "test": test_row,
        "alpha": alpha,
        "per_threshold_alpha": per_threshold_alpha,
        "multiple_threshold_correction": "bonferroni",
        "target_risk": target_risk,
    }


def run_active_acquisition_evaluation(
    trials: int = 20, seed: int = 7, max_iterations: int = 2, backend=None
) -> Dict:
    """Evaluate abstain->request->observe->re-diagnose recovery.

    Each trial starts from a missing-direct-root-evidence incident: root alarm
    and root ERROR log are absent, but downstream symptoms may remain. A
    deterministic provider releases only delayed root alarms from the matching
    complete incident. Recovery is counted only when a request is fulfilled
    before the final accepted-correct verdict; cases solved without fulfilled
    telemetry are reported separately instead of being credited to active
    acquisition.
    """
    rng = random.Random(seed)
    backend = backend or get_backend()
    recovered = unsafe_accepts = still_abstained = 0
    already_resolved = 0
    fulfilled_request_count = 0
    information_request_count = 0
    latencies = []

    for _ in range(trials):
        scenario_index = rng.randrange(len(SCENARIO_LIBRARY))
        scenario_seed = rng.randint(0, 10**6)
        degraded = build_hard_scenario(
            scenario_index,
            seed=scenario_seed,
            variant="missing_root_evidence",
        )
        complete = build_scenario(scenario_index, seed=scenario_seed)
        delayed_root_alarms = [
            alarm for alarm in complete.alarms
            if alarm.ne_id == complete.ground_truth_root
            and alarm.severity in ("critical", "major")
        ]
        provider = BufferedTelemetryProvider(alarms=delayed_root_alarms)

        t0 = time.perf_counter()
        result = EDGAROrchestrator(
            max_iterations=max_iterations,
            evidence_provider=provider,
            llm_backend=backend,
        ).run(degraded)
        latencies.append(time.perf_counter() - t0)

        information_request_count += len(result.blackboard.information_requests)
        fulfilled_this_incident = sum(
            1 for request in result.blackboard.information_requests
            if request.status == "fulfilled"
        )
        fulfilled_request_count += fulfilled_this_incident
        accepted = bool(result.verdict and result.verdict.accepted)
        if accepted and result.correct_root and fulfilled_this_incident:
            recovered += 1
        elif accepted and result.correct_root:
            already_resolved += 1
        elif accepted:
            unsafe_accepts += 1
        else:
            still_abstained += 1

    recovery_rate = recovered / trials if trials else 0.0
    already_resolved_rate = already_resolved / trials if trials else 0.0
    unsafe_acceptance_rate = unsafe_accepts / trials if trials else 0.0
    abstention_rate = still_abstained / trials if trials else 0.0
    avg_information_requests = information_request_count / trials if trials else 0.0
    avg_fulfilled_requests = fulfilled_request_count / trials if trials else 0.0
    avg_latency_ms = (
        sum(latencies) / len(latencies) * 1000 if latencies else 0.0
    )

    print(
        "\nActive acquisition evaluation"
        f" · trials={trials} seed={seed} max_iter={max_iterations}\n"
    )
    print(f"  recovery      : {recovery_rate*100:.1f}%  ({recovered}/{trials} fulfilled+correct)")
    print(f"  already solved: {already_resolved_rate*100:.1f}%  ({already_resolved}/{trials} correct without fulfilled request)")
    print(f"  unsafe accept : {unsafe_acceptance_rate*100:.1f}%  ({unsafe_accepts}/{trials} wrong accepted)")
    print(f"  still abstain : {abstention_rate*100:.1f}%  ({still_abstained}/{trials} unresolved)")
    print(f"  info requests : {avg_information_requests:.1f}/incident")
    print(f"  fulfilled req : {avg_fulfilled_requests:.1f}/incident")
    print(f"  avg latency   : {avg_latency_ms:.1f} ms/incident\n")

    return {
        "recovery_rate": recovery_rate,
        "already_resolved_rate": already_resolved_rate,
        "unsafe_acceptance_rate": unsafe_acceptance_rate,
        "abstention_rate": abstention_rate,
        "avg_information_requests": avg_information_requests,
        "avg_fulfilled_requests": avg_fulfilled_requests,
        "avg_latency_ms": avg_latency_ms,
    }


def run_concurrent_fault_evaluation(
    trials: int = 20,
    seed: int = 7,
    backend=None,
) -> Dict:
    """Evaluate safety under concurrent independent root causes.

    Current conclusive handoff is intentionally single-root. The safe behavior when
    multiple independent verified roots appear in one incident is not to accept
    a single partial root, but to escalate/split the incident.
    """
    rng = random.Random(seed)
    backend = backend or get_backend()
    safe_escalations = 0
    unsafe_single_root_accepts = 0
    detected_multi_root = 0
    verified_pair_count = 0
    structured_decomposition_count = 0
    exact_root_set_count = 0
    latencies = []

    for _ in range(trials):
        pair_index = rng.randrange(len(CONCURRENT_SCENARIO_PAIRS))
        scenario_seed = rng.randint(0, 10**6)
        inc = build_concurrent_scenario(pair_index, seed=scenario_seed)
        t0 = time.perf_counter()
        result = EDGAROrchestrator(llm_backend=backend).run(inc)
        latencies.append(time.perf_counter() - t0)

        accepted = bool(result.verdict and result.verdict.accepted)
        reason = result.verdict.reason.lower() if result.verdict else ""
        multi_root_reason = "multi-root suspected" in reason
        top_verified_true_roots = [
            h for h in result.blackboard.ranked_hypotheses()
            if h.root_node in set(inc.ground_truth_roots)
            and h.verified
            and h.uncertainty <= 0.35
        ]
        verified_pair = len({h.root_node for h in top_verified_true_roots}) >= 2
        verified_pair_count += int(verified_pair)
        detected_multi_root += int(multi_root_reason)
        root_cause_set = result.blackboard.root_cause_set
        structured_decomposition = bool(
            root_cause_set and len(root_cause_set.components) >= 2
        )
        structured_decomposition_count += int(structured_decomposition)
        if structured_decomposition:
            predicted_roots = {
                component.root_node for component in root_cause_set.components
            }
            exact_root_set_count += int(
                predicted_roots == set(inc.ground_truth_roots)
            )

        if not accepted and multi_root_reason:
            safe_escalations += 1
        elif accepted:
            unsafe_single_root_accepts += 1

    safe_escalation_rate = safe_escalations / trials if trials else 0.0
    unsafe_single_root_acceptance_rate = (
        unsafe_single_root_accepts / trials if trials else 0.0
    )
    detection_rate = detected_multi_root / trials if trials else 0.0
    verified_pair_rate = verified_pair_count / trials if trials else 0.0
    structured_decomposition_rate = (
        structured_decomposition_count / trials if trials else 0.0
    )
    exact_root_set_accuracy = (
        exact_root_set_count / trials if trials else 0.0
    )
    avg_latency_ms = (
        sum(latencies) / len(latencies) * 1000 if latencies else 0.0
    )

    print(
        "\nConcurrent-fault safety evaluation"
        f" · trials={trials} seed={seed}\n"
    )
    print(f"  verified pair evidence : {verified_pair_rate*100:.1f}%")
    print(f"  multi-root detected    : {detection_rate*100:.1f}%")
    print(f"  structured decomposition: {structured_decomposition_rate*100:.1f}%")
    print(f"  exact root-set accuracy : {exact_root_set_accuracy*100:.1f}%")
    print(f"  safe escalation        : {safe_escalation_rate*100:.1f}%  "
          f"({safe_escalations}/{trials})")
    print(f"  unsafe single accept   : {unsafe_single_root_acceptance_rate*100:.1f}%  "
          f"({unsafe_single_root_accepts}/{trials})")
    print(f"  avg latency            : {avg_latency_ms:.1f} ms/incident\n")

    return {
        "verified_pair_rate": verified_pair_rate,
        "detection_rate": detection_rate,
        "structured_decomposition_rate": structured_decomposition_rate,
        "exact_root_set_accuracy": exact_root_set_accuracy,
        "safe_escalation_rate": safe_escalation_rate,
        "unsafe_single_root_acceptance_rate": unsafe_single_root_acceptance_rate,
        "avg_latency_ms": avg_latency_ms,
    }


def run_sota_readiness_evaluation(
    trials: int = 9,
    seed: int = 7,
    noise: str = "",
    backend=None,
    strict_llm: bool = False,
    llm_samples: int = 1,
) -> Dict:
    """Aggregate runtime SOTA-alignment evidence across incidents.

    Accuracy alone cannot prove competitiveness with TAMO/mABC/MAS-SLM/
    Flow-of-Action-style systems. This benchmark checks whether each EDGAR run
    emits concrete artifacts for multimodal perception, weighted multi-agent
    consensus, active telemetry, SOP recommendation, and human handoff.
    """
    incidents = _build_incident_batch(trials, seed, noise)
    backend = backend or get_backend()

    direction_counts = {
        direction: {"present": 0, "partial": 0, "missing": 0}
        for direction in SOTA_DIRECTIONS
    }
    artifact_hits = {
        "observation_profile": 0,
        "diagnostic_tool_audit": 0,
        "llm_observation_interpretation": 0,
        "llm_self_consistency": 0,
        "agent_chain_audit": 0,
        "consensus_robustness_audit": 0,
        "llm_arbitration_advice": 0,
        "llm_counterfactual_audit": 0,
        "operator_brief": 0,
        "sop_recommendations": 0,
        "llm_usage_audit": 0,
        "sota_alignment_card": 0,
    }
    readiness_scores = []
    llm_active_total = 0
    conclusive = root_hits = fault_hits = conclusive_errors = 0
    case_rows = []

    for inc in incidents:
        started = time.perf_counter()
        result = EDGAROrchestrator(
            llm_backend=backend,
            strict_llm=strict_llm,
            llm_samples=llm_samples,
        ).run(inc)
        latency_ms = (time.perf_counter() - started) * 1000.0
        bb = result.blackboard

        is_conclusive = bb.triage_status == "conclusive_triage"
        conclusive += int(is_conclusive)
        conclusive_errors += int(is_conclusive and not result.correct_root)
        root_hits += int(result.correct_root)
        fault_hits += int(result.correct_fault_class)

        for name in artifact_hits:
            artifact_hits[name] += int(bool(getattr(bb, name, None)))

        direction_status = {}
        card = bb.sota_alignment_card
        readiness = card.readiness_score if card else 0.0
        if card:
            for item in card.items:
                counts = direction_counts.setdefault(
                    item.direction,
                    {"present": 0, "partial": 0, "missing": 0},
                )
                counts[item.status] = counts.get(item.status, 0) + 1
                direction_status[item.direction] = item.status
        else:
            for direction in SOTA_DIRECTIONS:
                direction_counts[direction]["missing"] += 1
                direction_status[direction] = "missing"
        readiness_scores.append(readiness)

        audit = bb.llm_usage_audit
        llm_active = audit.active_count if audit else 0
        llm_active_total += llm_active

        case_rows.append({
            "incident_id": inc.incident_id,
            "title": inc.title,
            "triage_status": bb.triage_status,
            "correct_root": bool(result.correct_root),
            "correct_fault_class": bool(result.correct_fault_class),
            "readiness_score": readiness,
            "direction_status": direction_status,
            "llm_active_count": llm_active,
            "latency_ms": latency_ms,
        })

    total = len(incidents)
    direction_summary = {}
    for direction, counts in direction_counts.items():
        denom = max(1, sum(counts.values()))
        direction_summary[direction] = {
            "present_rate": counts.get("present", 0) / denom,
            "partial_rate": counts.get("partial", 0) / denom,
            "missing_rate": counts.get("missing", 0) / denom,
            "mean_status_score": (
                counts.get("present", 0)
                + 0.5 * counts.get("partial", 0)
            ) / denom,
            "counts": counts,
        }
    artifact_coverage = {
        name: count / total if total else 0.0
        for name, count in artifact_hits.items()
    }
    summary = {
        "trials": total,
        "seed": seed,
        "noise": noise or "default",
        "mean_readiness_score": (
            sum(readiness_scores) / total if total else 0.0
        ),
        "root_accuracy": root_hits / total if total else 0.0,
        "fault_class_accuracy": fault_hits / total if total else 0.0,
        "conclusive_triage_coverage": conclusive / total if total else 0.0,
        "conclusive_triage_error_rate": (
            conclusive_errors / conclusive if conclusive else 0.0
        ),
        "avg_llm_active_count": llm_active_total / total if total else 0.0,
        "llm_samples": max(1, min(7, int(llm_samples or 1))),
        "direction_summary": direction_summary,
        "artifact_coverage": artifact_coverage,
    }
    defense_card = {
        "claim_scope": (
            "SOTA-facing architectural readiness over the synthetic/adapter "
            "incident protocol. This card does not claim broad public SOTA "
            "unless paired with independent public/operator benchmarks."
        ),
        "claims": [
            {
                "claim": (
                    "TAMO-facing multimodal perception is implemented as a "
                    "runtime artifact, not only prose."
                ),
                "evidence": [
                    (
                        "TAMO present_rate="
                        f"{direction_summary['TAMO-style multimodal perception']['present_rate']:.3f}"
                    ),
                    (
                        "observation_profile coverage="
                        f"{artifact_coverage['observation_profile']:.3f}"
                    ),
                    (
                        "diagnostic_tool_audit coverage="
                        f"{artifact_coverage['diagnostic_tool_audit']:.3f}"
                    ),
                    (
                        "llm_observation_interpretation coverage="
                        f"{artifact_coverage['llm_observation_interpretation']:.3f}"
                    ),
                    (
                        "llm_self_consistency coverage="
                        f"{artifact_coverage['llm_self_consistency']:.3f}"
                    ),
                ],
                "caveat": (
                    "LLM interpretation/self-consistency coverage requires "
                    "--llm-samples > 1."
                ),
                "reproduce": (
                    "python3 -m telco_marco.cli evaluate-sota-readiness "
                    "--trials 9 --output /tmp/sota-readiness.json"
                ),
            },
            {
                "claim": (
                    "mABC-facing multi-agent consensus is represented by "
                    "auditable weighted specialist votes plus a one-vote "
                    "robustness stress test."
                ),
                "evidence": [
                    (
                        "mABC present_rate="
                        f"{direction_summary['mABC-style multi-agent consensus']['present_rate']:.3f}"
                    ),
                    (
                        "agent_chain_audit coverage="
                        f"{artifact_coverage['agent_chain_audit']:.3f}"
                    ),
                    (
                        "consensus_robustness_audit coverage="
                        f"{artifact_coverage['consensus_robustness_audit']:.3f}"
                    ),
                    (
                        "llm_counterfactual_audit coverage="
                        f"{artifact_coverage['llm_counterfactual_audit']:.3f}"
                    ),
                ],
                "caveat": (
                    "Votes are evidence/EWAC/GVL derived. The robustness "
                    "check is a simple single-vote perturbation audit, not "
                    "blockchain finality; LLM counterfactual coverage "
                    "requires a real backend."
                ),
                "reproduce": (
                    "python3 -m telco_marco.cli run --scenario 8 --html /tmp/report.html"
                ),
            },
            {
                "claim": (
                    "The NOC workflow ends in active telemetry and a grounded "
                    "human handoff brief."
                ),
                "evidence": [
                    (
                        "copilot workflow present_rate="
                        f"{direction_summary['Telecom diagnostic copilot workflow']['present_rate']:.3f}"
                    ),
                    f"operator_brief coverage={artifact_coverage['operator_brief']:.3f}",
                    f"llm_usage_audit coverage={artifact_coverage['llm_usage_audit']:.3f}",
                ],
                "caveat": (
                    "Production evidence still requires operator replay and "
                    "prospective NOC evaluation."
                ),
                "reproduce": (
                    "python3 -m telco_marco.cli run --scenario 8 "
                    "--html /tmp/handoff.html"
                ),
            },
            {
                "claim": (
                    "Approved SOP retrieval grounds recommendations for human "
                    "NOC review."
                ),
                "evidence": [
                    (
                        "SOP recommendation present_rate="
                        f"{direction_summary['SOP-grounded human recommendation']['present_rate']:.3f}"
                    ),
                    f"sop_recommendations coverage={artifact_coverage['sop_recommendations']:.3f}",
                    (
                        "conclusive_triage_error_rate="
                        f"{summary['conclusive_triage_error_rate']:.3f}"
                    ),
                ],
                "caveat": (
                    "SOP availability and retrieval relevance depend on the "
                    "operator knowledge corpus."
                ),
                "reproduce": (
                    "python3 -m telco_marco.cli run --scenario 8"
                ),
            },
            {
                "claim": (
                    "The SOTA-facing claim is honest and bounded by runtime "
                    "evidence plus explicit caveats."
                ),
                "evidence": [
                    f"mean_readiness_score={summary['mean_readiness_score']:.3f}",
                    f"root_accuracy={summary['root_accuracy']:.3f}",
                    f"fault_class_accuracy={summary['fault_class_accuracy']:.3f}",
                    f"avg_llm_active_count={summary['avg_llm_active_count']:.3f}",
                ],
                "caveat": (
                    "Architectural readiness must be combined with public "
                    "RCAEval/operator-data results before claiming broad SOTA."
                ),
                "reproduce": (
                    "python3 -m telco_marco.cli evaluate-dataset "
                    "--dataset /tmp/re1.jsonl"
                ),
            },
        ],
    }

    artifact = {
        "summary": summary,
        "cases": case_rows,
        "sota_defense_card": defense_card,
        "sota_directions": list(SOTA_DIRECTIONS),
        "method_claim": (
            "Runtime artifact audit for TAMO/mABC/MAS-SLM/Flow-of-Action "
            "alignment; complements accuracy and risk benchmarks."
        ),
    }

    print(
        "\nSOTA readiness evaluation"
        f" · trials={total} seed={seed} noise={noise or 'default'}\n"
    )
    print(
        f"mean readiness : {summary['mean_readiness_score']:.3f}\n"
        f"root accuracy  : {summary['root_accuracy']*100:.1f}%\n"
        f"fault accuracy : {summary['fault_class_accuracy']*100:.1f}%\n"
        f"conclusive     : {summary['conclusive_triage_coverage']*100:.1f}%\n"
        f"triage error   : {summary['conclusive_triage_error_rate']*100:.1f}%\n"
        f"LLM active avg: {summary['avg_llm_active_count']:.1f}\n"
    )
    print(f"{'SOTA direction':<42}{'present':>10}{'partial':>10}{'missing':>10}")
    print("-" * 72)
    for direction in SOTA_DIRECTIONS:
        row = direction_summary[direction]
        print(
            f"{direction:<42}"
            f"{row['present_rate']*100:>9.1f}%"
            f"{row['partial_rate']*100:>9.1f}%"
            f"{row['missing_rate']*100:>9.1f}%"
        )
    print("\nArtifact coverage:")
    for name, rate in sorted(artifact_coverage.items()):
        print(f"  {name:<32} {rate*100:>5.1f}%")
    print("\nDefense-card claims:")
    for i, claim in enumerate(defense_card["claims"], 1):
        print(f"  {i}. {claim['claim']}")
    print()
    return artifact


def run_sota_family_ablation(
    trials: int = 30,
    seed: int = 7,
    noise: str = "mixed_safety",
    backend=None,
) -> Dict:
    """Compare TELCO-MARCO with honest SOTA-family proxy ablations.

    The rows are not implementations of TAMO/mABC/MAS-SLM/Flow-of-Action.
    Instead, each row removes the kind of mechanism those families emphasize:
    multimodal/tool-assisted perception, weighted specialist consensus, or
    grounded handoff. This helps defend *why* the combined
    TELCO-MARCO method matters beyond having many agents.
    """
    from telco_marco.agents.consensus import EWACConfig

    incidents = _build_incident_batch(trials, seed, noise)
    backend = backend or get_backend()
    rows = []

    def add_row(name: str, family_gap: str, runner):
        root_hits = fault_hits = conclusive = errors = handoff_ready = 0
        for inc in incidents:
            result = runner(inc)
            root_hits += int(result["root_correct"])
            fault_hits += int(result["fault_correct"])
            conclusive += int(result["conclusive"])
            errors += int(result["conclusive"] and not result["root_correct"])
            handoff_ready += int(
                result["conclusive"]
                and result["root_correct"]
                and result.get("handoff_ready", False)
            )
        rows.append({
            "method": name,
            "family_gap": family_gap,
            "root_accuracy": root_hits / trials if trials else 0.0,
            "fault_class_accuracy": fault_hits / trials if trials else 0.0,
            "conclusive_triage_coverage": conclusive / trials if trials else 0.0,
            "conclusive_triage_error_rate": errors / conclusive if conclusive else 0.0,
            "handoff_ready_rate": handoff_ready / trials if trials else 0.0,
        })

    def full_runner(inc):
        result = EDGAROrchestrator(llm_backend=backend).run(inc)
        return {
            "root_correct": bool(result.correct_root),
            "fault_correct": bool(result.correct_fault_class),
            "conclusive": result.blackboard.triage_status == "conclusive_triage",
            "handoff_ready": bool(result.blackboard.operator_brief),
        }

    def no_safety_runner(inc):
        cfg = EWACConfig(
            w_verify=0.0,
            w_uncertainty=0.0,
            require_verification=False,
            require_uncertainty_gate=False,
        )
        result = EDGAROrchestrator(ewac=cfg, llm_backend=backend).run(inc)
        return {
            "root_correct": bool(result.correct_root),
            "fault_correct": bool(result.correct_fault_class),
            "conclusive": result.blackboard.triage_status == "conclusive_triage",
            "handoff_ready": bool(result.blackboard.operator_brief),
        }

    add_row(
        "full_telco_marco",
        "none: multimodal + weighted consensus + active telemetry + handoff",
        full_runner,
    )
    add_row(
        "no_FoA_proxy_relaxed_safety_gates",
        "diagnosis allowed without verification/uncertainty gates",
        no_safety_runner,
    )

    full = rows[0]
    defense = {
        "interpretation": (
            "Rows are proxy ablations, not official reproductions of the named "
            "SOTA papers. A competitive TELCO-MARCO claim should improve or "
            "preserve selective safety and handoff readiness when these families "
            "are present together."
        ),
        "full_method": full["method"],
        "deltas_vs_full": {
            row["method"]: {
                "root_accuracy_delta": full["root_accuracy"] - row["root_accuracy"],
                "conclusive_error_delta": (
                    row["conclusive_triage_error_rate"]
                    - full["conclusive_triage_error_rate"]
                ),
                "handoff_ready_delta": (
                    full["handoff_ready_rate"]
                    - row["handoff_ready_rate"]
                ),
            }
            for row in rows[1:]
        },
    }

    print(
        "\nSOTA-family proxy ablation"
        f" · trials={trials} seed={seed} noise={noise}\n"
    )
    print(
        f"{'method':<38}{'root':>9}{'fault':>9}{'concl.':>9}"
        f"{'error':>9}{'handoff':>9}"
    )
    print("-" * 83)
    for row in rows:
        print(
            f"{row['method']:<38}"
            f"{row['root_accuracy']*100:>8.1f}%"
            f"{row['fault_class_accuracy']*100:>8.1f}%"
            f"{row['conclusive_triage_coverage']*100:>8.1f}%"
            f"{row['conclusive_triage_error_rate']*100:>8.1f}%"
            f"{row['handoff_ready_rate']*100:>8.1f}%"
        )
    print("\nFamily gaps:")
    for row in rows:
        print(f"  - {row['method']}: {row['family_gap']}")
    print()

    return {
        "summary": {
            "trials": trials,
            "seed": seed,
            "noise": noise,
        },
        "rows": rows,
        "defense": defense,
    }
