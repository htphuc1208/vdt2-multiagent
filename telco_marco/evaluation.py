"""Evaluation harness: TELCO-MARCO vs baselines over randomized incidents.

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

from telco_marco.baselines import METHODS
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.adapters import BufferedTelemetryProvider
from telco_marco.data.generator import (CONCURRENT_SCENARIO_PAIRS,
                                        SCENARIO_LIBRARY, IncidentGenerator,
                                        build_concurrent_scenario,
                                        build_hard_scenario, build_scenario)
from telco_marco.llm.backend import MockLLM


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


def run_evaluation(trials: int = 20, seed: int = 7, noise: str = "") -> Dict:
    incidents = _build_incident_batch(trials, seed, noise)

    results: Dict[str, Dict[str, float]] = {}
    for name, fn in METHODS.items():
        root_hits = fc_hits = 0
        for inc in incidents:
            pred_root, pred_fc = fn(inc)
            root_hits += int(pred_root == inc.ground_truth_root)
            fc_hits += int(pred_fc == inc.ground_truth_fault_class)
        results[name] = {
            "root_acc": root_hits / trials,
            "fault_class_acc": fc_hits / trials,
        }

    # Extended metrics for the full method: calibration, abstention, precision/recall, latency
    conf_correct, conf_wrong = [], []
    accepted_count = 0
    true_positive = 0   # accepted AND correct root
    false_positive = 0  # accepted AND wrong root
    false_negative = 0  # NOT accepted (abstained) but ground truth exists
    latencies = []
    evidence_request_count = 0

    for inc in incidents:
        t0 = time.perf_counter()
        res = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)
        latencies.append(time.perf_counter() - t0)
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
    """Evaluate a one-call direct LLM against the selective EDGAR method."""
    from telco_marco.llm.rca_baseline import predict_direct_llm

    incidents = _build_incident_batch(trials, seed, noise)

    llm_accepted = llm_correct = llm_wrong = 0
    edgar_accepted = edgar_correct = edgar_wrong = 0
    for inc in incidents:
        pred = predict_direct_llm(inc, backend)
        if not pred.abstained:
            llm_accepted += 1
            hit = pred.root_node == inc.ground_truth_root
            llm_correct += int(hit)
            llm_wrong += int(not hit)

        result = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)
        if result.verdict and result.verdict.accepted:
            edgar_accepted += 1
            edgar_correct += int(result.correct_root)
            edgar_wrong += int(not result.correct_root)

    rows = {
        "direct_llm": {
            "accept_rate": llm_accepted / trials,
            "correct_accept_rate": llm_correct / trials,
            "unsafe_acceptance_rate": llm_wrong / trials,
        },
        "telco_marco": {
            "accept_rate": edgar_accepted / trials,
            "correct_accept_rate": edgar_correct / trials,
            "unsafe_acceptance_rate": edgar_wrong / trials,
        },
    }
    print(f"\nDirect-LLM comparison · trials={trials} seed={seed} noise={noise or 'default'}\n")
    print(f"{'method':<18}{'accept':>10}{'correct accept':>18}{'unsafe accept':>17}")
    print("-" * 63)
    for name, values in rows.items():
        print(
            f"{name:<18}{values['accept_rate']*100:>9.1f}%"
            f"{values['correct_accept_rate']*100:>17.1f}%"
            f"{values['unsafe_acceptance_rate']*100:>16.1f}%"
        )
    print()
    return rows


def _collect_selective_records(incidents) -> list:
    records = []
    for inc in incidents:
        result = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)
        verdict = result.verdict
        if not verdict or not verdict.chosen_hypothesis_id:
            records.append({
                "score": 0.0,
                "margin": 0.0,
                "verified": False,
                "uncertainty": 1.0,
                "correct": False,
            })
            continue
        top = result.blackboard.hypotheses[verdict.chosen_hypothesis_id]
        records.append({
            "score": verdict.confidence,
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
    carry no automation risk, so the bound is defined as 0 for selection logic.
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
) -> Dict:
    """Risk-coverage benchmark for selective root-cause automation.

    RCA systems should not be judged only by top-1 accuracy. In operations, the
    critical question is: at what coverage can the system automate while keeping
    accepted-error risk under a policy budget? This function compares a naïve
    score-only accept rule with TELCO-MARCO's full EWAC-U gates.
    """
    if thresholds is None:
        thresholds = (0.35, 0.45, 0.55, 0.65, 0.75)

    incidents = _build_incident_batch(trials, seed, noise)
    records = _collect_selective_records(incidents)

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
) -> Dict:
    """Split calibration/test evaluation for risk-controlled automation.

    `evaluate-risk` reports a curve on one batch. This stricter benchmark picks
    the operating threshold on a calibration batch, then evaluates that fixed
    policy on a held-out batch. It is closer to how an operator would tune a
    selective RCA controller before deployment.
    """
    if thresholds is None:
        thresholds = (0.35, 0.45, 0.55, 0.65, 0.75)

    calibration = _collect_selective_records(
        _build_incident_batch(calibration_trials, seed, noise)
    )
    test = _collect_selective_records(
        _build_incident_batch(test_trials, seed + 10_000, noise)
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
) -> Dict:
    """Risk-bound operating point selection with binomial confidence bounds.

    This is stricter than empirical risk-control: a threshold is feasible only
    if the one-sided upper confidence bound of accepted-error risk is below the
    operator's risk budget. It prevents claiming safety from a small calibration
    split merely because the empirical error count happened to be zero.
    """
    if thresholds is None:
        thresholds = (0.35, 0.45, 0.55, 0.65, 0.75)

    calibration = _collect_selective_records(
        _build_incident_batch(calibration_trials, seed, noise)
    )
    test = _collect_selective_records(
        _build_incident_batch(test_trials, seed + 20_000, noise)
    )
    accept_fn = _ewac_u_accept_fn(max_uncertainty, min_margin)
    calibration_rows = []
    for threshold in thresholds:
        row = _summarize_selective_policy(
            calibration, "ewac_u_gated", accept_fn, threshold
        )
        row["risk_upper_bound"] = _binomial_error_upper_bound(
            row["wrong"], row["accepted"], alpha=alpha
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
        "target_risk": target_risk,
    }


def run_active_acquisition_evaluation(
    trials: int = 20, seed: int = 7, max_iterations: int = 2
) -> Dict:
    """Evaluate abstain->request->observe->re-diagnose recovery.

    Each trial starts from a missing-root-evidence incident (root alarm and
    root ERROR log removed). A deterministic provider releases only delayed
    root alarms from the matching complete incident. The expected safe behavior
    is: first iteration abstains and requests telemetry; second iteration uses
    the newly fulfilled evidence to accept the true root.
    """
    rng = random.Random(seed)
    recovered = unsafe_accepts = still_abstained = 0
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
            llm_backend=MockLLM(),
        ).run(degraded)
        latencies.append(time.perf_counter() - t0)

        information_request_count += len(result.blackboard.information_requests)
        fulfilled_request_count += sum(
            1 for request in result.blackboard.information_requests
            if request.status == "fulfilled"
        )
        accepted = bool(result.verdict and result.verdict.accepted)
        if accepted and result.correct_root:
            recovered += 1
        elif accepted:
            unsafe_accepts += 1
        else:
            still_abstained += 1

    recovery_rate = recovered / trials if trials else 0.0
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
    print(f"  recovery      : {recovery_rate*100:.1f}%  ({recovered}/{trials} correct accepted)")
    print(f"  unsafe accept : {unsafe_acceptance_rate*100:.1f}%  ({unsafe_accepts}/{trials} wrong accepted)")
    print(f"  still abstain : {abstention_rate*100:.1f}%  ({still_abstained}/{trials} unresolved)")
    print(f"  info requests : {avg_information_requests:.1f}/incident")
    print(f"  fulfilled req : {avg_fulfilled_requests:.1f}/incident")
    print(f"  avg latency   : {avg_latency_ms:.1f} ms/incident\n")

    return {
        "recovery_rate": recovery_rate,
        "unsafe_acceptance_rate": unsafe_acceptance_rate,
        "abstention_rate": abstention_rate,
        "avg_information_requests": avg_information_requests,
        "avg_fulfilled_requests": avg_fulfilled_requests,
        "avg_latency_ms": avg_latency_ms,
    }


def run_concurrent_fault_evaluation(
    trials: int = 20,
    seed: int = 7,
) -> Dict:
    """Evaluate safety under concurrent independent root causes.

    Current remediation is intentionally single-root. The safe behavior when
    multiple independent verified roots appear in one incident is not to accept
    a single partial root, but to escalate/split the incident.
    """
    rng = random.Random(seed)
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
        result = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)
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
