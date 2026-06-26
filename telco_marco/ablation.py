"""Ablation study: quantify the contribution of each novel EWAC component.

Disables one mechanism at a time (by zeroing its weight / relaxing its gate) and
measures Top-1 root accuracy. Run:
    python3 -m telco_marco.ablation [--trials N] [--seed S]
"""
from __future__ import annotations

import argparse
import random

from telco_marco.agents.consensus import EWACConfig
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.generator import SCENARIO_LIBRARY, IncidentGenerator
from telco_marco.llm.backend import MockLLM


def _incidents(trials, seed, noise=None):
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        root, fc, title = rng.choice(SCENARIO_LIBRARY)
        out.append(IncidentGenerator(seed=rng.randint(0, 10**6))
                   .generate(root, fc, title=title, noise=rng.randint(0, 4),
                             noise_model=noise))
    return out


CONFIGS = {
    "full": EWACConfig(),
    "-precedence (no T)": EWACConfig(w_precedence=0.0),
    "-verification score (no V weight)": EWACConfig(w_verify=0.0),
    "-counterfactual propagation (no K)": EWACConfig(w_counterfactual=0.0),
    "-uncertainty score (no U weight)": EWACConfig(w_uncertainty=0.0),
    "-safety gates (accept unverified/high-U)": EWACConfig(
        w_verify=0.0, w_uncertainty=0.0,
        require_verification=False, require_uncertainty_gate=False,
    ),
    "-causal (no G/TACG parsimony)": EWACConfig(w_causal=0.0),
    "-historical (no ticket prior)": EWACConfig(w_prior=0.0),
    "-adversarial (no rebuttal R)": EWACConfig(w_rebuttal=0.0),
}


def run_ablation(trials=40, seed=7, noise=None):
    from telco_marco.data.generator import (
        MissingRootAlarmNoise, MissingRootEvidenceNoise
    )
    from telco_marco.data.noise import hard_composite
    if noise == "hard":
        nm = hard_composite()
    elif noise == "missing_root":
        nm = MissingRootAlarmNoise()
    elif noise == "missing_root_evidence":
        nm = MissingRootEvidenceNoise()
    else:
        nm = None
    incs = _incidents(trials, seed, nm)
    print(f"\nTELCO-MARCO ablation  ·  trials={trials}  seed={seed}\n")
    print(f"{'configuration':<42}{'root_acc':>10}{'accept':>10}"
          f"{'wrong_accept':>14}{'e2e':>10}")
    print("-" * 86)
    for name, cfg in CONFIGS.items():
        hits = accepts = wrong_accepts = e2e = 0
        for inc in incs:
            res = EDGAROrchestrator(ewac=cfg, llm_backend=MockLLM()).run(inc)
            acc = res.verdict and res.verdict.accepted
            if acc:
                accepts += 1
                wrong_accepts += int(not res.correct_root)
            hits += int(res.correct_root)
            # end-to-end success = accepted correct root (=> remediation executed)
            e2e += int(acc and res.correct_root)
        print(f"{name:<42}{hits/trials*100:>9.1f}%"
              f"{accepts/trials*100:>9.1f}%"
              f"{wrong_accepts/trials*100:>13.1f}%"
              f"{e2e/trials*100:>9.1f}%")
    print("-" * 86)
    print("(root_acc = top-1 correct; accept_rate = verdicts accepted; "
          "wrong_accept = unsafe accepted error; "
          "e2e = accepted+correct => remediation executed)\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--noise", type=str, default="")
    a = ap.parse_args()
    run_ablation(a.trials, a.seed, a.noise)
