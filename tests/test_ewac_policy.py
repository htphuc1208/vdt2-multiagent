import json

import pytest

from telco_marco.agents.consensus import EWACConfig
from telco_marco.ewac_policy import (
    EWACPolicyError,
    apply_policy_to_config,
    calibrate_score,
    constrained_weight_search,
    fit_reliability_calibrator,
    load_ewac_policy,
    score_components,
)


def _case(case_id, scoreish, correct, verified=True):
    return {
        "case_id": case_id,
        "truth_roots": ["ROOT"],
        "truth_fault_classes": ["fault"],
        "single_root": True,
        "candidates": [
            {
                "candidate_id": f"{case_id}-top",
                "root": "ROOT" if correct else "OTHER",
                "fault_class": "fault",
                "components": {
                    "E": scoreish,
                    "S": scoreish,
                    "G": scoreish,
                    "P": 0.0,
                    "T": scoreish,
                    "K": scoreish,
                    "D": scoreish,
                    "CP": 0.0,
                    "LA": 0.0,
                    "LC": 0.0,
                    "R": 0.0,
                    "V": 1.0 if verified else 0.0,
                    "U": 0.05,
                },
                "verified": verified,
                "uncertainty": 0.05,
                "profile_based": False,
                "automation_eligible": True,
                "correct": correct,
            }
        ],
    }


def test_score_components_clamps_and_respects_penalty_signs():
    cfg = EWACConfig()
    weights = {
        "w_evidence": cfg.w_evidence,
        "w_corroboration": cfg.w_corroboration,
        "w_causal": cfg.w_causal,
        "w_prior": cfg.w_prior,
        "w_precedence": cfg.w_precedence,
        "w_counterfactual": cfg.w_counterfactual,
        "w_direct": cfg.w_direct,
        "w_llm_advice": cfg.w_llm_advice,
        "w_llm_consistency": cfg.w_llm_consistency,
        "w_rebuttal": cfg.w_rebuttal,
        "w_verify": cfg.w_verify,
        "w_uncertainty": cfg.w_uncertainty,
        "score_normalizer": cfg.score_normalizer,
    }
    strong = {key: 1.0 for key in ("E", "S", "G", "P", "T", "K", "D", "V")}
    strong.update({"LA": 0.0, "LC": 0.0, "R": 0.0, "U": 0.0, "CP": 0.0})
    weak = dict(strong, R=1.0, U=1.0, V=0.0)

    assert score_components(strong, weights) > score_components(weak, weights)
    assert 0.0 <= score_components(strong, weights) <= 1.0


def test_calibrator_is_deterministic_monotone_and_clamped():
    calibrator = fit_reliability_calibrator(
        [(0.2, False), (0.2, True), (0.8, True), (0.8, True)],
        bins=4,
        shrinkage=1.0,
    )

    low = calibrate_score(0.2, calibrator)
    high = calibrate_score(0.8, calibrator)
    assert 0.0 <= low <= high <= 1.0
    assert calibrate_score(-1.0, calibrator) >= 0.0
    assert calibrate_score(2.0, calibrator) <= 1.0


def test_constrained_search_keeps_weights_non_negative_and_gates_fixed():
    cfg = EWACConfig()
    base_weights = {
        field: getattr(cfg, field)
        for field in (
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
    }
    base_weights["score_normalizer"] = cfg.score_normalizer
    cases = [
        _case("ok-1", 0.9, True),
        _case("ok-2", 0.8, True),
        _case("bad-1", 0.2, False),
        _case("blocked", 0.95, True, verified=False),
    ]

    result = constrained_weight_search(
        cases,
        base_weights,
        thresholds=(0.35, 0.55),
        target_risk=1.0,
        alpha=0.05,
    )

    assert all(value >= 0.0 for value in result["weights"].values())
    records = result["selected"]["records"]
    blocked = next(row for row in records if row["case_id"] == "blocked")
    assert blocked["selection_eligible"] is False
    assert blocked["accepted"] is False


def test_malformed_policy_fails_closed(tmp_path):
    path = tmp_path / "bad-policy.json"
    path.write_text(json.dumps({
        "schema": "telco-marco-ewac-policy-v1",
        "weights": {"w_evidence": -1.0},
        "gates": {
            "require_verification": False,
            "require_uncertainty_gate": True,
            "require_agent_chain_gate": True,
        },
        "operating_point": {"score_threshold": 0.5},
    }), encoding="utf-8")

    with pytest.raises(EWACPolicyError):
        load_ewac_policy(path)

    cfg = EWACConfig(policy_path=str(path))
    from telco_marco.agents.consensus import JudgeAgent
    from telco_marco.data.knowledge import KnowledgeBase

    judge = JudgeAgent(KnowledgeBase(), cfg)
    assert judge.cfg.policy_source == "default_interpretable"
    assert judge.cfg.policy_error


def test_apply_policy_to_config_keeps_hard_gates_enabled(tmp_path):
    cfg = EWACConfig()
    weights = {
        field: getattr(cfg, field)
        for field in (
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
    }
    weights["score_normalizer"] = cfg.score_normalizer
    policy = {
        "schema": "telco-marco-ewac-policy-v1",
        "policy_id": "ewac-pol-test",
        "policy_source": "calibration_constrained_search",
        "weights": weights,
        "gates": {
            "require_verification": True,
            "require_uncertainty_gate": True,
            "require_agent_chain_gate": True,
            "max_uncertainty": 0.3,
            "min_margin": 0.2,
        },
        "operating_point": {"score_threshold": 0.6},
        "calibrator": None,
    }

    apply_policy_to_config(cfg, policy)
    assert cfg.require_verification is True
    assert cfg.require_uncertainty_gate is True
    assert cfg.require_agent_chain_gate is True
    assert cfg.max_uncertainty == 0.3
    assert cfg.delta == 0.2
    assert cfg.tau == 0.6
    assert cfg.policy_id == "ewac-pol-test"
