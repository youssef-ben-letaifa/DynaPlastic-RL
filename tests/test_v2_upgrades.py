"""Unit tests for DynaPlastic-RL v2 mechanisms, oblique LEACE, and fixed LMM."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.algorithms.dp_cet import compute_multibank_cascade_credit_weights
from src.algorithms.dynaplastic_rl import AgentConfig, DynaPlasticAgent
from src.algorithms.or_hp import shift_gated_churn_coef
from src.neuro_alignment.alignment import (
    compute_oblique_leace,
    fit_mixed_effects_comparison,
    identity_trap_decomposition,
)


def test_shift_gated_churn_coef_behavior() -> None:
    assert abs(shift_gated_churn_coef(0.05, 0.2, kappa_shift=2.5, theta_shift=0.6) - 0.05) < 1e-12
    assert abs(shift_gated_churn_coef(0.05, 0.6, kappa_shift=2.5, theta_shift=0.6) - 0.05) < 1e-12
    high = shift_gated_churn_coef(0.05, 1.6, kappa_shift=2.5, theta_shift=0.6)
    expected = 0.05 * math.exp(-2.5)
    assert abs(high - expected) < 1e-12
    assert high < 0.005


def test_multibank_cascade_credit_weights_finite_and_bounded() -> None:
    T, B = 24, 2
    rewards = torch.zeros(T, B)
    rewards[-1] = 1.0
    values = torch.zeros(T, B)
    next_v = torch.zeros(B)
    dones = torch.zeros(T, B)
    alpha_seq = torch.full((T, B), 0.08)
    sal_seq = torch.full((T, B), 0.7)
    surp_seq = torch.linspace(0.0, 4.0, T).unsqueeze(1).expand(T, B)
    adv, ret = compute_multibank_cascade_credit_weights(
        rewards, values, next_v, dones, gamma=0.99, alpha_seq=alpha_seq, salience_seq=sal_seq, surprise_seq=surp_seq
    )
    assert adv.shape == (T, B) and ret.shape == (T, B)
    assert torch.isfinite(adv).all() and torch.isfinite(ret).all()
    assert float(adv[0, 0].item()) > 0.0


def test_v2_variants_parameter_matched_and_update_clean() -> None:
    target = DynaPlasticAgent(6, 4, is_discrete=True, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96)).count_parameters()
    for var in ("dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank", "ppo_gamma2", "c_chain_tuned", "ppo_lstm"):
        cfg = AgentConfig(
            variant=var,
            hidden_size=96,
            cascade_order=2 if var in ("dynaplastic_v2", "dynaplastic_v2_noshift", "ppo_gamma2") else 3,
            churn_coef=0.05 if var in ("dynaplastic_v2", "dynaplastic_v2_multibank") else (0.01 if var == "c_chain_tuned" else 0.1),
            rollout_len=8,
            ppo_epochs=1,
            seed=0,
        )
        ag = DynaPlasticAgent(6, 4, is_discrete=True, cfg=cfg, match_target_params=target)
        rel = abs(ag.count_parameters() - target) / float(target)
        assert rel < 0.03, f"{var}: param mismatch {rel:.4f} (params={ag.count_parameters()}, target={target})"
        h, ctx = ag.model.init_state(1)
        rollout = {
            "obs": torch.randn(8, 1, 6),
            "actions": torch.zeros(8, 1, dtype=torch.long),
            "log_probs": torch.full((8, 1), -1.386),
            "rewards": torch.randn(8, 1) * 0.1,
            "dones": torch.zeros(8, 1),
            "values": torch.zeros(8, 1),
            "next_value": torch.zeros(1),
            "init_h": h,
            "init_ctx": ctx,
            "alpha_seq": torch.full((8, 1), 0.08),
            "salience_seq": torch.full((8, 1), 0.5),
            "surprise_seq": torch.full((8, 1), 1.5),
        }
        stats = ag.update_from_rollout(rollout)
        assert math.isfinite(stats["loss"])
        if var in ("dynaplastic_v2", "dynaplastic_v2_multibank"):
            assert stats["eff_churn_coef"] < 0.05  # surprise 1.5 > theta 0.6 releases churn!


def test_oblique_leace_exact_zero_cross_covariance_and_differs_from_orthogonal() -> None:
    rng = np.random.default_rng(7)
    n, d = 180, 6
    subj = np.repeat(np.arange(6), n // 6)
    task = np.tile(np.arange(3), n // 3)
    # Construct strongly anisotropic correlated features entangled with subject
    A = rng.normal(size=(d, d))
    A[:, 0] *= 5.0
    raw = rng.normal(size=(n, d)) @ A
    raw[:, 0] += 2.0 * (subj - 2.5)
    raw[:, 1] += 1.2 * (subj - 2.5) + 1.5 * (task - 1.0)
    Xc = raw - raw.mean(axis=0, keepdims=True)

    X_ob, cov_res = compute_oblique_leace(Xc, subj, reg_rel=1e-9)
    assert cov_res < 1e-7, f"Expected near-zero oblique LEACE covariance residual, got {cov_res}"

    decomp = identity_trap_decomposition(raw, subj, task)
    assert decomp["oblique_leace_max_cov_residual"] < 1e-5
    assert decomp["orthogonal_subject_var_frac"] < 1e-8
    assert decomp["oblique_leace_subject_var_frac"] < 1e-5
    # Verify anisotropic covariance causes oblique LEACE to differ from plain orthogonal erasure
    assert not np.allclose(decomp["erased_latents"], decomp["oblique_erased_latents"], atol=1e-3)


def test_fixed_lmm_separates_random_effect_ratio_and_reports_icc() -> None:
    rng = np.random.default_rng(11)
    n_animals = 12
    animal_eff = rng.normal(0.0, 0.05, size=n_animals)
    vals, mods, anims = [], [], []
    for ai in range(n_animals):
        for m, eff in (("dynaplastic_full", 0.0), ("fixed_cet", 0.01), ("ppo_gru", -0.005)):
            vals.append(0.04 + eff + animal_eff[ai] + rng.normal(0.0, 0.005))
            mods.append(m)
            anims.append(f"M{ai:02d}")
    res = fit_mixed_effects_comparison(np.array(vals), np.array(mods), np.array(anims), reference_label="dynaplastic_full")
    assert res["converged"]
    assert all(not k.endswith(" Var") for k in res["coefficients"]), f"Random effect leaked into coefficients: {res['coefficients'].keys()}"
    re_info = res["random_effects"]
    assert re_info["sigma_u2"] > 0.0 and re_info["sigma_e2"] > 0.0
    assert abs(re_info["variance_ratio_u_over_e"] - re_info["sigma_u2"] / re_info["sigma_e2"]) < 1e-9
    expected_icc = re_info["sigma_u2"] / (re_info["sigma_u2"] + re_info["sigma_e2"])
    assert abs(re_info["icc"] - expected_icc) < 1e-9
    assert re_info["icc"] > 0.85
