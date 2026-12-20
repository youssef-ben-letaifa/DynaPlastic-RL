"""Phase 1 mandatory pre-flight leakage, split, and temporal causality tests."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from src.envs.cognitive_suite import NonStationaryNeuroGymEnv
from src.envs.motor_suite import NonStationaryMotorWrapper, MotorRegimeSpec, ThreeCompartmentFatigue
from src.neuro_alignment.data_loaders import (
    MANIFEST_PATH,
    make_animal_disjoint_splits,
    make_condition_disjoint_splits,
)
from src.neuro_alignment.alignment import nested_disjoint_ridge_predictivity
from src.algorithms.dp_cet import CETConfig, CascadingEligibilityTraceBank


def test_animal_disjoint_split_zero_overlap() -> None:
    subjects = np.repeat([f"mouse_{i:02d}" for i in range(12)], 25)
    labels = make_animal_disjoint_splits(subjects, train_frac=0.6, val_frac=0.2, seed=0)
    tr = set(subjects[labels == "train"])
    va = set(subjects[labels == "val"])
    te = set(subjects[labels == "test"])
    assert tr and va and te
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)
    assert tr | va | te == set(subjects)


def test_condition_disjoint_split_zero_overlap() -> None:
    conds = np.repeat(np.arange(16), 20)
    labels = make_condition_disjoint_splits(conds, train_frac=0.6, val_frac=0.2, seed=1)
    tr = set(conds[labels == "train"])
    va = set(conds[labels == "val"])
    te = set(conds[labels == "test"])
    assert tr and va and te
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)


def test_reward_delay_zero_cross_episode_leakage() -> None:
    env = NonStationaryNeuroGymEnv(
        task_name="PerceptualDecisionMaking-v0",
        episodes_per_regime=5,
        max_episode_steps=40,
        reward_delay=15,
        seed=0,
    )
    try:
        obs, info = env.reset(seed=0)
        assert len(env._delay_buffer) == 0
        raw_sum = 0.0
        deliv_sum = 0.0
        for _ in range(45):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            raw_sum += info["raw_reward"]
            deliv_sum += r
            if term or trunc:
                break
        # Total delivered reward within an episode equals total raw reward generated in that episode
        assert np.isclose(raw_sum, deliv_sum, atol=1e-5)
        # After reset, buffer must be strictly empty (zero cross-episode reward carryover)
        env.reset()
        assert len(env._delay_buffer) == 0
    finally:
        env.close()


def test_fatigue_and_motor_physics_reset_non_cumulative() -> None:
    regimes = [
        MotorRegimeSpec(regime_id=0, mass_scale=0.5, friction_scale=0.8, fatigue_rate=0.02),
        MotorRegimeSpec(regime_id=1, mass_scale=2.0, friction_scale=1.6, fatigue_rate=0.02),
    ]
    env = NonStationaryMotorWrapper(env_id="Reacher-v4", episodes_per_regime=1, regimes=regimes, seed=0)
    try:
        base_mass = env._base_body_mass.copy()
        env.reset(seed=0)
        assert np.allclose(env.env.unwrapped.model.body_mass, base_mass * 0.5)
        # Drive high load to verify fatigue reduces effective force
        mult = env.fatigue.step(np.ones(env.action_space.shape))
        assert np.all(mult <= 1.0)
        for _ in range(60):
            _, _, term, trunc, _ = env.step(np.ones(env.action_space.shape, dtype=np.float32))
            if term or trunc:
                break
        env.reset()
        # Mass should be exactly 2.0x base (NOT 2.0 * 0.5x!)
        assert np.allclose(env.env.unwrapped.model.body_mass, base_mass * 2.0)
        assert np.allclose(env.fatigue.m_f, 0.0)
    finally:
        env.close()


def test_eligibility_trace_strict_causality() -> None:
    """Changing future local gradients at t+1 cannot alter trace state emitted at t."""
    bank1 = CascadingEligibilityTraceBank(dim=8, num_envs=2, cfg=CETConfig(order=3, alpha_base=0.1, gated=True))
    bank2 = CascadingEligibilityTraceBank(dim=8, num_envs=2, cfg=CETConfig(order=3, alpha_base=0.1, gated=True))
    g0 = torch.randn(2, 8)
    s0 = torch.tensor([0.5, 1.5])
    out1, _, _ = bank1.step(g0, surprise=s0)
    out2, _, _ = bank2.step(g0, surprise=s0)
    assert torch.allclose(out1, out2)
    # Diverging step t+1 does not affect already-emitted out1/out2
    bank1.step(torch.zeros(2, 8), surprise=torch.tensor([0.1, 0.1]))
    bank2.step(torch.randn(2, 8) * 100.0, surprise=torch.tensor([9.0, 9.0]))
    assert torch.allclose(out1, out2)


def test_nested_ridge_scaler_no_leakage_random_data() -> None:
    """On independent pure-noise data across disjoint groups, mean out-of-fold r stays near 0."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(240, 32))
    Y = rng.normal(size=(240, 16))
    groups = np.repeat(np.arange(12), 20)
    res = nested_disjoint_ridge_predictivity(X, Y, groups=groups, noise_ceiling_r=1.0)
    assert abs(res["mean_r"]) < 0.25


def test_split_manifests_if_present() -> None:
    """If real neural split manifests have been generated, assert strict zero overlap."""
    if not MANIFEST_PATH.exists():
        pytest.skip("Real neural split manifest not generated yet.")
    manifests = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for name, info in manifests.items():
        splits = info["splits"]
        if info["metadata"].get("split_strategy", "").startswith("animal_disjoint"):
            tr = set(splits["train"]["subjects"])
            va = set(splits["val"]["subjects"])
            te = set(splits["test"]["subjects"])
            assert tr.isdisjoint(va), f"Subject leak train/val in {name}"
            assert tr.isdisjoint(te), f"Subject leak train/test in {name}"
            assert va.isdisjoint(te), f"Subject leak val/test in {name}"
        elif "condition_disjoint" in info["metadata"].get("split_strategy", ""):
            tr = set(splits["train"]["conditions"])
            va = set(splits["val"]["conditions"])
            te = set(splits["test"]["conditions"])
            assert tr.isdisjoint(va), f"Condition leak train/val in {name}"
            assert tr.isdisjoint(te), f"Condition leak train/test in {name}"
            assert va.isdisjoint(te), f"Condition leak val/test in {name}"
