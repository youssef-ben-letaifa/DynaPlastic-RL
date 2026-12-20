"""Phase 2 mathematical correctness, parameter-matching, and sanity unit tests."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from src.algorithms.dp_cet import (
    CETConfig,
    CascadingEligibilityTraceBank,
    analytical_gamma_kernel,
    cascade_peak_delay,
    compute_exact_bptt_delay_alignment,
)
from src.algorithms.or_hp import OptimizationReadinessTracker, SmoothLeaky
from src.algorithms.dynaplastic_rl import AgentConfig, DynaPlasticAgent, VARIANT_NAMES
from src.neuro_alignment.surrogates import iaaft_surrogate_matrix


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_dp_cet_impulse_response_matches_analytical_gamma(order: int) -> None:
    alpha = 0.12
    T = 80
    bank = CascadingEligibilityTraceBank(
        dim=1,
        num_envs=1,
        cfg=CETConfig(order=order, alpha_base=alpha, dt=1.0, gated=False),
    )
    response = []
    # Unit impulse at t=0, zero input thereafter
    out0, _, _ = bank.step(torch.tensor([[1.0]]))
    response.append(float(out0.item()))
    for _ in range(1, T):
        out_t, _, _ = bank.step(torch.tensor([[0.0]]))
        response.append(float(out_t.item()))

    resp = torch.tensor(response, dtype=torch.float32)
    t_grid = torch.arange(T, dtype=torch.float32)
    exact = analytical_gamma_kernel(t_grid, order=order, alpha=alpha)

    # Normalize both to peak=1 for shape comparison
    resp_n = resp / resp.max().clamp(min=1e-12)
    exact_n = exact / exact.max().clamp(min=1e-12)

    # Wait: discrete impulse injected at stage 0 appears at stage n-1 after matrix exp propagation
    # => matches analytical t^(order-1) exp(-alpha t) at all t >= 1 within tight numerical error
    max_err = float((resp_n[1:] - exact_n[1:]).abs().max().item())
    assert max_err < 1e-4, f"Order {order} max normalized error {max_err}"

    # Verify peak delay matches tau_peak = (n - 1) / alpha (within 1 discrete step)
    expected_peak = cascade_peak_delay(order, alpha)
    measured_peak = int(torch.argmax(resp).item())
    assert abs(measured_peak - expected_peak) <= 1.5, f"Measured peak {measured_peak} vs expected {expected_peak}"


def test_smooth_leaky_derivative_strict_floor() -> None:
    x = torch.linspace(-100.0, 100.0, 20001, requires_grad=True)
    alpha = 0.05
    act = SmoothLeaky(alpha=alpha, beta=2.0, variant="softplus")
    y = act(x)
    grad = torch.autograd.grad(y.sum(), x)[0]
    analytic = act.derivative(x.detach())

    assert torch.allclose(grad, analytic, atol=1e-5)
    assert float(grad.min().item()) >= alpha - 1e-7
    assert float(grad[x.detach() > -15].min().item()) > alpha


def test_smooth_leaky_silu_documented_negative_dip() -> None:
    """Verify exact mathematical fact about SiLU-based variant near beta*x ~ -2.4."""
    x = torch.linspace(-20.0, 20.0, 4001)
    act_low = SmoothLeaky(alpha=0.05, beta=2.0, variant="silu")
    # At alpha=0.05, literal SiLU derivative dips slightly negative near beta*x = -2.4
    assert float(act_low.derivative(x).min().item()) < 0.0
    # At alpha=0.12 (> 0.0908), derivative stays strictly positive everywhere
    act_safe = SmoothLeaky(alpha=0.12, beta=2.0, variant="silu")
    assert float(act_safe.derivative(x).min().item()) > 0.0


def test_or_hp_turnover_zero_policy_shock() -> None:
    """Reinitializing low-readiness units with zeroed outgoing weights induces zero new-weight shock
    and exact forward preservation on silent/bias-compensated units."""
    torch.manual_seed(0)
    agent = DynaPlasticAgent(
        obs_dim=6,
        act_dim=3,
        is_discrete=True,
        cfg=AgentConfig(variant="dynaplastic_full", hidden_size=32, maturity_threshold=2, replacement_rate=0.15, seed=0),
    )
    obs = torch.randn(5, 6)
    h, ctx = agent.model.init_state(5)
    # Force units 0..4 to be silent/low-outgoing-weight (exact zero-shock invariant)
    with torch.no_grad():
        agent.model.gru.weight_ih[:, :5].zero_()
        out_before = agent.model.forward_step(obs, h, ctx)

    agent.readiness_tracker.step_count = 30
    agent.readiness_tracker.ages.fill_(30)
    agent.readiness_tracker.readiness = torch.linspace(0.01, 0.99, 32)
    agent.readiness_tracker.ema_grad_norm = torch.ones(32)
    agent.readiness_tracker.ema_grad_mean = torch.zeros(32)
    agent.readiness_tracker.last_activations = None

    class _GRUOut:
        def __init__(self, g: torch.nn.GRUCell) -> None:
            self.weight = g.weight_ih
            self.bias = g.bias_ih

    replaced = agent.readiness_tracker.maybe_turnover(
        incoming_layer=agent.model.encoder,
        outgoing_layers=[_GRUOut(agent.model.gru)],  # type: ignore[list-item]
        generator=agent.rng,
    )
    assert len(replaced) > 0

    with torch.no_grad():
        out_after = agent.model.forward_step(obs, h, ctx)

    max_policy_diff = float((out_after["policy_out"] - out_before["policy_out"]).abs().max().item())
    max_value_diff = float((out_after["value"] - out_before["value"]).abs().max().item())
    assert max_policy_diff < 1e-6, f"Policy shock on turnover: {max_policy_diff}"
    assert max_value_diff < 1e-6, f"Value shock on turnover: {max_value_diff}"

    # Verify newly randomized incoming weights produce ZERO forward change under a second re-draw
    with torch.no_grad():
        for idx in replaced:
            agent.model.encoder.weight[idx].normal_(0.0, 10.0)
        out_redrawn = agent.model.forward_step(obs, h, ctx)
    assert float((out_redrawn["policy_out"] - out_after["policy_out"]).abs().max().item()) < 1e-6

    # Also verify mean-activation bias compensation eliminates mean shift for active units
    with torch.no_grad():
        agent.model.gru.weight_ih[:, 6] = 0.5
        out_pre = agent.model.forward_step(obs, h, ctx)
        agent.readiness_tracker.last_activations = out_pre["enc"].detach()
        agent.readiness_tracker.readiness.fill_(1.0)
        agent.readiness_tracker.readiness[6] = 0.0
        agent.readiness_tracker.ages.fill_(30)
        agent.readiness_tracker.maybe_turnover(
            incoming_layer=agent.model.encoder,
            outgoing_layers=[_GRUOut(agent.model.gru)],  # type: ignore[list-item]
            generator=agent.rng,
        )
        # Check exact compensation on mean input vector
        assert float(agent.model.gru.weight_ih[:, 6].abs().max().item()) == 0.0


def test_parameter_matching_within_five_percent() -> None:
    obs_dim, act_dim = 8, 4
    ref_agent = DynaPlasticAgent(obs_dim=obs_dim, act_dim=act_dim, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96))
    target_params = ref_agent.count_parameters()
    for variant in VARIANT_NAMES:
        ag = DynaPlasticAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            cfg=AgentConfig(variant=variant, hidden_size=96),
            match_target_params=target_params,
        )
        n_p = ag.count_parameters()
        rel_err = abs(n_p - target_params) / float(target_params)
        assert rel_err <= 0.05, f"{variant}: {n_p} vs target {target_params} ({rel_err*100:.2f}%)"


def test_iaaft_surrogate_preserves_spectrum_and_distribution() -> None:
    t = np.linspace(0.0, 20.0, 256)
    X = np.column_stack([np.sin(t) + 0.3 * np.sin(3.1 * t), np.cos(0.7 * t)])
    S = iaaft_surrogate_matrix(X, seed=42, n_iter=30)
    # Marginal distribution preserved
    assert np.allclose(np.sort(X[:, 0]), np.sort(S[:, 0]), atol=1e-6)
    # Power spectrum preserved closely
    p_x = np.abs(np.fft.rfft(X[:, 0]))
    p_s = np.abs(np.fft.rfft(S[:, 0]))
    rel = np.linalg.norm(p_x - p_s) / np.linalg.norm(p_x)
    assert rel < 0.05


def test_bptt_delay_alignment_runs_finite() -> None:
    res = compute_exact_bptt_delay_alignment(hidden_size=24, delay=50, seed=0)
    for k in ("gae_cosine", "fixed_cet_cosine", "dp_cet_cosine"):
        assert math.isfinite(res[k])
        assert -1.001 <= res[k] <= 1.001
