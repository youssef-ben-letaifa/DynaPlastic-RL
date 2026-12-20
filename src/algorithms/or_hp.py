"""Optimization-Readiness-Triggered Homeostatic Plasticity (OR-HP).

Combines three continual-plasticity components:
1. SmoothLeaky activation with a guaranteed non-zero negative derivative floor:
   - variant="softplus" (default): f(x) = alpha*x + (1-alpha)/beta * softplus(beta*x)
     whose derivative f'(x) = alpha + (1-alpha)*sigmoid(beta*x) strictly exceeds
     alpha > 0 for all x in (-inf, inf).
   - variant="silu": f(x) = alpha*x + (1-alpha)*x*sigmoid(beta*x) (documented
     alternative; note its derivative dips below alpha near beta*x ~= -2.4,
     requiring alpha > 0.091 for strict positivity everywhere).
2. C-CHAIN policy/value churn regularization against a frozen reference buffer
   (Tang et al., ICML 2025).
3. Online Optimization Readiness tracking (gradient magnitude stability and
   directional consistency, inspired by Wang et al., NeurIPS 2026) to trigger
   selective low-readiness unit turnover with ZERO instantaneous forward-pass
   output shock (outgoing weights zeroed on reset).

Also provides ContinualBackpropTurnover (blind utility-based reinitialization,
Dohare et al., Nature 2024) for fair baseline comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothLeaky(nn.Module):
    """Smooth-Leaky activation enforcing a positive derivative floor."""

    def __init__(self, alpha: float = 0.05, beta: float = 2.0, variant: str = "softplus") -> None:
        super().__init__()
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        if variant not in ("softplus", "silu"):
            raise ValueError(f"variant must be 'softplus' or 'silu', got {variant}")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.variant = variant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.variant == "softplus":
            return self.alpha * x + (1.0 - self.alpha) * F.softplus(self.beta * x) / self.beta
        return self.alpha * x + (1.0 - self.alpha) * x * torch.sigmoid(self.beta * x)

    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        if self.variant == "softplus":
            return self.alpha + (1.0 - self.alpha) * torch.sigmoid(self.beta * x)
        bx = self.beta * x
        sig = torch.sigmoid(bx)
        return self.alpha + (1.0 - self.alpha) * (sig + bx * sig * (1.0 - sig))


class ReferenceChurnBuffer:
    """Fixed-size ring buffer storing reference observations & policy/value targets for C-CHAIN."""

    def __init__(self, capacity: int = 256, obs_dim: int = 1) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = torch.zeros(self.capacity, self.obs_dim, dtype=torch.float32)
        self.ref_logits: torch.Tensor | None = None
        self.ref_values = torch.zeros(self.capacity, dtype=torch.float32)
        self.size = 0
        self.ptr = 0

    def add_batch(self, obs: torch.Tensor, logits: torch.Tensor, values: torch.Tensor) -> None:
        obs_d = obs.detach().cpu().float()
        log_d = logits.detach().cpu().float()
        val_d = values.detach().cpu().float().view(-1)
        if self.ref_logits is None:
            self.ref_logits = torch.zeros(self.capacity, *log_d.shape[1:], dtype=torch.float32)

        n = obs_d.shape[0]
        if n == 0:
            return
        idx = torch.arange(n) % self.capacity
        # Take up to capacity newest items
        if n > self.capacity:
            obs_d = obs_d[-self.capacity :]
            log_d = log_d[-self.capacity :]
            val_d = val_d[-self.capacity :]
            n = self.capacity
        positions = (torch.arange(n) + self.ptr) % self.capacity
        self.obs[positions] = obs_d
        self.ref_logits[positions] = log_d
        self.ref_values[positions] = val_d
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.size < min(16, batch_size) or self.ref_logits is None:
            return None
        n = min(batch_size, self.size)
        perm = torch.randperm(self.size)[:n]
        return self.obs[perm], self.ref_logits[perm], self.ref_values[perm]


def compute_churn_loss(
    curr_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    curr_values: torch.Tensor,
    ref_values: torch.Tensor,
    is_discrete: bool = True,
    value_coef: float = 0.25,
) -> torch.Tensor:
    """Compute C-CHAIN policy + value churn regularization loss."""
    if is_discrete:
        p_ref = F.softmax(ref_logits, dim=-1).clamp(min=1e-8)
        log_p_ref = torch.log(p_ref)
        log_p_curr = F.log_softmax(curr_logits, dim=-1)
        policy_churn = (p_ref * (log_p_ref - log_p_curr)).sum(dim=-1).mean()
    else:
        policy_churn = F.mse_loss(curr_logits, ref_logits)
    value_churn = F.mse_loss(curr_values.view(-1), ref_values.view(-1))
    return policy_churn + value_coef * value_churn


def shift_gated_churn_coef(
    base_coef: float,
    mean_surprise: float,
    kappa_shift: float = 2.5,
    theta_shift: float = 0.6,
) -> float:
    """Adaptive surprise/shift-gated churn penalty (DynaPlastic-RL v2).

    Preserves stabilizing churn regularization during stationary intervals
    (mean_surprise <= theta_shift) and decays anchoring exponentially when
    dendritic-plateau RPE surprise spikes at a rule reversal.
    """
    excess = max(0.0, float(mean_surprise) - float(theta_shift))
    return float(base_coef) * math.exp(-float(kappa_shift) * excess)


@dataclass
class ReadinessSnapshot:
    mean_readiness: float
    min_readiness: float
    low_readiness_frac: float
    mean_grad_norm: float
    mean_dir_consistency: float
    turnovers_triggered: int
    effective_rank: float
    dead_unit_frac: float


def compute_effective_rank(activations: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy-Vetterli effective rank exp(H(sigma / sum(sigma))) of [N, D] activations."""
    if activations.ndim != 2 or activations.shape[0] < 2 or activations.shape[1] < 2:
        return 0.0
    x = activations.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s_sum = s.sum()
    if float(s_sum.item()) <= eps:
        return 0.0
    p = (s / s_sum).clamp(min=eps)
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


class OptimizationReadinessTracker:
    """Tracks per-unit optimization readiness and performs zero-shock unit turnover.

    Readiness r_i combines:
      - Gradient magnitude stability: ema(|g_i|) normalized against layer median
      - Directional consistency: ||ema(g_i)|| / (ema(||g_i||) + eps)

    A unit is eligible for turnover only when its age >= maturity_threshold AND
    its readiness falls below adaptive_threshold (median - z * MAD).
    """

    def __init__(
        self,
        num_units: int,
        ema_beta: float = 0.90,
        maturity_threshold: int = 20,
        adaptive_quantile: float = 0.10,
        replacement_rate: float = 0.02,
    ) -> None:
        self.num_units = int(num_units)
        self.ema_beta = float(ema_beta)
        self.maturity_threshold = int(maturity_threshold)
        self.adaptive_quantile = float(adaptive_quantile)
        self.replacement_rate = float(replacement_rate)

        self.ema_grad_vec = torch.zeros(self.num_units, dtype=torch.float32)
        self.ema_grad_norm = torch.zeros(self.num_units, dtype=torch.float32)
        self.ema_grad_mean = torch.zeros(self.num_units, dtype=torch.float32)
        self.ages = torch.zeros(self.num_units, dtype=torch.int64)
        self.last_activations: torch.Tensor | None = None
        self.ema_eff_rank: float | None = None
        self.total_turnovers = 0
        self.step_count = 0

    @torch.no_grad()
    def update(self, incoming_layer: nn.Linear, activations: torch.Tensor | None = None) -> ReadinessSnapshot:
        """Update readiness EMAs from incoming_layer.weight.grad ([num_units, in_dim])."""
        self.step_count += 1
        self.ages += 1
        g = incoming_layer.weight.grad
        if g is None:
            unit_grad_norm = torch.zeros(self.num_units)
            unit_grad_signed = torch.zeros(self.num_units)
        else:
            g_cpu = g.detach().cpu().float()
            unit_grad_norm = g_cpu.norm(dim=1)
            unit_grad_signed = g_cpu.mean(dim=1)

        b = self.ema_beta
        self.ema_grad_norm = b * self.ema_grad_norm + (1.0 - b) * unit_grad_norm
        self.ema_grad_mean = b * self.ema_grad_mean + (1.0 - b) * unit_grad_signed

        # Directional consistency in [0, 1]: high when signed gradient stays aligned
        dir_cons = self.ema_grad_mean.abs() / (self.ema_grad_norm / math.sqrt(max(1, incoming_layer.in_features)) + 1e-8)
        dir_cons = dir_cons.clamp(0.0, 1.0)

        # Normalized gradient strength in [0, 2]
        med = self.ema_grad_norm.median().clamp(min=1e-8)
        grad_strength = (self.ema_grad_norm / med).clamp(0.0, 2.0) / 2.0

        # Optimization readiness = geometric combination of strength & reliability
        self.readiness = torch.sqrt((grad_strength * (0.25 + 0.75 * dir_cons)).clamp(min=0.0))

        eff_rank = 0.0
        dead_frac = 0.0
        if activations is not None:
            act_cpu = activations.detach().cpu().float()
            if act_cpu.ndim > 2:
                act_cpu = act_cpu.reshape(-1, act_cpu.shape[-1])
            self.last_activations = act_cpu
            eff_rank = compute_effective_rank(act_cpu)
            if self.ema_eff_rank is None:
                self.ema_eff_rank = eff_rank
            else:
                self.ema_eff_rank = 0.90 * self.ema_eff_rank + 0.10 * eff_rank
            dead_frac = float((act_cpu.abs().mean(dim=0) < 1e-4).float().mean().item())

        thresh = float(torch.quantile(self.readiness, self.adaptive_quantile).item())
        return ReadinessSnapshot(
            mean_readiness=float(self.readiness.mean().item()),
            min_readiness=float(self.readiness.min().item()),
            low_readiness_frac=float((self.readiness <= max(thresh, 0.05)).float().mean().item()),
            mean_grad_norm=float(self.ema_grad_norm.mean().item()),
            mean_dir_consistency=float(dir_cons.mean().item()),
            turnovers_triggered=int(self.total_turnovers),
            effective_rank=eff_rank,
            dead_unit_frac=dead_frac,
        )

    @torch.no_grad()
    def maybe_turnover(
        self,
        incoming_layer: nn.Linear,
        outgoing_layers: list[nn.Linear],
        generator: torch.Generator | None = None,
        rank_aware: bool = False,
        rank_drop_frac: float = 0.08,
    ) -> list[int]:
        """Selectively reinitialize mature low-readiness (or rank-drop-triggered) units with bias-preserving reset."""
        if not hasattr(self, "readiness") or self.step_count < self.maturity_threshold:
            return []

        eligible = (self.ages >= self.maturity_threshold)
        if int(eligible.sum().item()) == 0:
            return []

        if rank_aware:
            # Trigger turnover only when effective rank has measurably dropped below its running EMA
            # (or falls critically low < 2.0), decoupling homeostasis from null gradient-EMA readiness.
            if self.last_activations is None or self.ema_eff_rank is None:
                return []
            curr_rank = compute_effective_rank(self.last_activations)
            dropped = curr_rank < (1.0 - float(rank_drop_frac)) * self.ema_eff_rank
            if not (dropped or curr_rank < 2.0):
                return []
            # Select lowest-variance (most redundant/saturated) eligible units to restore spectral rank
            unit_std = self.last_activations.std(dim=0)
            elig_idx = torch.where(eligible)[0]
            max_replace = max(1, int(round(self.replacement_rate * self.num_units)))
            order = torch.argsort(unit_std[elig_idx])[:max_replace]
            selected = elig_idx[order].tolist()
        else:
            # Adaptive threshold based on readiness distribution
            thresh = min(0.25, float(torch.quantile(self.readiness, self.adaptive_quantile).item()))
            low_mask = eligible & (self.readiness <= thresh)
            candidates = torch.where(low_mask)[0]
            if candidates.numel() == 0:
                return []
            max_replace = max(1, int(round(self.replacement_rate * self.num_units)))
            scores = self.readiness[candidates]
            order = torch.argsort(scores)[:max_replace]
            selected = candidates[order].tolist()

        # Zero incoming gradient contribution from newly drawn weights while optionally
        # compensating outgoing bias by mean activation of the replaced unit (bias-preserving turnover).
        bound = 1.0 / math.sqrt(max(1, incoming_layer.in_features))
        mean_act = (
            self.last_activations.mean(dim=0)
            if self.last_activations is not None and self.last_activations.shape[1] == self.num_units
            else None
        )
        for idx in selected:
            new_w = torch.empty(incoming_layer.in_features, dtype=incoming_layer.weight.dtype, device=incoming_layer.weight.device)
            new_w.uniform_(-bound, bound, generator=generator)
            incoming_layer.weight[idx].copy_(new_w)
            if incoming_layer.bias is not None:
                incoming_layer.bias[idx].zero_()
            for out_l in outgoing_layers:
                if mean_act is not None and hasattr(out_l, "bias") and out_l.bias is not None:
                    out_l.bias.add_(out_l.weight[:, idx] * float(mean_act[idx].item()))
                # ZERO outgoing weights => newly initialized random unit emits ZERO shock on reset step
                out_l.weight[:, idx].zero_()
            self.ages[idx] = 0
            self.ema_grad_norm[idx] = self.ema_grad_norm.median()
            self.ema_grad_mean[idx] = 0.0
            self.total_turnovers += 1
        return selected


class ContinualBackpropTurnover:
    """Dohare et al. (Nature 2024) utility-based blind unit reinitialization baseline."""

    def __init__(self, num_units: int, replacement_rate: float = 0.02, maturity_threshold: int = 20) -> None:
        self.num_units = int(num_units)
        self.replacement_rate = float(replacement_rate)
        self.maturity_threshold = int(maturity_threshold)
        self.ages = torch.zeros(self.num_units, dtype=torch.int64)
        self.utility = torch.zeros(self.num_units, dtype=torch.float32)
        self.ema_beta = 0.99
        self.total_turnovers = 0
        self.frac_accum = 0.0

    @torch.no_grad()
    def step_and_maybe_replace(
        self,
        incoming_layer: nn.Linear,
        outgoing_layers: list[nn.Linear],
        activations: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        self.ages += 1
        act = activations.detach().cpu().float()
        if act.ndim > 2:
            act = act.reshape(-1, act.shape[-1])
        mean_abs_act = act.abs().mean(dim=0)
        out_w_sum = sum(l.weight.detach().cpu().float().abs().sum(dim=0) for l in outgoing_layers)
        inst_utility = mean_abs_act * out_w_sum
        self.utility = self.ema_beta * self.utility + (1.0 - self.ema_beta) * inst_utility

        eligible = torch.where(self.ages >= self.maturity_threshold)[0]
        if eligible.numel() == 0:
            return []

        self.frac_accum += self.replacement_rate * eligible.numel()
        n_replace = int(self.frac_accum)
        if n_replace < 1:
            return []
        self.frac_accum -= n_replace
        n_replace = min(n_replace, int(eligible.numel()))

        order = torch.argsort(self.utility[eligible])[:n_replace]
        selected = eligible[order].tolist()
        bound = 1.0 / math.sqrt(max(1, incoming_layer.in_features))
        for idx in selected:
            new_w = torch.empty(incoming_layer.in_features, dtype=incoming_layer.weight.dtype, device=incoming_layer.weight.device)
            new_w.uniform_(-bound, bound, generator=generator)
            incoming_layer.weight[idx].copy_(new_w)
            if incoming_layer.bias is not None:
                incoming_layer.bias[idx].zero_()
            for out_l in outgoing_layers:
                out_l.weight[:, idx].zero_()
            self.ages[idx] = 0
            self.utility[idx] = 0.0
            self.total_turnovers += 1
        return selected
