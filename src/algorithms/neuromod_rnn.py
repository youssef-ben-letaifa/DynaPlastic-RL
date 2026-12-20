"""Low-Rank Neuromodulatory Context Gating (LR-NCG) recurrent policy/value trunk.

Compact systems-neuroscience-scale GRU trunk (64-128 hidden units) with a slow-
timescale tonic neuromodulatory pathway (Costacurta & Linderman, NeurIPS 2024)
driven by tonic RPE, RPE surprise magnitude, reward, and uncertainty context.

Supports targeted in-silico lesioning masks for Phase 4 Axis 3:
  - lesion_context_mask: silences neuromodulatory context pathway units
  - lesion_recurrent_mask: silences selected recurrent hidden units
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.algorithms.dp_cet import DistributionalQuantileHead
from src.algorithms.or_hp import SmoothLeaky


class LowRankNeuromodGate(nn.Module):
    """Low-rank gain/bias modulation of hidden states conditioned on tonic context."""

    def __init__(self, context_dim: int, hidden_size: int, rank: int = 8) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)

        self.v_gain = nn.Linear(context_dim, rank, bias=True)
        self.u_gain = nn.Linear(rank, hidden_size, bias=False)
        self.v_bias = nn.Linear(context_dim, rank, bias=True)
        self.u_bias = nn.Linear(rank, hidden_size, bias=False)

        # Start near identity modulation so initial training is stable
        nn.init.normal_(self.u_gain.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.u_bias.weight, mean=0.0, std=0.02)

    def forward(
        self,
        h: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx_latent_g = torch.tanh(self.v_gain(context))
        ctx_latent_b = torch.tanh(self.v_bias(context))
        if context_mask is not None:
            m = context_mask.to(device=ctx_latent_g.device, dtype=ctx_latent_g.dtype)
            ctx_latent_g = ctx_latent_g * m
            ctx_latent_b = ctx_latent_b * m
        gain = 1.0 + 0.5 * torch.tanh(self.u_gain(ctx_latent_g))
        bias = 0.25 * torch.tanh(self.u_bias(ctx_latent_b))
        return h * gain + bias, ctx_latent_g


class NeuromodulatedActorCritic(nn.Module):
    """Unified compact recurrent actor-critic for DynaPlastic-RL, ablations, & baselines."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int = 96,
        is_discrete: bool = True,
        use_smooth_leaky: bool = True,
        smooth_leaky_alpha: float = 0.05,
        smooth_leaky_beta: float = 2.0,
        smooth_leaky_variant: str = "softplus",
        use_lr_ncg: bool = True,
        context_dim: int = 4,
        ncg_rank: int = 8,
        use_distributional_critic: bool = True,
        n_quantiles: int = 17,
        tonic_ema_beta: float = 0.95,
        rnn_type: str = "gru",
    ) -> None:
        super().__init__()
        if rnn_type not in ("gru", "lstm"):
            raise ValueError(f"rnn_type must be 'gru' or 'lstm', got {rnn_type!r}")
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_size = int(hidden_size)
        self.is_discrete = bool(is_discrete)
        self.use_lr_ncg = bool(use_lr_ncg)
        self.context_dim = int(context_dim)
        self.use_distributional_critic = bool(use_distributional_critic)
        self.tonic_ema_beta = float(tonic_ema_beta)
        self.rnn_type = rnn_type

        self.encoder = nn.Linear(self.obs_dim, self.hidden_size)
        self.act_fn: nn.Module = (
            SmoothLeaky(alpha=smooth_leaky_alpha, beta=smooth_leaky_beta, variant=smooth_leaky_variant)
            if use_smooth_leaky
            else nn.ReLU()
        )
        self.gru: nn.GRUCell | None = nn.GRUCell(self.hidden_size, self.hidden_size) if rnn_type == "gru" else None
        self.lstm: nn.LSTMCell | None = nn.LSTMCell(self.hidden_size, self.hidden_size) if rnn_type == "lstm" else None
        self.register_buffer("_last_lstm_c", torch.zeros(1, self.hidden_size), persistent=False)

        if self.use_lr_ncg:
            self.ncg = LowRankNeuromodGate(context_dim=self.context_dim, hidden_size=self.hidden_size, rank=ncg_rank)
        else:
            self.ncg = None

        self.policy_head = nn.Linear(self.hidden_size, self.act_dim)
        if not self.is_discrete:
            self.log_std = nn.Parameter(torch.zeros(self.act_dim))
        else:
            self.register_parameter("log_std", None)

        if self.use_distributional_critic:
            self.value_head: nn.Module = DistributionalQuantileHead(self.hidden_size, n_quantiles=n_quantiles)
        else:
            self.value_head = nn.Linear(self.hidden_size, 1)

    def init_state(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        c = torch.zeros(batch_size, self.context_dim, device=device)
        return h, c

    def update_tonic_context(
        self,
        context: torch.Tensor,
        rpe: torch.Tensor,
        reward: torch.Tensor,
        uncertainty: torch.Tensor,
        done_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Slow-timescale causal update of tonic neuromodulatory context [B, 4]."""
        obs_sig = torch.stack(
            [
                rpe.detach().clamp(-5.0, 5.0),
                rpe.detach().abs().clamp(0.0, 5.0),
                reward.detach().clamp(-5.0, 5.0),
                uncertainty.detach().clamp(0.0, 5.0),
            ],
            dim=-1,
        )
        b = self.tonic_ema_beta
        new_c = b * context + (1.0 - b) * obs_sig
        if done_mask is not None:
            # Partial decay on episode boundaries (preserve slow regime memory across episodes!)
            m = done_mask.to(dtype=new_c.dtype, device=new_c.device).view(-1, 1)
            new_c = new_c * (1.0 - 0.1 * m)
        return new_c

    def forward_step(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        context: torch.Tensor | None = None,
        lesion_context_mask: torch.Tensor | None = None,
        lesion_recurrent_mask: torch.Tensor | None = None,
        lstm_c: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc_pre = self.encoder(obs)
        enc = self.act_fn(enc_pre)
        if self.rnn_type == "lstm":
            assert self.lstm is not None
            if lstm_c is None or lstm_c.shape != h.shape:
                lstm_c = torch.zeros_like(h)
            h_raw, c_next = self.lstm(enc, (h, lstm_c))
        else:
            assert self.gru is not None
            h_raw = self.gru(enc, h)
            c_next = h_raw

        if lesion_recurrent_mask is not None:
            rm = lesion_recurrent_mask.to(device=h_raw.device, dtype=h_raw.dtype)
            h_raw = h_raw * rm

        ctx_latent = torch.zeros(obs.shape[0], 1, device=obs.device, dtype=obs.dtype)
        if self.ncg is not None:
            if context is None:
                context = torch.zeros(obs.shape[0], self.context_dim, device=obs.device, dtype=obs.dtype)
            h_mod, ctx_latent = self.ncg(h_raw, context, context_mask=lesion_context_mask)
        else:
            h_mod = h_raw

        policy_out = self.policy_head(h_mod)
        if self.use_distributional_critic:
            quantiles, value = self.value_head(h_mod)
        else:
            value = self.value_head(h_mod).squeeze(-1)
            quantiles = value.unsqueeze(-1)

        return {
            "policy_out": policy_out,
            "value": value,
            "quantiles": quantiles,
            "h_next": h_raw,
            "c_next": c_next,
            "h_mod": h_mod,
            "enc": enc,
            "ctx_latent": ctx_latent,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
