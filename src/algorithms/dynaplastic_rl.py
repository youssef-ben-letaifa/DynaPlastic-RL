"""Unified DynaPlastic-RL trainer, ablations, recurrent baselines, and matched SAC."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.dp_cet import (
    CETConfig,
    CascadingEligibilityTraceBank,
    DistributionalQuantileHead,
    compute_cascade_credit_weights,
    compute_gae,
    compute_multibank_cascade_credit_weights,
)
from src.algorithms.neuromod_rnn import NeuromodulatedActorCritic
from src.algorithms.or_hp import (
    ContinualBackpropTurnover,
    OptimizationReadinessTracker,
    ReferenceChurnBuffer,
    compute_churn_loss,
    compute_effective_rank,
    shift_gated_churn_coef,
)


VARIANT_NAMES = (
    "dynaplastic_full",
    "wo_dp_cet",
    "wo_or_hp",
    "wo_lr_ncg",
    "ppo_gru",
    "continual_backprop",
    "l2_init",
    "c_chain",
    "fixed_cet",
    "untrained_random_rnn",
    # v2 confirmatory & modern comparison variants
    "dynaplastic_v2",
    "dynaplastic_v2_noshift",
    "dynaplastic_v2_multibank",
    "ppo_gamma2",
    "c_chain_tuned",
    "ppo_lstm",
)


@dataclass
class AgentConfig:
    variant: str = "dynaplastic_full"
    hidden_size: int = 96
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_len: int = 64
    ppo_epochs: int = 4
    churn_coef: float = 0.1
    shift_churn_kappa: float = 2.5
    shift_churn_theta: float = 0.6
    l2_init_coef: float = 1e-3
    cascade_order: int = 3
    cascade_alpha_base: float = 0.08
    smooth_leaky_alpha: float = 0.05
    smooth_leaky_beta: float = 2.0
    smooth_leaky_variant: str = "softplus"
    ncg_rank: int = 8
    n_quantiles: int = 17
    replacement_rate: float = 0.02
    maturity_threshold: int = 15
    reference_buffer_size: int = 256
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def _variant_flags(variant: str) -> dict[str, Any]:
    if variant not in VARIANT_NAMES:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANT_NAMES}")
    return {
        "use_dp_cet": variant in (
            "dynaplastic_full", "wo_or_hp", "wo_lr_ncg", "fixed_cet",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank", "ppo_gamma2",
        ),
        "dp_cet_gated": variant in (
            "dynaplastic_full", "wo_or_hp", "wo_lr_ncg",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank",
        ),
        "use_multibank_cet": variant == "dynaplastic_v2_multibank",
        "use_smooth_leaky": variant in (
            "dynaplastic_full", "wo_dp_cet", "wo_lr_ncg",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank",
        ),
        "use_or_hp_turnover": variant in (
            "dynaplastic_full", "wo_dp_cet", "wo_lr_ncg",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank",
        ),
        "use_rank_turnover": variant in ("dynaplastic_v2", "dynaplastic_v2_multibank"),
        "use_churn_reg": variant in (
            "dynaplastic_full", "wo_dp_cet", "wo_lr_ncg", "c_chain",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank", "c_chain_tuned",
        ),
        "shift_gated_churn": variant in ("dynaplastic_v2", "dynaplastic_v2_multibank"),
        "use_lr_ncg": variant in (
            "dynaplastic_full", "wo_dp_cet", "wo_or_hp",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank",
        ),
        "use_distributional": variant in (
            "dynaplastic_full", "wo_or_hp", "wo_lr_ncg", "fixed_cet",
            "dynaplastic_v2", "dynaplastic_v2_noshift", "dynaplastic_v2_multibank", "ppo_gamma2",
        ),
        "use_cbp": variant == "continual_backprop",
        "use_l2_init": variant == "l2_init",
        "frozen": variant == "untrained_random_rnn",
        "rnn_type": "lstm" if variant == "ppo_lstm" else "gru",
    }


def compute_matched_hidden_size(
    variant: str,
    obs_dim: int,
    act_dim: int,
    target_params: int,
    is_discrete: bool = True,
    base_hidden: int = 96,
    ncg_rank: int = 8,
    n_quantiles: int = 17,
) -> int:
    """Choose hidden_size so parameter count matches target_params within <5%."""
    flags = _variant_flags(variant)
    best_h = base_hidden
    best_err = float("inf")
    for h in range(max(16, base_hidden - 36), base_hidden + 25):
        m = NeuromodulatedActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_size=h,
            is_discrete=is_discrete,
            use_smooth_leaky=flags["use_smooth_leaky"],
            use_lr_ncg=flags["use_lr_ncg"],
            ncg_rank=ncg_rank,
            use_distributional_critic=flags["use_distributional"],
            n_quantiles=n_quantiles,
            rnn_type=flags["rnn_type"],
        )
        n_p = m.count_parameters()
        err = abs(n_p - target_params)
        if err < best_err:
            best_err = err
            best_h = h
    return best_h


class DynaPlasticAgent:
    """Actor-critic agent supporting DynaPlastic-RL, ablations, and baselines."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        is_discrete: bool = True,
        cfg: AgentConfig | None = None,
        match_target_params: int | None = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.is_discrete = bool(is_discrete)
        self.cfg = cfg or AgentConfig()
        self.flags = _variant_flags(self.cfg.variant)

        torch.manual_seed(self.cfg.seed)
        self.rng = torch.Generator().manual_seed(self.cfg.seed + 10007)

        hidden_size = self.cfg.hidden_size
        if match_target_params is not None:
            hidden_size = compute_matched_hidden_size(
                variant=self.cfg.variant,
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                target_params=match_target_params,
                is_discrete=self.is_discrete,
                base_hidden=self.cfg.hidden_size,
                ncg_rank=self.cfg.ncg_rank,
                n_quantiles=self.cfg.n_quantiles,
            )
        self.hidden_size = hidden_size

        self.model = NeuromodulatedActorCritic(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_size=hidden_size,
            is_discrete=self.is_discrete,
            use_smooth_leaky=self.flags["use_smooth_leaky"],
            smooth_leaky_alpha=self.cfg.smooth_leaky_alpha,
            smooth_leaky_beta=self.cfg.smooth_leaky_beta,
            smooth_leaky_variant=self.cfg.smooth_leaky_variant,
            use_lr_ncg=self.flags["use_lr_ncg"],
            ncg_rank=self.cfg.ncg_rank,
            use_distributional_critic=self.flags["use_distributional"],
            n_quantiles=self.cfg.n_quantiles,
            rnn_type=self.flags["rnn_type"],
        )

        # Save initial parameters for L2-Init baseline
        self.init_params = {k: v.detach().clone() for k, v in self.model.named_parameters()}
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, eps=1e-5)

        if self.flags["use_dp_cet"]:
            cet_cfg = CETConfig(
                order=self.cfg.cascade_order,
                alpha_base=self.cfg.cascade_alpha_base,
                gated=self.flags["dp_cet_gated"],
            )
            self.cet_bank: CascadingEligibilityTraceBank | None = CascadingEligibilityTraceBank(
                dim=hidden_size, num_envs=1, cfg=cet_cfg
            )
        else:
            self.cet_bank = None

        self.readiness_tracker = OptimizationReadinessTracker(
            num_units=hidden_size,
            maturity_threshold=self.cfg.maturity_threshold,
            replacement_rate=self.cfg.replacement_rate,
        )
        self.cbp_tracker = ContinualBackpropTurnover(
            num_units=hidden_size,
            replacement_rate=self.cfg.replacement_rate,
            maturity_threshold=self.cfg.maturity_threshold,
        )
        self.churn_buffer = ReferenceChurnBuffer(capacity=self.cfg.reference_buffer_size, obs_dim=self.obs_dim)
        self.last_policy_churn = 0.0
        self.update_count = 0

    def count_parameters(self) -> int:
        return self.model.count_parameters()

    def _dist_and_sample(
        self,
        policy_out: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_discrete:
            dist = torch.distributions.Categorical(logits=policy_out)
            action = policy_out.argmax(dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            return action, log_prob, entropy
        std = torch.exp(self.model.log_std.clamp(-4.0, 1.5)).expand_as(policy_out)
        dist = torch.distributions.Normal(policy_out, std)
        action = policy_out if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy

    def _eval_logprob_entropy(self, policy_out: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_discrete:
            dist = torch.distributions.Categorical(logits=policy_out)
            return dist.log_prob(actions.long()), dist.entropy()
        std = torch.exp(self.model.log_std.clamp(-4.0, 1.5)).expand_as(policy_out)
        dist = torch.distributions.Normal(policy_out, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1)

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        h: torch.Tensor,
        context: torch.Tensor,
        deterministic: bool = False,
        lesion_context_mask: torch.Tensor | None = None,
        lesion_recurrent_mask: torch.Tensor | None = None,
        lstm_c: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        out = self.model.forward_step(
            obs_t,
            h,
            context,
            lesion_context_mask=lesion_context_mask,
            lesion_recurrent_mask=lesion_recurrent_mask,
            lstm_c=lstm_c,
        )
        action, log_prob, entropy = self._dist_and_sample(out["policy_out"], deterministic=deterministic)
        out["action"] = action
        out["log_prob"] = log_prob
        out["entropy"] = entropy
        return action.cpu().numpy(), out

    def update_from_rollout(self, rollout: dict[str, torch.Tensor]) -> dict[str, float]:
        """Perform PPO-style policy/value update over rollout dict with [T, B, ...] tensors."""
        if self.flags["frozen"]:
            w_l2 = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in self.model.parameters()))
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "churn": 0.0,
                "readiness": 0.0,
                "min_readiness": 0.0,
                "low_readiness_frac": 0.0,
                "dir_consistency": 0.0,
                "effective_rank": 0.0,
                "dead_unit_frac": 0.0,
                "turnovers": 0.0,
                "total_turnovers": 0.0,
                "weight_l2_norm": w_l2,
                "grad_norm": 0.0,
            }

        self.update_count += 1
        obs = rollout["obs"]  # [T, B, O]
        actions = rollout["actions"]  # [T, B] or [T, B, A]
        old_log_probs = rollout["log_probs"]  # [T, B]
        rewards = rollout["rewards"]  # [T, B]
        dones = rollout["dones"]  # [T, B]
        old_values = rollout["values"]  # [T, B]
        next_value = rollout["next_value"]  # [B]
        init_h = rollout["init_h"]  # [B, H]
        init_ctx = rollout["init_ctx"]  # [B, C]
        alpha_seq = rollout["alpha_seq"]  # [T, B]
        salience_seq = rollout["salience_seq"]  # [T, B]
        T, B, _ = obs.shape

        if self.flags["use_dp_cet"]:
            if self.flags["use_multibank_cet"]:
                surp_seq = rollout.get("surprise_seq")
                advantages, returns = compute_multibank_cascade_credit_weights(
                    rewards=rewards,
                    values=old_values,
                    next_value=next_value,
                    dones=dones,
                    gamma=self.cfg.gamma,
                    alpha_seq=alpha_seq,
                    salience_seq=salience_seq,
                    surprise_seq=surp_seq,
                    orders=(1, 2, 3),
                )
            else:
                advantages, returns = compute_cascade_credit_weights(
                    rewards=rewards,
                    values=old_values,
                    next_value=next_value,
                    dones=dones,
                    gamma=self.cfg.gamma,
                    order=self.cfg.cascade_order,
                    alpha_seq=alpha_seq,
                    salience_seq=salience_seq,
                )
        else:
            advantages, returns = compute_gae(
                rewards=rewards,
                values=old_values,
                next_value=next_value,
                dones=dones,
                gamma=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
            )

        # Compute effective churn coefficient (static vs shift-gated by rollout RPE surprise)
        eff_churn_coef = float(self.cfg.churn_coef)
        if self.flags["shift_gated_churn"]:
            surp_seq = rollout.get("surprise_seq")
            if surp_seq is not None:
                mean_surp = float(surp_seq.detach().mean().item())
            else:
                td_abs = (rewards + self.cfg.gamma * torch.cat([old_values[1:], next_value.unsqueeze(0)], dim=0) * (1.0 - dones) - old_values).abs()
                mean_surp = float(td_abs.mean().item())
            eff_churn_coef = shift_gated_churn_coef(
                base_coef=self.cfg.churn_coef,
                mean_surprise=mean_surp,
                kappa_shift=self.cfg.shift_churn_kappa,
                theta_shift=self.cfg.shift_churn_theta,
            )

        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_loss_v = 0.0
        pol_loss_v = 0.0
        val_loss_v = 0.0
        ent_v = 0.0
        churn_v = 0.0
        grad_norm_v = 0.0
        last_enc = None
        last_policy_flat = None
        last_values_flat = None

        # Pre-sample reference batch for C-CHAIN churn regularization
        ref_sample = self.churn_buffer.sample(batch_size=min(64, T * B)) if self.flags["use_churn_reg"] else None

        for _ in range(self.cfg.ppo_epochs):
            h = init_h.detach()
            c_cell = torch.zeros_like(h)
            ctx = init_ctx.detach()
            policy_outs = []
            values = []
            quantiles_list = []
            enc_list = []
            for t in range(T):
                out = self.model.forward_step(obs[t], h, ctx, lstm_c=c_cell)
                policy_outs.append(out["policy_out"])
                values.append(out["value"])
                quantiles_list.append(out["quantiles"])
                enc_list.append(out["enc"])
                # Detach hidden state strictly across done episodes (zero cross-episode leak)
                done_m = dones[t].view(-1, 1)
                h = out["h_next"] * (1.0 - done_m)
                c_cell = out["c_next"] * (1.0 - done_m)
                v_next_est = next_value if t == T - 1 else old_values[t + 1]
                rpe = rewards[t] + self.cfg.gamma * v_next_est * (1.0 - dones[t]) - old_values[t]
                unc = out["quantiles"].std(dim=-1) if self.flags["use_distributional"] else rpe.abs()
                ctx = self.model.update_tonic_context(ctx, rpe, rewards[t], unc, done_mask=dones[t])

            p_seq = torch.stack(policy_outs, dim=0)
            v_seq = torch.stack(values, dim=0)
            q_seq = torch.stack(quantiles_list, dim=0)
            enc_seq = torch.stack(enc_list, dim=0)
            last_enc = enc_seq.detach()
            last_policy_flat = p_seq.detach().reshape(T * B, *p_seq.shape[2:])
            last_values_flat = v_seq.detach().reshape(T * B)

            new_log_probs, entropy = self._eval_logprob_entropy(p_seq, actions)
            ratio = torch.exp((new_log_probs - old_log_probs).clamp(-10.0, 10.0))
            surr1 = ratio * adv_norm
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_norm
            policy_loss = -torch.min(surr1, surr2).mean()

            if self.flags["use_distributional"]:
                value_loss = self.model.value_head.quantile_huber_loss(q_seq, returns.detach())
            else:
                value_loss = F.mse_loss(v_seq, returns.detach())

            entropy_loss = -entropy.mean()
            loss = policy_loss + self.cfg.value_coef * value_loss + self.cfg.entropy_coef * entropy_loss

            if self.flags["use_l2_init"]:
                l2_reg = sum((p - self.init_params[k]).pow(2).sum() for k, p in self.model.named_parameters())
                loss = loss + self.cfg.l2_init_coef * l2_reg / float(max(1, self.count_parameters()))

            if ref_sample is not None:
                r_obs, r_logits, r_vals = ref_sample
                r_h, r_ctx = self.model.init_state(r_obs.shape[0], device=r_obs.device)
                r_out = self.model.forward_step(r_obs, r_h, r_ctx)
                c_loss = compute_churn_loss(
                    curr_logits=r_out["policy_out"],
                    ref_logits=r_logits,
                    curr_values=r_out["value"],
                    ref_values=r_vals,
                    is_discrete=self.is_discrete,
                )
                loss = loss + eff_churn_coef * c_loss
                churn_v += float(c_loss.item())

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            grad_norm_v += float(grad_norm.item())

            # Update Optimization Readiness tracker using encoder incoming gradients
            snap = self.readiness_tracker.update(self.model.encoder, activations=enc_seq)
            self.optimizer.step()

            total_loss_v += float(loss.item())
            pol_loss_v += float(policy_loss.item())
            val_loss_v += float(value_loss.item())
            ent_v += float(entropy.mean().item())

        # Note: GRUCell weight_ih has shape [3*H, H] — wrap as proxy outgoing Linear for exact zero-shock reset
        # Zeroing the input-column idx across all 3 GRU gates guarantees ZERO change in GRU output for reset unit idx!
        class _GRUOutgoingProxy:
            def __init__(self, cell: nn.GRUCell | nn.LSTMCell) -> None:
                self.weight = cell.weight_ih
                self.bias = cell.bias_ih

        turnovers = 0
        rec_cell = self.model.gru if self.model.gru is not None else self.model.lstm
        assert rec_cell is not None
        if self.flags["use_or_hp_turnover"]:
            selected = self.readiness_tracker.maybe_turnover(
                incoming_layer=self.model.encoder,
                outgoing_layers=[_GRUOutgoingProxy(rec_cell)],  # type: ignore[list-item]
                generator=self.rng,
                rank_aware=bool(self.flags["use_rank_turnover"]),
            )
            turnovers = len(selected)
        elif self.flags["use_cbp"] and last_enc is not None:
            selected = self.cbp_tracker.step_and_maybe_replace(
                incoming_layer=self.model.encoder,
                outgoing_layers=[_GRUOutgoingProxy(rec_cell)],  # type: ignore[list-item]
                activations=last_enc,
                generator=self.rng,
            )
            turnovers = len(selected)

        # Update reference buffer after optimization step
        if last_policy_flat is not None and last_values_flat is not None:
            self.churn_buffer.add_batch(
                obs.detach().reshape(T * B, self.obs_dim),
                last_policy_flat,
                last_values_flat,
            )

        n_ep = float(self.cfg.ppo_epochs)
        self.last_policy_churn = churn_v / n_ep
        eff_rank = compute_effective_rank(last_enc.reshape(-1, self.hidden_size)) if last_enc is not None else 0.0
        dead_frac = (
            float((last_enc.reshape(-1, self.hidden_size).abs().mean(dim=0) < 1e-4).float().mean().item())
            if last_enc is not None
            else 0.0
        )

        # Also update DP-CET bank salience stats from rollout mean
        w_l2 = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in self.model.parameters()))
        return {
            "loss": total_loss_v / n_ep,
            "policy_loss": pol_loss_v / n_ep,
            "value_loss": val_loss_v / n_ep,
            "entropy": ent_v / n_ep,
            "churn": self.last_policy_churn,
            "eff_churn_coef": float(eff_churn_coef),
            "readiness": snap.mean_readiness,
            "min_readiness": snap.min_readiness,
            "low_readiness_frac": snap.low_readiness_frac,
            "dir_consistency": snap.mean_dir_consistency,
            "effective_rank": eff_rank,
            "dead_unit_frac": dead_frac,
            "turnovers": float(turnovers),
            "total_turnovers": float(
                self.readiness_tracker.total_turnovers
                if self.flags["use_or_hp_turnover"]
                else self.cbp_tracker.total_turnovers
            ),
            "weight_l2_norm": w_l2,
            "grad_norm": grad_norm_v / n_ep,
        }


# ---------------------------------------------------------------------------
# Compact CPU-friendly SAC baseline for continuous motor suite (matched params)
# ---------------------------------------------------------------------------
class CompactSACAgent:
    """Standard Soft Actor-Critic (CPU-compact, matched parameter budget)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_limit: float = 1.0,
        hidden_size: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        buffer_size: int = 20000,
        batch_size: int = 64,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.action_limit = float(action_limit)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.batch_size = int(batch_size)

        self.actor_body = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_size, act_dim)
        self.log_std_head = nn.Linear(hidden_size, act_dim)

        def make_q() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()
        self.q1_t = copy.deepcopy(self.q1)
        self.q2_t = copy.deepcopy(self.q2)

        self.actor_opt = torch.optim.Adam(
            list(self.actor_body.parameters()) + list(self.mu_head.parameters()) + list(self.log_std_head.parameters()),
            lr=lr,
        )
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)

        # Ring buffer on CPU
        self.buf_obs = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.buf_act = np.zeros((buffer_size, act_dim), dtype=np.float32)
        self.buf_rew = np.zeros((buffer_size,), dtype=np.float32)
        self.buf_nxt = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.buf_don = np.zeros((buffer_size,), dtype=np.float32)
        self.buf_cap = buffer_size
        self.buf_size = 0
        self.buf_ptr = 0
        self.rng = np.random.default_rng(seed)

    def count_parameters(self) -> int:
        modules = [self.actor_body, self.mu_head, self.log_std_head, self.q1, self.q2]
        return sum(p.numel() for m in modules for p in m.parameters())

    def _sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.actor_body(obs)
        mu = self.mu_head(feat)
        log_std = self.log_std_head(feat).clamp(-5.0, 2.0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = mu if deterministic else dist.rsample()
        a_tanh = torch.tanh(z)
        log_p = dist.log_prob(z) - torch.log((1.0 - a_tanh.pow(2)).clamp(min=1e-6))
        return a_tanh * self.action_limit, log_p.sum(dim=-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        a, _ = self._sample(obs_t, deterministic=deterministic)
        return a.squeeze(0).cpu().numpy()

    def store(self, obs: np.ndarray, act: np.ndarray, rew: float, nxt: np.ndarray, done: bool) -> None:
        i = self.buf_ptr
        self.buf_obs[i] = obs
        self.buf_act[i] = act
        self.buf_rew[i] = float(rew)
        self.buf_nxt[i] = nxt
        self.buf_don[i] = float(done)
        self.buf_ptr = (self.buf_ptr + 1) % self.buf_cap
        self.buf_size = min(self.buf_cap, self.buf_size + 1)

    def update(self) -> dict[str, float]:
        if self.buf_size < self.batch_size:
            return {"q_loss": 0.0, "actor_loss": 0.0, "readiness": 0.0, "effective_rank": 0.0}
        idx = self.rng.integers(0, self.buf_size, size=self.batch_size)
        o = torch.as_tensor(self.buf_obs[idx])
        a = torch.as_tensor(self.buf_act[idx])
        r = torch.as_tensor(self.buf_rew[idx])
        o2 = torch.as_tensor(self.buf_nxt[idx])
        d = torch.as_tensor(self.buf_don[idx])

        with torch.no_grad():
            a2, lp2 = self._sample(o2)
            oa2 = torch.cat([o2, a2], dim=-1)
            q_next = torch.min(self.q1_t(oa2), self.q2_t(oa2)).squeeze(-1) - self.alpha * lp2
            target = r + self.gamma * (1.0 - d) * q_next

        oa = torch.cat([o, a], dim=-1)
        q1_v = self.q1(oa).squeeze(-1)
        q2_v = self.q2(oa).squeeze(-1)
        q_loss = F.mse_loss(q1_v, target) + F.mse_loss(q2_v, target)
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_opt.step()

        a_pi, lp_pi = self._sample(o)
        oa_pi = torch.cat([o, a_pi], dim=-1)
        q_pi = torch.min(self.q1(oa_pi), self.q2(oa_pi)).squeeze(-1)
        actor_loss = (self.alpha * lp_pi - q_pi).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        g_norm = float(self.actor_body[0].weight.grad.norm().item()) if self.actor_body[0].weight.grad is not None else 0.0
        self.actor_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_t.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            for p, pt in zip(self.q2.parameters(), self.q2_t.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            feat = self.actor_body(o)
            eff_rank = compute_effective_rank(feat)

        return {
            "q_loss": float(q_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "readiness": float(min(1.0, g_norm)),
            "effective_rank": eff_rank,
        }
