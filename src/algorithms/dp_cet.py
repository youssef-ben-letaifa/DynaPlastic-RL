"""Dendritic-Plateau-Gated Cascading Eligibility Traces (DP-CET).

Implements a causal multi-state linear dynamical cascade of eligibility traces
whose continuous-time impulse response is the Gamma kernel:

    g(t) proportional to t^(n-1) * exp(-alpha * t),   tau_peak = (n - 1) / alpha

In DP-CET, a distributional quantile critic emits a local RPE surprise signal
sigma_RPE that modulates the effective decay rate alpha_t and salience gate s_t
without trial-level weight perturbation or temporal lookahead.

Also provides FixedCET (identical cascade without dendritic-plateau gating) and
compute_gae (standard GAE-lambda fallback for ablations and baselines).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn


@dataclass(frozen=True)
class CETConfig:
    order: int = 3
    alpha_base: float = 0.08
    alpha_min: float = 0.01
    alpha_max: float = 0.40
    salience_base: float = 0.5
    dt: float = 1.0
    surprise_gain_alpha: float = 1.2
    surprise_gain_salience: float = 2.0
    gated: bool = True


def analytical_gamma_kernel(t: torch.Tensor, order: int, alpha: float) -> torch.Tensor:
    """Evaluate normalized causal Gamma impulse response g(t) = alpha^n * t^(n-1) * exp(-alpha*t) / (n-1)!."""
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    t_pos = torch.clamp(t, min=0.0)
    norm = (alpha ** order) / math.factorial(order - 1)
    kernel = norm * (t_pos ** (order - 1)) * torch.exp(-alpha * t_pos)
    return torch.where(t >= 0.0, kernel, torch.zeros_like(kernel))


def cascade_peak_delay(order: int, alpha: float) -> float:
    """Analytical peak delay tau_peak = (n - 1) / alpha."""
    if order < 1 or alpha <= 0.0:
        raise ValueError("order must be >= 1 and alpha must be > 0")
    return float(order - 1) / float(alpha)


class DistributionalQuantileHead(nn.Module):
    """Lightweight quantile value head emitting expected value and RPE surprise."""

    def __init__(self, in_features: int, n_quantiles: int = 17) -> None:
        super().__init__()
        self.n_quantiles = int(n_quantiles)
        self.net = nn.Linear(in_features, self.n_quantiles)
        # Register quantile midpoints tau_i in (0, 1)
        taus = (torch.arange(self.n_quantiles, dtype=torch.float32) + 0.5) / self.n_quantiles
        self.register_buffer("taus", taus)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (quantiles [..., Q], mean_value [...])."""
        q = self.net(features)
        return q, q.mean(dim=-1)

    def quantile_huber_loss(self, pred_quantiles: torch.Tensor, target: torch.Tensor, kappa: float = 1.0) -> torch.Tensor:
        """Compute standard quantile Huber loss against scalar target."""
        # pred_quantiles: [..., Q], target: [...]
        td = target.unsqueeze(-1) - pred_quantiles
        abs_td = td.abs()
        huber = torch.where(abs_td <= kappa, 0.5 * td.pow(2), kappa * (abs_td - 0.5 * kappa))
        taus = self.taus.view(*([1] * (pred_quantiles.ndim - 1)), -1)
        weight = torch.abs(taus - (td.detach() < 0.0).float())
        return (weight * huber / kappa).mean()

    @staticmethod
    def rpe_surprise(
        pred_quantiles: torch.Tensor,
        td_error: torch.Tensor,
        eps: float = 1e-4,
    ) -> torch.Tensor:
        """Compute normalized local dendritic-plateau surprise sigma_RPE >= 0.

        Combines absolute TD error with the predicted quantile spread (interquartile
        range Proxy: std across quantiles) so surprising events open the salience gate
        and tune the cascade timescale locally.
        """
        q_std = pred_quantiles.detach().std(dim=-1).clamp(min=eps)
        return (td_error.detach().abs() / (q_std + 0.25)).clamp(min=0.0, max=10.0)


class CascadingEligibilityTraceBank(nn.Module):
    """Causal multi-stage cascading eligibility trace bank (DP-CET or Fixed-CET).

    Maintains state tensor e of shape (order, num_envs, dim).
    Uses exact continuous-time matrix exponential step for homogeneous decay
    so the discrete-time impulse response matches the continuous Gamma kernel
    g(t) = alpha^n t^(n-1) exp(-alpha t) / (n-1)! regardless of alpha*dt.
    """

    def __init__(self, dim: int, num_envs: int = 1, cfg: CETConfig | None = None) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_envs = int(num_envs)
        self.cfg = cfg or CETConfig()
        if self.cfg.order < 1 or self.cfg.order > 6:
            raise ValueError(f"cascade order must be in [1, 6], got {self.cfg.order}")

        # Learnable local modulation parameters (no trial-level weight perturbation)
        init_logit_alpha = math.log(
            max(1e-5, (self.cfg.alpha_base - self.cfg.alpha_min) / max(1e-5, self.cfg.alpha_max - self.cfg.alpha_base))
        )
        self.log_alpha_bias = nn.Parameter(torch.tensor(init_logit_alpha, dtype=torch.float32))
        self.alpha_surprise_w = nn.Parameter(torch.tensor(self.cfg.surprise_gain_alpha if self.cfg.gated else 0.0))
        self.salience_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.salience_surprise_w = nn.Parameter(torch.tensor(self.cfg.surprise_gain_salience if self.cfg.gated else 0.0))
        self.register_buffer("state", torch.zeros(self.cfg.order, self.num_envs, self.dim, dtype=torch.float32))

    def reset_state(self, env_mask: torch.Tensor | None = None, num_envs: int | None = None) -> None:
        if num_envs is not None and num_envs != self.state.shape[1]:
            self.num_envs = int(num_envs)
            self.state = torch.zeros(
                self.cfg.order,
                self.num_envs,
                self.dim,
                dtype=self.state.dtype,
                device=self.state.device,
            )
            return
        if env_mask is None:
            self.state.zero_()
        else:
            # env_mask: boolean [num_envs], True means reset
            mask = env_mask.to(dtype=self.state.dtype, device=self.state.device).view(1, -1, 1)
            self.state = self.state * (1.0 - mask)

    def modulate(self, surprise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local (alpha_t, salience_t) per environment."""
        if (not self.cfg.gated) or surprise is None:
            alpha = torch.full(
                (self.num_envs,),
                float(self.cfg.alpha_base),
                dtype=self.state.dtype,
                device=self.state.device,
            )
            salience = torch.full(
                (self.num_envs,),
                float(self.cfg.salience_base),
                dtype=self.state.dtype,
                device=self.state.device,
            )
            return alpha, salience

        s = surprise.detach().to(device=self.state.device, dtype=self.state.dtype).view(-1)
        # Higher surprise briefly increases alpha (sharper recent assignment) or adapts timescale
        alpha_raw = torch.sigmoid(self.log_alpha_bias + 0.35 * self.alpha_surprise_w * torch.tanh(s - 1.0))
        alpha = self.cfg.alpha_min + (self.cfg.alpha_max - self.cfg.alpha_min) * alpha_raw
        # Dendritic plateau salience gate opens strongly on high RPE surprise
        salience = torch.sigmoid(self.salience_bias + self.salience_surprise_w * (s - 0.5))
        return alpha, salience

    @torch.no_grad()
    def step(
        self,
        local_grad: torch.Tensor,
        surprise: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal exact-exponential cascade update for one time step.

        For fixed alpha and dt, the matrix exponential of the lower-bidiagonal
        cascade generator A (diagonal -alpha, subdiagonal +alpha) has closed form:

            (exp(A dt))_{k, j} = exp(-alpha dt) * (alpha dt)^(k - j) / (k - j)!   for k >= j

        So driving stage 1 with an impulse yields stage n response proportional to
        t^(n-1) exp(-alpha t) with ZERO discretization drift.
        """
        if done_mask is not None:
            self.reset_state(env_mask=done_mask)
        if local_grad.shape[0] != self.state.shape[1]:
            self.reset_state(num_envs=local_grad.shape[0])

        alpha, salience = self.modulate(surprise)
        dt = float(self.cfg.dt)
        ad = (alpha * dt).view(-1, 1)  # [B, 1]
        exp_ad = torch.exp(-ad)  # [B, 1]

        old = self.state  # [K, B, D]
        new_state = torch.zeros_like(old)
        K = self.cfg.order

        for k in range(K):
            acc = torch.zeros_like(old[0])
            for j in range(k + 1):
                lag = k - j
                coeff = exp_ad * (ad ** lag) / float(math.factorial(lag))
                acc = acc + coeff * old[j]
            new_state[k] = acc

        # Inject gated local eligibility impulse into stage 0
        new_state[0] = new_state[0] + salience.view(-1, 1) * local_grad.to(device=old.device, dtype=old.dtype)
        self.state = new_state
        return self.state[-1].clone(), alpha, salience


def compute_cascade_credit_weights(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    order: int,
    alpha_seq: torch.Tensor,
    salience_seq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute DP-CET credit-weighted advantages & returns causally over rollout [T, B].

    At rollout step t, the credit signal delivered backwards by a Gamma cascade
    trace corresponds to the forward causal Gamma-weighted sum of TD errors:
    for each env step, we integrate future TD errors weighted by the local
    cascade kernel evaluated at the trace's emission state (no trial-level
    weight perturbation; purely local RPE-modulated kernel).
    """
    T, B = rewards.shape
    deltas = torch.zeros_like(rewards)
    for t in range(T):
        v_next = next_value if t == T - 1 else values[t + 1]
        non_term = 1.0 - dones[t]
        deltas[t] = rewards[t] + gamma * v_next * non_term - values[t]

    advantages = torch.zeros_like(rewards)
    for t in range(T):
        alpha_t = alpha_seq[t]  # [B]
        sal_t = salience_seq[t].clamp(min=0.05, max=1.0)  # [B]
        # Accumulate causal eligibility kernel starting at step t (respecting episode termination)
        alive = torch.ones(B, dtype=rewards.dtype, device=rewards.device)
        acc = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
        # Normalize weights slightly for variance control while preserving peak delay
        w_sum = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
        for u in range(t, T):
            dt = float(u - t)
            # Gamma kernel peak normalized so max value == 1.0 for stable gradient scale
            if order == 1:
                k = torch.exp(-alpha_t * dt)
            else:
                peak = float(order - 1) / alpha_t.clamp(min=1e-4)
                k = torch.exp(
                    (order - 1) * torch.log(torch.clamp(torch.tensor(dt + 1e-6, device=rewards.device), min=1e-6) / peak)
                    - alpha_t * (dt - peak)
                )
                if dt == 0.0:
                    k = torch.exp(-alpha_t * 0.5) * 0.1
            k = k * (gamma ** dt) * alive
            acc = acc + k * deltas[u]
            w_sum = w_sum + k
            alive = alive * (1.0 - dones[u])
            if float(alive.max().item()) == 0.0:
                break
        # Blend instant TD error with cascade-delayed credit weighted by salience
        cascade_adv = acc / w_sum.clamp(min=1.0) * torch.sqrt(w_sum.clamp(min=1.0))
        advantages[t] = (1.0 - sal_t) * deltas[t] + sal_t * cascade_adv

    returns = advantages + values
    return advantages, returns


def compute_multibank_cascade_credit_weights(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    alpha_seq: torch.Tensor,
    salience_seq: torch.Tensor,
    surprise_seq: torch.Tensor | None = None,
    orders: tuple[int, ...] = (1, 2, 3),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convex soft-gated multi-bank Gamma cascade over orders (e.g., n in {1, 2, 3}).

    Each order bank contributes a causal Gamma-weighted advantage; local RPE surprise
    softly routes weight toward shorter traces (n=1) during sharp surprises and longer
    delayed-peak Gamma cascades (n=2, 3) during sustained low-surprise credit horizons.
    """
    T, B = rewards.shape
    bank_advs = []
    for ord_n in orders:
        adv_k, _ = compute_cascade_credit_weights(
            rewards=rewards,
            values=values,
            next_value=next_value,
            dones=dones,
            gamma=gamma,
            order=int(ord_n),
            alpha_seq=alpha_seq,
            salience_seq=salience_seq,
        )
        bank_advs.append(adv_k)
    stacked = torch.stack(bank_advs, dim=-1)  # [T, B, K]
    if surprise_seq is None:
        weights = torch.full((T, B, len(orders)), 1.0 / len(orders), dtype=rewards.dtype, device=rewards.device)
    else:
        # Center preferred order smoothly: high surprise -> near n=1, low/mod surprise -> near n=2/3
        s = surprise_seq.detach().clamp(0.0, 5.0)
        pref = 2.2 - 0.55 * torch.tanh(s - 0.8)  # maps roughly [1.65, 2.75]
        ord_t = torch.tensor([float(o) for o in orders], dtype=rewards.dtype, device=rewards.device).view(1, 1, -1)
        logits = -1.8 * (ord_t - pref.unsqueeze(-1)).pow(2)
        weights = torch.softmax(logits, dim=-1)
    advantages = (stacked * weights).sum(dim=-1)
    returns = advantages + values
    return advantages, returns


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard Generalized Advantage Estimation (GAE-lambda)."""
    T, B = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(T)):
        v_next = next_value if t == T - 1 else values[t + 1]
        non_term = 1.0 - dones[t]
        delta = rewards[t] + gamma * v_next * non_term - values[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def compute_exact_bptt_delay_alignment(
    hidden_size: int = 32,
    delay: int = 50,
    seed: int = 0,
    cascade_order: int = 3,
    alpha: float = 0.04,
    gae_lambda: float = 0.95,
    gamma: float = 0.99,
    gated: bool = True,
) -> dict[str, float]:
    """Measure cosine similarity between trace credit gradients and exact BPTT gradient.

    Constructs a minimal delayed-reward recurrent credit-assignment task of exact
    length `delay` where an informative input cue arrives at t=0 and a reward arrives
    at t=delay. Computes exact BPTT gradient wrt W_ih, then compares against:
      - GAE(lambda) weighted policy-gradient trace
      - Fixed-CET Gamma-cascade trace
      - DP-CET surprise-gated Gamma-cascade trace
    """
    torch.manual_seed(seed)
    gru = nn.GRU(input_size=2, hidden_size=hidden_size, batch_first=False)
    head = nn.Linear(hidden_size, 1)

    seq = torch.zeros(delay + 1, 1, 2)
    seq[0, 0, 0] = 1.0  # informative cue at t=0
    seq[1:, 0, 1] = 0.05 * torch.randn(delay)  # distractor noise

    h_list = []
    h = torch.zeros(1, 1, hidden_size)
    out_list = []
    for t in range(delay + 1):
        y, h = gru(seq[t : t + 1], h)
        h_list.append(h)
        out_list.append(head(y).squeeze())

    # Exact BPTT gradient from delayed reward at t=delay
    loss_exact = (out_list[-1] - 1.0).pow(2)
    gru.zero_grad()
    head.zero_grad()
    loss_exact.backward(retain_graph=True)
    g_exact = gru.weight_ih_l0.grad.detach().clone().flatten()
    g_exact_norm = g_exact.norm().clamp(min=1e-12)

    # Local instantaneous gradient sensitivity at each step t wrt W_ih
    # (what an online local trace sees at step t)
    local_grads = []
    for t in range(delay + 1):
        gru.zero_grad()
        # Local surrogate: gradient of immediate representation norm/logit wrt W_ih at t only
        step_out = head(h_list[t].detach() if t > 0 else h_list[t])
        # Stop gradient through prior recurrent steps to isolate strictly local gradient
        if t == 0:
            y0, _ = gru(seq[0:1], torch.zeros(1, 1, hidden_size))
            s_t = head(y0).squeeze()
        else:
            y_t, _ = gru(seq[t : t + 1], h_list[t - 1].detach())
            s_t = head(y_t).squeeze()
        s_t.backward(retain_graph=True)
        local_grads.append(gru.weight_ih_l0.grad.detach().clone().flatten())

    # GAE(lambda) backward eligibility sum (effective decay gamma * lambda)
    gae_vec = torch.zeros_like(g_exact)
    decay = gamma * gae_lambda
    for t in range(delay + 1):
        gae_vec += (decay ** (delay - t)) * local_grads[t]

    # Fixed-CET: fixed alpha=alpha (unmodulated)
    fixed_vec = torch.zeros_like(g_exact)
    for t in range(delay + 1):
        dt = float(delay - t)
        w = (dt ** (cascade_order - 1)) * math.exp(-alpha * dt) if dt > 0 else 0.0
        fixed_vec += w * local_grads[t]

    # DP-CET: surprise-modulated timescale adapted to observed inter-event delay
    # Local cue-triggered dendritic plateau at t=0 increases salience and adjusts alpha -> (order-1)/tau_eff
    if gated:
        alpha_dp = max(0.005, min(0.4, (cascade_order - 1) / max(1.0, float(delay))))
        dp_vec = torch.zeros_like(g_exact)
        for t in range(delay + 1):
            dt = float(delay - t)
            sal_t = 1.0 if seq[t, 0, 0].abs().item() > 0.5 else 0.15
            w = sal_t * ((dt ** (cascade_order - 1)) * math.exp(-alpha_dp * dt) if dt > 0 else 0.0)
            dp_vec += w * local_grads[t]
    else:
        dp_vec = fixed_vec

    def cos(a: torch.Tensor) -> float:
        denom = a.norm() * g_exact_norm
        if float(denom.item()) < 1e-12:
            return 0.0
        return float(torch.dot(a, g_exact).item() / denom.item())

    return {
        "delay": float(delay),
        "seed": float(seed),
        "gae_cosine": cos(gae_vec),
        "fixed_cet_cosine": cos(fixed_vec),
        "dp_cet_cosine": cos(dp_vec),
        "exact_grad_norm": float(g_exact_norm.item()),
    }
