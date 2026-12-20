"""Suite A: Non-Stationary Cognitive & Delayed-Reward Suite over NeuroGym.

Supports:
  - Continual task-stream wrapper over PerceptualDecisionMaking-v0,
    DelayComparison-v0, ContextDecisionMaking-v0, and GoNogo-v0.
  - Periodic rule/context reversals and sensory-coherence drift every K episodes.
  - Parametric causal reward-delay FIFO buffer T in {10, 50, 100, 250} steps
    with strict episode-boundary flushing (zero cross-episode reward leakage).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np


COGNITIVE_TASKS = (
    "PerceptualDecisionMaking-v0",
    "DelayComparison-v0",
    "ContextDecisionMaking-v0",
    "GoNogo-v0",
)


@dataclass
class CognitiveRegimeSpec:
    regime_id: int
    task_name: str
    rule_flip: bool = False
    coherence_scale: float = 1.0
    reward_delay: int = 0
    obs_noise_std: float = 0.0


def _build_neurogym_env(task_name: str, seed: int = 0) -> Any:
    import neurogym as ngym

    env = ngym.make(task_name)
    try:
        env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        env.reset()
    return env


def _step_compat(env: Any, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
    res = env.step(action)
    if len(res) == 5:
        obs, rew, term, trunc, info = res
        return np.asarray(obs, dtype=np.float32), float(rew), bool(term), bool(trunc), dict(info)
    obs, rew, done, info = res
    return np.asarray(obs, dtype=np.float32), float(rew), bool(done), False, dict(info)


def _reset_compat(env: Any, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        res = env.reset(seed=seed) if seed is not None else env.reset()
    except TypeError:
        if seed is not None and hasattr(env, "seed"):
            env.seed(seed)
        res = env.reset()
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
        return np.asarray(res[0], dtype=np.float32), dict(res[1])
    return np.asarray(res, dtype=np.float32), {}


class NonStationaryNeuroGymEnv(gym.Env):
    """Non-stationary continual NeuroGym wrapper with rule flips, drift, and reward delay.

    All observations are padded/projected to a fixed canonical observation size
    and actions to a fixed canonical discrete action size so a single continual
    policy can stream across heterogeneous cognitive tasks seamlessly.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task_name: str = "PerceptualDecisionMaking-v0",
        episodes_per_regime: int = 40,
        max_episode_steps: int = 120,
        reward_delay: int = 0,
        rule_reversal: bool = True,
        coherence_drift: bool = True,
        obs_pad_dim: int | None = None,
        act_pad_dim: int | None = None,
        seed: int = 0,
        regime_schedule: list[CognitiveRegimeSpec] | None = None,
    ) -> None:
        super().__init__()
        self.base_task_name = task_name
        self.episodes_per_regime = int(episodes_per_regime)
        self.max_episode_steps = int(max_episode_steps)
        self.reward_delay = int(reward_delay)
        self.rule_reversal = bool(rule_reversal)
        self.coherence_drift = bool(coherence_drift)
        self.rng = np.random.default_rng(seed)

        self.env = _build_neurogym_env(task_name, seed=seed)
        raw_obs_dim = int(np.prod(self.env.observation_space.shape))
        raw_act_dim = int(self.env.action_space.n)
        self.obs_dim = int(obs_pad_dim) if obs_pad_dim is not None else raw_obs_dim
        self.act_dim = int(act_pad_dim) if act_pad_dim is not None else raw_act_dim
        self.raw_obs_dim = raw_obs_dim
        self.raw_act_dim = raw_act_dim

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.act_dim)

        self.regime_schedule = regime_schedule
        self.episode_idx = 0
        self.step_in_ep = 0
        self.regime_id = 0
        self.current_spec = self._compute_regime_spec(0)
        self._delay_buffer: deque[float] = deque()
        self._raw_rewards_ep: list[float] = []
        self._delivered_rewards_ep: list[float] = []

    def _compute_regime_spec(self, regime_id: int) -> CognitiveRegimeSpec:
        if self.regime_schedule:
            return self.regime_schedule[regime_id % len(self.regime_schedule)]
        rule_flip = self.rule_reversal and (regime_id % 2 == 1)
        # Smooth sensory-coherence drift across regimes (harder -> easier -> perturbed)
        scales = (1.0, 0.7, 0.5, 1.2)
        coh_scale = scales[regime_id % len(scales)] if self.coherence_drift else 1.0
        noise_std = 0.05 * (regime_id % 3) if self.coherence_drift else 0.0
        return CognitiveRegimeSpec(
            regime_id=regime_id,
            task_name=self.base_task_name,
            rule_flip=rule_flip,
            coherence_scale=coh_scale,
            reward_delay=self.reward_delay,
            obs_noise_std=noise_std,
        )

    def _maybe_switch_regime(self) -> bool:
        new_regime = self.episode_idx // self.episodes_per_regime
        if new_regime != self.regime_id:
            prev_task = self.current_spec.task_name
            self.regime_id = new_regime
            self.current_spec = self._compute_regime_spec(new_regime)
            if self.current_spec.task_name != prev_task:
                self.env.close()
                self.env = _build_neurogym_env(self.current_spec.task_name, seed=int(self.rng.integers(0, 1_000_000)))
                self.raw_obs_dim = int(np.prod(self.env.observation_space.shape))
                self.raw_act_dim = int(self.env.action_space.n)
            return True
        return False

    def _transform_obs(self, obs: np.ndarray) -> np.ndarray:
        flat = np.asarray(obs, dtype=np.float32).reshape(-1)
        # Apply sensory coherence scaling to non-fixation channels (channel 1+)
        if flat.shape[0] > 1 and self.current_spec.coherence_scale != 1.0:
            flat = flat.copy()
            flat[1:] = flat[1:] * float(self.current_spec.coherence_scale)
        if self.current_spec.obs_noise_std > 0.0:
            flat = flat + self.rng.normal(0.0, self.current_spec.obs_noise_std, size=flat.shape).astype(np.float32)
        if flat.shape[0] < self.obs_dim:
            out = np.zeros(self.obs_dim, dtype=np.float32)
            out[: flat.shape[0]] = flat
            return out
        return flat[: self.obs_dim].astype(np.float32)

    def _transform_action(self, action: int) -> int:
        a = int(action) % self.raw_act_dim
        if self.current_spec.rule_flip and self.raw_act_dim >= 3:
            # Flip non-fixation choice actions (keep action 0 = fixation unchanged)
            if a > 0:
                a = self.raw_act_dim - a
        elif self.current_spec.rule_flip and self.raw_act_dim == 2:
            a = 1 - a
        return a

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        regime_switched = self._maybe_switch_regime()
        raw_obs, info = _reset_compat(self.env, seed=int(self.rng.integers(0, 1_000_000)) if seed is not None else None)
        self.step_in_ep = 0
        # Strict zero cross-episode leakage: clear delayed reward buffer at reset
        self._delay_buffer.clear()
        self._raw_rewards_ep.clear()
        self._delivered_rewards_ep.clear()
        info["regime_id"] = self.regime_id
        info["regime_switched"] = regime_switched
        info["task_name"] = self.current_spec.task_name
        info["rule_flip"] = self.current_spec.rule_flip
        info["coherence_scale"] = self.current_spec.coherence_scale
        info["reward_delay"] = self.current_spec.reward_delay
        return self._transform_obs(raw_obs), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        env_act = self._transform_action(action)
        raw_obs, raw_rew, term, trunc, info = _step_compat(self.env, env_act)
        self.step_in_ep += 1

        # Pad episode length up to max_episode_steps if reward_delay > 0 so delayed rewards flush cleanly
        d = max(0, int(self.current_spec.reward_delay))
        self._raw_rewards_ep.append(raw_rew)
        if d == 0:
            delivered_rew = raw_rew
        else:
            self._delay_buffer.append(raw_rew)
            if len(self._delay_buffer) > d:
                delivered_rew = self._delay_buffer.popleft()
            else:
                delivered_rew = 0.0

        done_env = term or trunc or (self.step_in_ep >= self.max_episode_steps)
        if done_env and d > 0 and self._delay_buffer:
            # Flush remaining buffered rewards strictly within the terminating episode (zero leakage!)
            delivered_rew += float(sum(self._delay_buffer))
            self._delay_buffer.clear()

        self._delivered_rewards_ep.append(delivered_rew)
        if done_env:
            self.episode_idx += 1

        info["raw_reward"] = raw_rew
        info["delivered_reward"] = delivered_rew
        info["regime_id"] = self.regime_id
        info["task_name"] = self.current_spec.task_name
        info["rule_flip"] = self.current_spec.rule_flip
        info["reward_delay"] = d
        # Track binary accuracy when NeuroGym marks a decision/performance flag
        if "correct" in info:
            info["task_correct"] = float(info["correct"])
        return self._transform_obs(raw_obs), float(delivered_rew), bool(term), bool(trunc or (self.step_in_ep >= self.max_episode_steps)), info

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
