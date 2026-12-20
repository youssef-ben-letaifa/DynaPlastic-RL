"""Suite B: Non-Stationary Biomechanical Motor Control Wrapper (MuJoCo / MyoSuite CPU).

Wraps lightweight CPU-feasible continuous control tasks (e.g. Reacher-v5, HalfCheetah-v5,
or myoElbowPose if MyoSuite is available on Windows) with explicit physiological
non-stationary perturbations:
  1. 3CC-r progressive actuator/muscle fatigue dynamics (Xia & Frey Law 2008).
  2. Signal-dependent + additive motor execution noise (Harris-Wolpert noise).
  3. Sequential body-mass & contact-friction shifts: 0.5x -> 1.0x -> 1.5x -> 2.0x.

Also tracks clean Plasticity Score in [0, 1] and zero-shot Transfer Gap Delta(GAP_e).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class MotorRegimeSpec:
    regime_id: int
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    fatigue_rate: float = 0.0
    recovery_rate: float = 0.05
    motor_noise_std: float = 0.0
    signal_dep_noise: float = 0.0


DEFAULT_MOTOR_REGIMES = [
    MotorRegimeSpec(regime_id=0, mass_scale=0.5, friction_scale=0.8, fatigue_rate=0.004, motor_noise_std=0.02, signal_dep_noise=0.03),
    MotorRegimeSpec(regime_id=1, mass_scale=1.0, friction_scale=1.0, fatigue_rate=0.008, motor_noise_std=0.03, signal_dep_noise=0.05),
    MotorRegimeSpec(regime_id=2, mass_scale=1.5, friction_scale=1.3, fatigue_rate=0.012, motor_noise_std=0.04, signal_dep_noise=0.07),
    MotorRegimeSpec(regime_id=3, mass_scale=2.0, friction_scale=1.6, fatigue_rate=0.016, motor_noise_std=0.05, signal_dep_noise=0.09),
]


class ThreeCompartmentFatigue:
    """3CC-r muscle/actuator fatigue model (Xia & Frey Law 2008).

    Tracks fractions (M_A, M_F, M_R) with M_A + M_F + M_R = 1 per actuator:
      - M_A: active motor units generating torque
      - M_F: fatigued units (unavailable until recovered)
      - M_R: resting units ready to recruit
    """

    def __init__(
        self,
        num_actuators: int,
        fatigue_rate: float = 0.008,
        recovery_rate: float = 0.05,
        rest_recovery_mult: float = 2.0,
        dt: float = 0.05,
    ) -> None:
        self.num_actuators = int(num_actuators)
        self.fatigue_rate = float(fatigue_rate)
        self.recovery_rate = float(recovery_rate)
        self.rest_recovery_mult = float(rest_recovery_mult)
        self.dt = float(dt)
        self.reset()

    def reset(self) -> None:
        self.m_a = np.zeros(self.num_actuators, dtype=np.float64)
        self.m_f = np.zeros(self.num_actuators, dtype=np.float64)
        self.m_r = np.ones(self.num_actuators, dtype=np.float64)

    def step(self, target_load: np.ndarray) -> np.ndarray:
        """Advance fatigue state and return effective torque scaling factor in [0.2, 1.0]."""
        tl = np.clip(np.abs(np.asarray(target_load, dtype=np.float64)), 0.0, 1.0)
        if self.fatigue_rate <= 0.0:
            return np.ones(self.num_actuators, dtype=np.float32)

        # Controller drive C(t) recruits resting units or relaxes active units
        deficit = tl - self.m_a
        c_rec = np.where(deficit >= 0.0, np.minimum(deficit, self.m_r) * 10.0, deficit * 10.0)
        r_eff = np.where(self.m_a < tl, self.recovery_rate, self.recovery_rate * self.rest_recovery_mult)

        dm_a = c_rec - self.fatigue_rate * self.m_a
        dm_f = self.fatigue_rate * self.m_a - r_eff * self.m_f
        dm_r = -c_rec + r_eff * self.m_f

        self.m_a = np.clip(self.m_a + self.dt * dm_a, 0.0, 1.0)
        self.m_f = np.clip(self.m_f + self.dt * dm_f, 0.0, 0.8)
        self.m_r = np.clip(1.0 - self.m_a - self.m_f, 0.0, 1.0)
        return (1.0 - self.m_f).astype(np.float32)


class NonStationaryMotorWrapper(gym.Wrapper):
    """Wraps a MuJoCo/MyoSuite Gymnasium env with non-stationary biomechanical shifts."""

    def __init__(
        self,
        env_id: str = "Reacher-v4",
        episodes_per_regime: int = 30,
        regimes: list[MotorRegimeSpec] | None = None,
        seed: int = 0,
        fixed_regime: MotorRegimeSpec | None = None,
    ) -> None:
        env = gym.make(env_id)
        super().__init__(env)
        self.env_id = env_id
        self.episodes_per_regime = int(episodes_per_regime)
        self.regimes = regimes or list(DEFAULT_MOTOR_REGIMES)
        self.fixed_regime = fixed_regime
        self.rng = np.random.default_rng(seed)
        self.episode_idx = 0
        self.regime_id = 0
        self.current_spec = fixed_regime if fixed_regime is not None else self.regimes[0]

        # Snapshot original MuJoCo physics parameters so shifts are exact & non-cumulative!
        self._base_body_mass: np.ndarray | None = None
        self._base_geom_friction: np.ndarray | None = None
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "model"):
            model = unwrapped.model
            if hasattr(model, "body_mass"):
                self._base_body_mass = np.array(model.body_mass, copy=True)
            if hasattr(model, "geom_friction"):
                self._base_geom_friction = np.array(model.geom_friction, copy=True)

        act_dim = int(np.prod(self.action_space.shape))
        self.fatigue = ThreeCompartmentFatigue(num_actuators=act_dim, fatigue_rate=self.current_spec.fatigue_rate)
        self._apply_physics_regime(self.current_spec)

    def _apply_physics_regime(self, spec: MotorRegimeSpec) -> None:
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "model"):
            model = unwrapped.model
            if self._base_body_mass is not None:
                model.body_mass[:] = self._base_body_mass * float(spec.mass_scale)
            if self._base_geom_friction is not None:
                model.geom_friction[:] = self._base_geom_friction * float(spec.friction_scale)
        self.fatigue.fatigue_rate = float(spec.fatigue_rate)
        self.fatigue.recovery_rate = float(spec.recovery_rate)

    def _maybe_switch_regime(self) -> bool:
        if self.fixed_regime is not None:
            return False
        new_id = (self.episode_idx // self.episodes_per_regime) % len(self.regimes)
        if new_id != self.regime_id:
            self.regime_id = new_id
            self.current_spec = self.regimes[new_id]
            self._apply_physics_regime(self.current_spec)
            return True
        return False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        switched = self._maybe_switch_regime()
        self.fatigue.reset()
        obs, info = self.env.reset(seed=seed, options=options)
        info = dict(info)
        info["regime_id"] = self.current_spec.regime_id
        info["regime_switched"] = switched
        info["mass_scale"] = self.current_spec.mass_scale
        info["friction_scale"] = self.current_spec.friction_scale
        info["mean_fatigue"] = float(self.fatigue.m_f.mean())
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float32)
        low = self.action_space.low
        high = self.action_space.high
        a_clip = np.clip(a, low, high)
        scale = np.maximum(np.abs(low), np.abs(high))
        scale = np.where(scale > 1e-6, scale, 1.0)
        norm_load = np.clip(np.abs(a_clip) / scale, 0.0, 1.0)

        # Apply 3CC-r progressive fatigue
        fatigue_mult = self.fatigue.step(norm_load)
        a_eff = a_clip * fatigue_mult

        # Apply signal-dependent + additive motor execution noise
        if self.current_spec.motor_noise_std > 0.0 or self.current_spec.signal_dep_noise > 0.0:
            sigma = (self.current_spec.motor_noise_std + self.current_spec.signal_dep_noise * np.abs(a_eff)) * scale
            a_eff = a_eff + self.rng.normal(0.0, sigma).astype(np.float32)
        a_eff = np.clip(a_eff, low, high)

        obs, rew, term, trunc, info = self.env.step(a_eff)
        done = bool(term or trunc)
        if done:
            self.episode_idx += 1
        info = dict(info)
        info["regime_id"] = self.current_spec.regime_id
        info["mass_scale"] = self.current_spec.mass_scale
        info["friction_scale"] = self.current_spec.friction_scale
        info["mean_fatigue"] = float(self.fatigue.m_f.mean())
        return np.asarray(obs, dtype=np.float32), float(rew), bool(term), bool(trunc), info

    def restore_base_physics(self) -> None:
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "model"):
            model = unwrapped.model
            if self._base_body_mass is not None:
                model.body_mass[:] = self._base_body_mass
            if self._base_geom_friction is not None:
                model.geom_friction[:] = self._base_geom_friction


def compute_plasticity_score(train_returns_early: np.ndarray, train_returns_late: np.ndarray, ref_scale: float | None = None) -> float:
    """Normalized Plasticity Score in [0, 1] tracking retention/improvement across shifts."""
    early = float(np.mean(train_returns_early))
    late = float(np.mean(train_returns_late))
    denom = float(ref_scale) if ref_scale is not None and ref_scale > 1e-6 else max(abs(early), abs(late), 1.0)
    return float(np.clip(0.5 + 0.5 * (late - early) / denom, 0.0, 1.0))


def compute_transfer_gap(source_return: float, target_zero_shot_return: float) -> float:
    """Zero-shot Transfer Gap Delta(GAP_e) = target_zero_shot - source_return."""
    return float(target_zero_shot_return - source_return)
