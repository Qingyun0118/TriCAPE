"""Step-1 per-channel Oracle headroom diagnosis on original CAMPE scenarios.

All diagnostic mechanisms live in subclasses of LegacyAerialEnv and
AdaptiveController so baseline files remain completely untouched.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch

from .config import DomainConfig, SimConfig, ideal_gap
from .environment import _clip_norm, _unit
from .experiment import _capture_profiles, _domain_for, _initial_info, _recovery_time, checkpoint_path
from .legacy_aerial import LegacyAerialConfig, LegacyAerialEnv
from .policy import AdaptiveController, _clip_norm_np


STRUCTURED_SCENARIOS: Tuple[str, ...] = (
    "gradual",
    "sudden",
    "joint",
    "recurrent",
)

OOD_DIAG_SCENARIOS: Tuple[str, ...] = (
    "strong_current",
    "direction_switch",
    "long_burst_loss",
    "random_target",
    "deceptive_target",
    "sensor_anomaly",
    "severe_thruster",
    "adversarial_mix",
    "blackout_chase",
    "recurrent_shift",
)

ALL_DIAG_SCENARIOS: Tuple[str, ...] = STRUCTURED_SCENARIOS + OOD_DIAG_SCENARIOS


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    description: str
    oracle_state: bool = False
    oracle_intent_score: bool = False
    oracle_intent_guard: bool = False
    oracle_current: bool = False
    oracle_attrib_feedback: bool = False
    oracle_attrib_act: bool = False


CHANNELS: Dict[str, ChannelSpec] = {
    "baseline": ChannelSpec(
        name="baseline",
        description="Exact legacy_uav CAMPE baseline (no oracle channels)",
    ),
    "O_state": ChannelSpec(
        name="O_state",
        description="Channel S: true instantaneous target position and ground velocity",
        oracle_state=True,
    ),
    "O_intent_score": ChannelSpec(
        name="O_intent_score",
        description="Channel A1: true future target displacement in _score_candidates only",
        oracle_intent_score=True,
    ),
    "O_intent_full": ChannelSpec(
        name="O_intent_full",
        description="Channel A2: true future target displacement in _score_candidates and _formation_guard_action",
        oracle_intent_score=True,
        oracle_intent_guard=True,
    ),
    "O_state_intent": ChannelSpec(
        name="O_state_intent",
        description="Channel S+A2: true target state and exact future trajectory (visual target ceiling)",
        oracle_state=True,
        oracle_intent_score=True,
        oracle_intent_guard=True,
    ),
    "O_current": ChannelSpec(
        name="O_current",
        description="Channel B: true team-mean AUV current injected into residual_ensemble",
        oracle_current=True,
    ),
    "O_attrib": ChannelSpec(
        name="O_attrib",
        description="Channel C1: true UAV-observable change attribution via feedback rate/weight multipliers",
        oracle_attrib_feedback=True,
    ),
    "O_attrib_full": ChannelSpec(
        name="O_attrib_full",
        description="Channel C2: true UAV-observable change attribution across feedback and act gating",
        oracle_attrib_feedback=True,
        oracle_attrib_act=True,
    ),
    "O_all": ChannelSpec(
        name="O_all",
        description="Combined ceiling: O_state + O_intent_full + O_current + O_attrib_full",
        oracle_state=True,
        oracle_intent_score=True,
        oracle_intent_guard=True,
        oracle_current=True,
        oracle_attrib_feedback=True,
        oracle_attrib_act=True,
    ),
}

CHANNEL_ORDER: Tuple[str, ...] = tuple(CHANNELS.keys())


def _base_current_vector(domain: DomainConfig, time_s: float) -> np.ndarray:
    theta = domain.current_turn_rate * time_s
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    base = np.array([domain.current_x, domain.current_y], dtype=np.float64)
    gust = domain.current_gust * np.array(
        [math.sin(0.075 * time_s + 0.4), math.cos(0.061 * time_s - 0.7)],
        dtype=np.float64,
    )
    return rot @ base + gust


def _uav_observable_phys_vector(domain: DomainConfig, time_s: float) -> np.ndarray:
    cur = _base_current_vector(domain, time_s)
    return np.array([
        cur[0],
        cur[1],
        domain.current_shear,
        domain.target_speed - 1.0,
        domain.target_evasion - 0.25,
        domain.target_deception,
    ], dtype=np.float64)


def is_physically_unchanged(domain: DomainConfig) -> bool:
    """True when all physical dynamics (current, target motion, thruster, scale) match source."""
    return (
        abs(domain.current_x) < 1e-9
        and abs(domain.current_y) < 1e-9
        and abs(domain.current_gust) < 1e-9
        and abs(domain.current_turn_rate) < 1e-9
        and abs(domain.current_shear) < 1e-9
        and abs(domain.target_speed - 1.0) < 1e-9
        and abs(domain.target_evasion - 0.25) < 1e-9
        and abs(domain.target_deception) < 1e-9
        and abs(domain.dynamics_scale - 1.0) < 1e-9
        and abs(domain.thruster_health - 1.0) < 1e-9
    )


def _current_at(cfg: SimConfig, auv_pos: np.ndarray, domain: DomainConfig, step_id: int) -> np.ndarray:
    t = step_id * cfg.dt
    base = _base_current_vector(domain, t)
    spatial = 0.10 * domain.current_gust * np.stack([
        np.sin(auv_pos[:, 1] / 19.0 + 0.03 * t),
        np.cos(auv_pos[:, 0] / 23.0 - 0.025 * t),
    ], axis=1)
    shear = domain.current_shear * np.stack([
        (auv_pos[:, 1] - 0.5 * cfg.arena_size) / cfg.arena_size,
        -(auv_pos[:, 0] - 0.5 * cfg.arena_size) / cfg.arena_size,
    ], axis=1)
    return base[None, :] + spatial + shear


def _step_target_deterministic(
    cfg: SimConfig,
    auv_pos: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    domain: DomainConfig,
    step_id: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-function mirror of PursuitEnv._move_target (no RNG, no env mutation)."""
    rel = auv_pos - target_pos
    angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gaps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2.0 * math.pi])
    k = int(np.argmax(gaps))
    gap_dir = sorted_angles[k] + 0.5 * gaps[k]
    gap_vec = np.array([math.cos(gap_dir), math.sin(gap_dir)], dtype=np.float64)
    away = _unit((target_pos - np.mean(auv_pos, axis=0))[None, :])[0]
    deception = domain.target_deception * np.array([
        math.sin(0.31 * step_id + 0.7 * seed),
        math.cos(0.27 * step_id - 0.3 * seed),
    ], dtype=np.float64)
    desired = (1.0 - domain.target_evasion) * _unit(target_vel[None, :])[0]
    desired += domain.target_evasion * (0.72 * gap_vec + 0.28 * away) + deception
    target_margin = cfg.desired_radius + 9.0
    soft_margin = target_margin + 16.0
    boundary_steer = np.zeros(2, dtype=np.float64)
    boundary_steer += np.where(target_pos < soft_margin, (soft_margin - target_pos) / 16.0, 0.0)
    boundary_steer -= np.where(
        target_pos > cfg.arena_size - soft_margin,
        (target_pos - (cfg.arena_size - soft_margin)) / 16.0,
        0.0,
    )
    desired += 1.35 * boundary_steer
    desired = _unit(desired[None, :])[0] * min(domain.target_speed, cfg.target_max_speed)
    turn = 0.18 + 0.22 * domain.target_evasion
    next_vel = (1.0 - turn) * target_vel + turn * desired
    next_vel = _clip_norm(next_vel[None, :], cfg.target_max_speed)[0]
    ambient = np.array([domain.current_x, domain.current_y], dtype=np.float64) * 0.25
    next_pos = target_pos + (next_vel + ambient) * cfg.dt
    hit = np.logical_or(next_pos < target_margin, next_pos > cfg.arena_size - target_margin)
    if np.any(hit):
        next_vel = next_vel.copy()
        next_vel[hit] *= -1.0
        next_pos = np.clip(next_pos, target_margin, cfg.arena_size - target_margin)
    return next_pos, next_vel


def predict_oracle_target_trajectory(
    env: LegacyAerialEnv,
    scenario: str,
    strength: float,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll out deterministic oracle target positions and pure displacements for h=0..H.

    Returns
    -------
    traj : ndarray of shape (horizon + 1, 2)
        Oracle target world positions starting at env.target_pos (h=0).
    delta : ndarray of shape (horizon + 1, 2)
        Pure displacement traj[h] - traj[0], with delta[0] == 0.
    """
    cfg = env.cfg
    horizon = max(1, int(horizon))
    t_pos = env.target_pos.copy()
    t_vel = env.target_vel.copy()
    a_pos = env.auv_pos.copy()
    a_vel = env.auv_vel.copy()
    cmd = env.prev_cmd.copy()
    traj = np.zeros((horizon + 1, 2), dtype=np.float64)
    traj[0] = t_pos
    for h in range(1, horizon + 1):
        step_idx = env.step_id + h - 1
        dom = _domain_for(scenario, min(step_idx, cfg.max_steps - 1), cfg.max_steps, strength)
        t_pos, t_vel = _step_target_deterministic(cfg, a_pos, t_pos, t_vel, dom, step_idx, env.seed)
        traj[h] = t_pos
        # Advance AUV positions forward for h >= 2 gap calculation without touching env RNG.
        cur = _current_at(cfg, a_pos, dom, step_idx)
        effective = dom.dynamics_scale * dom.thruster_health
        response = float(np.clip(0.34 * dom.dynamics_scale, 0.12, 0.48))
        a_vel = a_vel + response * (effective * cmd - a_vel)
        a_pos = np.clip(a_pos + (a_vel + cur) * cfg.dt, 0.0, cfg.arena_size)
    delta = traj - traj[0:1]
    return traj, delta


def _interp_delta(delta: np.ndarray, lead_time: float, dt: float) -> np.ndarray:
    max_h = len(delta) - 1
    steps = float(np.clip(lead_time / max(dt, 1e-6), 0.0, float(max_h)))
    lo = int(math.floor(steps))
    hi = min(max_h, lo + 1)
    frac = steps - lo
    return (1.0 - frac) * delta[lo] + frac * delta[hi]


@dataclass
class OracleSignal:
    true_target_pos: np.ndarray
    true_target_vel: np.ndarray
    delta_traj: np.ndarray
    true_mean_current: np.ndarray
    uav_phys_shifted: bool
    uav_target_maneuver: bool
    recent_shift: float
    phys_unchanged: bool


class OracleAttributionTracker:
    """Tracks true UAV-observable physical domain transitions for O_attrib channels."""

    def __init__(self, dt: float):
        self.dt = float(dt)
        self.prev_vec = np.zeros(6, dtype=np.float64)
        self.has_shifted = False
        self.change_age = 1e6

    def update(self, domain: DomainConfig, step_id: int) -> Tuple[bool, bool, float]:
        time_s = step_id * self.dt
        vec = _uav_observable_phys_vector(domain, time_s)
        uav_phys_shifted = float(np.linalg.norm(vec)) > 0.08
        uav_target_maneuver = (
            abs(domain.target_speed - 1.0) > 0.15
            or abs(domain.target_evasion - 0.25) > 0.10
            or abs(domain.target_deception) > 0.08
        )
        delta_norm = float(np.linalg.norm(vec - self.prev_vec))
        if delta_norm > 0.015:
            self.has_shifted = True
            self.change_age = 0.0
        elif self.has_shifted:
            self.change_age += self.dt
        self.prev_vec = vec
        recent = math.exp(-self.change_age / 10.0) if (self.has_shifted and uav_phys_shifted) else 0.0
        return uav_phys_shifted, uav_target_maneuver, float(recent)


class OracleDiagnosisEnv(LegacyAerialEnv):
    """LegacyAerialEnv subclass that optionally injects true target state (O_state).

    When oracle_state is False, behavior is identical to LegacyAerialEnv.
    """

    def __init__(
        self,
        cfg: SimConfig,
        aerial_config: Optional[LegacyAerialConfig] = None,
        seed: int = 0,
        *,
        oracle_state: bool = False,
    ):
        self.oracle_state = bool(oracle_state)
        super().__init__(cfg, aerial_config=aerial_config, seed=seed)

    def _communicate(self, domain: DomainConfig) -> None:
        super()._communicate(domain)
        if self.oracle_state:
            ambient = np.array([domain.current_x, domain.current_y], dtype=np.float64) * 0.25
            self.cached_target = self.target_pos.copy()
            self.cached_target_vel = (self.target_vel + ambient).copy()


class OracleDiagnosisController(AdaptiveController):
    """AdaptiveController subclass implementing isolated per-channel Oracle hooks.

    When spec == CHANNELS["baseline"], all methods delegate directly to
    AdaptiveController for bit-for-bit legacy identity.
    """

    def __init__(
        self,
        cfg: SimConfig,
        method: str,
        checkpoint: Path,
        spec: ChannelSpec,
        seed: int = 0,
        ablation: str = "full",
        device: Optional[str] = None,
    ):
        super().__init__(
            cfg=cfg,
            method=method,
            checkpoint=checkpoint,
            seed=seed,
            ablation=ablation,
            device=device,
        )
        self.spec = spec
        self.oracle_signal: Optional[OracleSignal] = None
        self.next_oracle_current: Optional[np.ndarray] = None
        self.last_gate_multiplier: float = 1.0

    def set_oracle_signal(self, signal: OracleSignal) -> None:
        self.oracle_signal = signal
        if self.spec.oracle_current:
            self.residual_ensemble[:] = signal.true_mean_current[None, :]

    def _compute_attrib_gate(self, obs: Dict[str, np.ndarray]) -> Tuple[float, float]:
        sig = self.oracle_signal
        if sig is None:
            return 1.0, 1.0
        comm_p = float(np.clip(0.65 * float(np.mean(obs["per"])) + 0.10 * float(np.mean(obs["aoi"])), 0.0, 1.0))
        if sig.uav_phys_shifted:
            gate = float(np.clip(1.0 + 1.5 * sig.recent_shift, 0.3, 2.5))
            return gate, gate
        # Physical environment unshifted (e.g. pure communication/sensor fault or pre-shift):
        if self.spec.oracle_attrib_act:
            rate_mult = float(np.clip(1.0 - 0.7 * comm_p, 0.3, 1.0))
            weight_mult = float(np.clip(1.0 - 0.85 * comm_p, 0.15, 1.0))
            if self.sensor_disagreement_score > 0.15:
                weight_mult = min(weight_mult, 0.25)
            return rate_mult, weight_mult
        gate = float(np.clip(1.0 - 0.7 * comm_p, 0.3, 1.0))
        return gate, gate

    def _robust_observation(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if not self.spec.oracle_attrib_act or self.oracle_signal is None:
            return super()._robust_observation(obs)
        if not self.oracle_signal.uav_target_maneuver:
            return super()._robust_observation(obs)
        # Preserve exact sensor_disagreement & robust target filtering, then
        # remove acoustic attenuation on maneuver_pressure when UAV confirms
        # genuine target maneuvering independently of acoustic links.
        prev_pressure = self.maneuver_pressure_score
        filtered = super()._robust_observation(obs)
        if self.last_obs is not None and self.robust_target_vel is not None:
            previous_velocity = np.asarray(self.last_obs["target_vel"], dtype=np.float64)
            velocity_change = float(np.linalg.norm(
                self.robust_target_vel - previous_velocity
            )) / max(self.cfg.target_max_speed, 1e-6)
            raw_pressure = float(np.clip((velocity_change - 0.025) / 0.22, 0.0, 1.0))
            maneuver_rate = 0.42 if raw_pressure > prev_pressure else 0.10
            self.maneuver_pressure_score = float(np.clip(
                (1.0 - maneuver_rate) * prev_pressure + maneuver_rate * raw_pressure,
                0.0,
                1.0,
            ))
            if self.maneuver_pressure_history:
                self.maneuver_pressure_history[-1] = self.maneuver_pressure_score
        return filtered

    def _refresh_kinematic_novelty(self, obs: Dict[str, np.ndarray]) -> None:
        if not self.spec.oracle_attrib_act or self.oracle_signal is None:
            super()._refresh_kinematic_novelty(obs)
            return
        if not self.oracle_signal.uav_target_maneuver:
            super()._refresh_kinematic_novelty(obs)
            return
        if self.ablation == "no_kinematic_gate":
            self.kinematic_novelty_score = 0.0
            return
        velocity = np.asarray(obs["target_vel"], dtype=np.float64)
        if self.target_velocity_ema is None:
            self.target_velocity_ema = velocity.copy()
            self.kinematic_novelty_score = 0.0
            return
        speed_scale = max(self.cfg.target_max_speed, 1e-6)
        innovation = (velocity - self.target_velocity_ema) / speed_scale
        innovation_norm = float(np.linalg.norm(innovation))
        self.target_velocity_ema = 0.88 * self.target_velocity_ema + 0.12 * velocity
        self.target_innovation_ema = 0.76 * self.target_innovation_ema + 0.24 * innovation
        self.target_innovation_scale = 0.76 * self.target_innovation_scale + 0.24 * innovation_norm
        coherent_norm = float(np.linalg.norm(self.target_innovation_ema))
        coherence = coherent_norm / max(self.target_innovation_scale + 0.025, 1e-6)
        self.kinematic_coherence_score = float(np.clip(
            0.78 * self.kinematic_coherence_score + 0.22 * coherence, 0.0, 1.0
        ))
        persistent_change = float(np.clip((coherent_norm - 0.018) / 0.115, 0.0, 1.0))
        # UAV independently verifies target maneuver -> bypass acoustic freshness/reliability choke.
        raw_score = float(np.clip(persistent_change * coherence, 0.0, 1.0))
        rate = 0.38 if raw_score > self.kinematic_novelty_score else 0.09
        self.kinematic_novelty_score = float(np.clip(
            (1.0 - rate) * self.kinematic_novelty_score + rate * raw_score, 0.0, 1.0
        ))

    def _formation_guard_action(
        self,
        obs: Dict[str, np.ndarray],
        *,
        use_mode_priors: bool = True,
    ) -> np.ndarray:
        if not self.spec.oracle_intent_guard or self.oracle_signal is None:
            return super()._formation_guard_action(obs, use_mode_priors=use_mode_priors)
        cfg = self.cfg
        own = np.asarray(obs["self_pos"], dtype=np.float64)
        target = np.asarray(obs["target_pos"], dtype=np.float64)
        mean_aoi = float(np.mean(obs["aoi"]))
        lead_time = float(np.clip(0.75 + 1.10 * mean_aoi, 0.65, 2.3))
        incoherent_manoeuvre = float(np.clip(
            self.maneuver_pressure_score
            * (1.0 - self.kinematic_coherence_score)
            * (1.0 - 0.85 * self.sensor_disagreement_score),
            0.0,
            1.0,
        ))
        delta_future = _interp_delta(self.oracle_signal.delta_traj, lead_time, cfg.dt)
        target_future = target + delta_future
        pred_vel_avg = delta_future / max(lead_time, cfg.dt)
        kinematic_feedforward = 0.0
        mode_priors_active = (
            use_mode_priors
            and self.method == "campe"
            and self.ablation != "no_mode_priors"
        )
        if mode_priors_active and self.last_obs is not None:
            kinematic_feedforward = self._kinematic_novelty(obs)
        rel = own - target
        angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
        order = np.argsort(angles)
        unwrapped = np.unwrap(angles[order])
        anchors = unwrapped - np.arange(cfg.n_auv) * ideal_gap(cfg.n_auv)
        anchor = float(np.median(anchors))
        desired_angles_sorted = anchor + np.arange(cfg.n_auv) * ideal_gap(cfg.n_auv)
        desired = np.zeros_like(own)
        desired[order] = target_future + cfg.desired_radius * np.stack(
            [np.cos(desired_angles_sorted), np.sin(desired_angles_sorted)], axis=1
        )
        slot_gain = (
            0.92
            + self.cfg.kinematic_slot_gain * kinematic_feedforward
            + 0.38 * incoherent_manoeuvre
        )
        command = pred_vel_avg[None, :] + slot_gain * (desired - own) - 0.20 * np.asarray(obs["auv_vel"])
        if mode_priors_active:
            command -= 0.38 * np.mean(self.residual_ensemble, axis=0)[None, :]
        pair = own[:, None, :] - own[None, :, :]
        dist = np.linalg.norm(pair + np.eye(cfg.n_auv)[:, :, None] * 1e6, axis=2)
        for i in range(cfg.n_auv):
            for j in np.where(dist[i] < cfg.safety_distance * 1.25)[0]:
                command[i] += 1.65 * (cfg.safety_distance * 1.25 - dist[i, j]) * pair[i, j] / max(dist[i, j], 1e-6)
        return _clip_norm_np(command, cfg.auv_max_speed)

    def _score_candidates(
        self,
        candidates: np.ndarray,
        obs: Dict[str, np.ndarray],
        info: Dict[str, float],
    ) -> Tuple[int, float, float]:
        if not self.spec.oracle_intent_score or self.oracle_signal is None:
            return super()._score_candidates(candidates, obs, info)
        cfg = self.cfg
        device = self.device
        cand = torch.as_tensor(candidates, dtype=torch.float32, device=device)
        own = torch.as_tensor(obs["self_pos"], dtype=torch.float32, device=device)
        vel = torch.as_tensor(obs["auv_vel"], dtype=torch.float32, device=device)
        target = torch.as_tensor(obs["target_pos"], dtype=torch.float32, device=device)
        delta_traj = torch.as_tensor(self.oracle_signal.delta_traj, dtype=torch.float32, device=device)
        use_ensemble = self.ablation != "no_ensemble" and self.method == "campe"
        if not use_ensemble:
            residuals = np.mean(self.residual_ensemble, axis=0, keepdims=True)
            effects = np.mean(self.effectiveness_ensemble, keepdims=True)
        else:
            residuals = np.concatenate([
                np.mean(self.residual_ensemble, axis=0, keepdims=True),
                self.residual_ensemble,
            ], axis=0)
            effects = np.concatenate([
                np.mean(self.effectiveness_ensemble, keepdims=True),
                self.effectiveness_ensemble,
            ], axis=0)
        residual = torch.as_tensor(residuals, dtype=torch.float32, device=device)[:, None, None, :]
        effect = torch.as_tensor(effects, dtype=torch.float32, device=device)[:, None, None, None]
        pred = own[None, None, :, :].expand(len(residuals), len(candidates), -1, -1).clone()
        pred_vel = vel[None, None, :, :].expand_as(pred).clone()
        radius_cost = torch.zeros((len(residuals), len(candidates)), device=device)
        gap_cost = torch.zeros_like(radius_cost)
        safety_cost = torch.zeros_like(radius_cost)
        horizon = max(1, int(cfg.prediction_horizon))
        for h in range(1, horizon + 1):
            pred_vel = 0.66 * pred_vel + 0.34 * effect * cand[None, :, :, :]
            pred = pred + cfg.dt * (pred_vel + residual)
            target_pred = target + delta_traj[min(h, len(delta_traj) - 1)]
            rel = pred - target_pred[None, None, None, :]
            radius = torch.linalg.norm(rel, dim=-1)
            radius_cost += torch.mean(torch.abs(radius - cfg.desired_radius), dim=-1) / cfg.desired_radius
            angles = torch.atan2(rel[..., 1], rel[..., 0])
            angles, _ = torch.sort(torch.remainder(angles, 2.0 * math.pi), dim=-1)
            gaps = torch.diff(torch.cat([angles, angles[..., :1] + 2.0 * math.pi], dim=-1), dim=-1)
            gap_cost += torch.amax(gaps, dim=-1) / ideal_gap(cfg.n_auv) - 1.0
            pair = pred[..., :, None, :] - pred[..., None, :, :]
            pdist = torch.linalg.norm(pair + torch.eye(cfg.n_auv, device=device)[None, None, :, :, None] * 1e6, dim=-1)
            min_dist = torch.amin(pdist, dim=(-1, -2))
            margin = cfg.collision_distance
            if self.ablation != "no_margin":
                margin += float(np.clip(cfg.safety_margin_fraction, 0.0, 1.0)) * (
                    cfg.safety_distance - cfg.collision_distance
                )
            safety_cost += torch.relu(margin - min_dist) / margin
        radius_cost /= horizon
        gap_cost /= horizon
        safety_cost /= horizon
        energy = torch.mean(torch.linalg.norm(cand, dim=-1) ** 2, dim=-1)[None, :] / cfg.auv_max_speed ** 2
        q = -(1.70 * radius_cost + 1.65 * torch.relu(gap_cost) + 3.0 * safety_cost + 0.10 * energy)
        if self.method == "campe" and self.ablation != "no_mode_priors":
            residual_mean = np.mean(self.residual_ensemble, axis=0)
            residual_norm = float(np.linalg.norm(residual_mean))
            residual_spread = float(np.mean(np.linalg.norm(
                self.residual_ensemble - residual_mean[None, :], axis=1
            )))
            effect_shift = abs(1.0 - float(np.mean(self.effectiveness_ensemble)))
            coherence = residual_norm / (residual_norm + residual_spread + 0.15)
            kinematic_gate = self._kinematic_novelty(obs)
            additive_gate = (
                float(np.clip((residual_norm - 0.30) / 0.80, 0.0, 1.0))
                * coherence
                * float(np.clip(1.0 - effect_shift / 0.40, 0.0, 1.0))
                * (1.0 - 0.22 * kinematic_gate)
                * float(np.clip(1.0 - info.get("risk", 0.5) / 1.15, 0.0, 1.0))
            )
            current_anchor = cand[1]
            anchor_deviation = torch.mean(
                torch.linalg.norm(cand - current_anchor[None, :, :], dim=-1) ** 2,
                dim=-1,
            )[None, :] / cfg.auv_max_speed ** 2
            q = q - 0.25 * additive_gate * anchor_deviation
            kinematic_mode_gate = kinematic_gate * (1.0 - 0.28 * additive_gate)
            guard_anchors = cand[5:8]
            guard_deviation = torch.amin(
                torch.mean(
                    torch.linalg.norm(
                        cand[:, None, :, :] - guard_anchors[None, :, :, :],
                        dim=-1,
                    ) ** 2,
                    dim=-1,
                ),
                dim=1,
            )[None, :] / cfg.auv_max_speed ** 2
            q = q - self.cfg.kinematic_candidate_prior_weight * kinematic_mode_gate * guard_deviation
            multiplicative_gate = (
                float(np.clip((effect_shift - 0.12) / 0.25, 0.0, 1.0))
                * (1.0 - 0.25 * kinematic_gate)
            )
            effect_anchor = cand[15]
            effect_deviation = torch.mean(
                torch.linalg.norm(cand - effect_anchor[None, :, :], dim=-1) ** 2,
                dim=-1,
            )[None, :] / cfg.auv_max_speed ** 2
            q = q - 0.55 * multiplicative_gate * effect_deviation
        if use_ensemble:
            nominal_q = q[0]
            ensemble_q = q[1:]
            q_mean = torch.mean(ensemble_q, dim=0)
            q_std = torch.std(ensemble_q, dim=0, unbiased=False)
        else:
            nominal_q = q[0]
            q_mean = nominal_q
            q_std = torch.zeros_like(q_mean)
        uncertainty_scale = (
            0.0
            if self.ablation == "no_uncertainty"
            else (self.cfg.uncertainty_scale if self.method == "campe" else 0.15)
        )
        excess_uncertainty = torch.relu(q_std - self.cfg.uncertainty_deadzone)
        conservative_q = nominal_q - uncertainty_scale * excess_uncertainty
        idx = int(torch.argmax(conservative_q).item())
        if self.ablation == "no_uncertainty":
            return idx, float(q_mean[idx].item()), 0.0
        return idx, float(conservative_q[idx].item()), float(q_std[idx].item())

    def act(self, obs: Dict[str, np.ndarray], info: Dict[str, float]) -> np.ndarray:
        action = super().act(obs, info)
        if self.spec.oracle_attrib_act and self.oracle_signal is not None:
            sig = self.oracle_signal
            comm_p = float(np.clip(
                0.65 * float(np.mean(obs["per"])) + 0.10 * float(np.mean(obs["aoi"])),
                0.0,
                1.0,
            ))
            if not sig.uav_phys_shifted:
                # Suppress spurious adaptation weight during pure communication/sensor degradation
                # while preserving the safe control action already computed above.
                if comm_p > 0.15 or self.sensor_disagreement_score > 0.15:
                    self.update_weight *= 0.15
                else:
                    self.update_weight *= 0.50
                self.learning_active = float(self.update_weight > 0.12)
            elif sig.recent_shift > 0.10:
                self.update_weight = float(min(0.95, self.update_weight * (1.0 + 0.50 * sig.recent_shift)))
                self.learning_active = float(self.update_weight > 0.12)
        return action

    def feedback(
        self,
        obs: Dict[str, np.ndarray],
        next_obs: Dict[str, np.ndarray],
        action: np.ndarray,
        next_info: Dict[str, float],
    ) -> None:
        if not (self.spec.oracle_current or self.spec.oracle_attrib_feedback):
            super().feedback(obs, next_obs, action, next_info)
            return

        t0 = time.perf_counter()
        cfg = self.cfg
        observed_velocity = (np.asarray(next_obs["self_pos"]) - np.asarray(obs["self_pos"])) / cfg.dt
        prior_velocity = np.asarray(obs["auv_vel"])
        predicted_body = 0.66 * prior_velocity + 0.34 * action
        residual_samples = observed_velocity - predicted_body
        robust_residual = np.median(residual_samples, axis=0)
        if self.method == "campe":
            robust_residual = _clip_norm_np(robust_residual[None, :], 1.60)[0]
        command_norm = np.linalg.norm(action, axis=1)
        valid = command_norm > 0.6
        if np.any(valid):
            projection = np.sum((observed_velocity[valid] - robust_residual) * action[valid], axis=1)
            denominator = command_norm[valid] ** 2 + 1e-5
            effect_observation = float(np.clip(np.median(projection / denominator), 0.35, 1.25))
        else:
            effect_observation = 1.0

        rates = np.array([0.035, 0.055, 0.080, 0.120, 0.180])
        if self.method == "source_only":
            rates *= 0.0
        elif self.method == "domain_randomization":
            rates *= 0.40
        elif self.method == "stdw":
            rates *= 0.55
        elif self.method == "direct_finetune":
            rates *= 1.45

        rate_mult, weight_mult = (
            self._compute_attrib_gate(next_obs)
            if self.spec.oracle_attrib_feedback
            else (1.0, 1.0)
        )
        self.last_gate_multiplier = rate_mult
        rates = np.clip(rates * rate_mult, 0.0, 0.95)

        # Keep exact 5-draw RNG consumption identical to AdaptiveController.feedback
        for i, rate in enumerate(rates):
            jitter = self.rng.normal(0.0, 0.015, 2)
            self.residual_ensemble[i] = (1.0 - rate) * self.residual_ensemble[i] + rate * (robust_residual + jitter)
            self.effectiveness_ensemble[i] = (1.0 - rate) * self.effectiveness_ensemble[i] + rate * effect_observation

        if self.spec.oracle_current and self.next_oracle_current is not None:
            self.residual_ensemble[:] = self.next_oracle_current[None, :]

        residual_norm = float(np.linalg.norm(np.mean(self.residual_ensemble, axis=0)))
        effect_shift = abs(1.0 - float(np.mean(self.effectiveness_ensemble)))
        comm_shift = 0.65 * float(np.mean(next_obs["per"])) + 0.10 * float(np.mean(next_obs["aoi"]))
        instant_model_drift = np.clip(0.72 * residual_norm + 0.95 * effect_shift, 0.0, 1.5)
        instant_drift = np.clip(instant_model_drift + comm_shift, 0.0, 1.5)
        drift_alpha = float(np.clip(2.0 / max(4, self.cfg.window), 0.035, 0.22))
        model_observation = (
            instant_drift
            if self.method == "campe" and self.ablation == "no_drift_separation"
            else instant_model_drift
        )
        self.model_drift_score = (
            (1.0 - drift_alpha) * self.model_drift_score + drift_alpha * float(model_observation)
        )
        self.drift_score = (1.0 - drift_alpha) * self.drift_score + drift_alpha * float(instant_drift)

        if self.last_prediction is not None:
            error = float(np.mean(np.linalg.norm(self.last_prediction - np.asarray(next_obs["self_pos"]), axis=1)))
            self.prediction_errors.append(error)
        if self.method in {"ctta", "campe", "direct_finetune"}:
            base_obs = (
                self.last_obs
                if self.method == "campe" and self.last_obs is not None
                else obs
            )
            base = self._backbone_action(base_obs)
            context = self._context(next_info, next_obs)
            pseudo_residual = np.mean(action - base, axis=0) / cfg.auv_max_speed
            weight = self.update_weight if self.method != "direct_finetune" else 0.80
            if self.method == "campe" and self.ablation != "no_mode_priors":
                fast_mode = self._fast_mode_score()
                weight *= 1.0 - (
                    self.cfg.mode_adapter_suppression
                    * (1.0 - fast_mode)
                    * self._kinematic_novelty(obs)
                )
            if (
                self.method == "campe"
                and self.ablation != "no_trust_region"
                and self.cfg.kinematic_trust_update_damping > 0.0
            ):
                weight *= 1.0 - float(np.clip(
                    self.cfg.kinematic_trust_update_damping * self._kinematic_novelty(obs),
                    0.0,
                    0.75,
                ))
            weight *= weight_mult
            old = self.adapter.copy()
            prediction = context @ self.adapter
            gradient = np.outer(context, prediction - pseudo_residual)
            if (
                self.method == "campe"
                and self.ablation != "no_kinematic_gate"
                and self.cfg.maneuver_gradient_ema_decay > 0.0
            ):
                decay = float(np.clip(self.cfg.maneuver_gradient_ema_decay, 0.0, 0.98))
                self.adapter_gradient_ema = decay * self.adapter_gradient_ema + (1.0 - decay) * gradient
                smoothing_gate = float(np.clip(
                    (self._kinematic_novelty(obs) - self.cfg.maneuver_gradient_ema_threshold)
                    / max(self.cfg.maneuver_gradient_ema_width, 0.03),
                    0.0,
                    1.0,
                ))
                gradient = (1.0 - smoothing_gate) * gradient + smoothing_gate * self.adapter_gradient_ema
            lr = 0.090 if self.method == "campe" else 0.085
            weighted_gradient: Optional[np.ndarray] = weight * gradient
            batch_steps = 1
            batch_size = max(1, int(self.cfg.kinematic_update_batch))
            if self.method == "campe" and self.ablation != "no_kinematic_gate" and batch_size > 1:
                novelty = self._kinematic_novelty(obs)
                batching_active = novelty >= self.cfg.kinematic_update_batch_threshold
                if batching_active or self.adapter_gradient_buffer_steps > 0:
                    self.adapter_gradient_buffer += weighted_gradient
                    self.adapter_gradient_buffer_steps += 1
                    flush = (
                        self.adapter_gradient_buffer_steps >= batch_size
                        or not batching_active
                        or self.step_id >= self.cfg.max_steps - 2
                    )
                    if flush:
                        weighted_gradient = self.adapter_gradient_buffer.copy()
                        batch_steps = self.adapter_gradient_buffer_steps
                        self.adapter_gradient_buffer.fill(0.0)
                        self.adapter_gradient_buffer_steps = 0
                    else:
                        weighted_gradient = None
            if weighted_gradient is not None:
                self.adapter -= lr * weighted_gradient
            if self.method == "campe" and self.ablation != "no_old_anchor":
                below_anchor = float(np.clip(
                    (self.cfg.anchor_threshold - self.model_drift_score)
                    / max(self.cfg.anchor_threshold, 0.05),
                    0.0,
                    1.0,
                ))
                self.adapter -= (0.002 + 0.007 * below_anchor) * (self.adapter - self.anchor_adapter)
            if self.method == "campe" and self.ablation != "no_trust_region":
                delta = self.adapter - old
                norm = np.linalg.norm(delta)
                trust_radius = (
                    max(1e-4, self.cfg.adapter_trust_radius)
                    * max(1, batch_steps)
                    * (1.0 + self.cfg.kinematic_adapter_trust_gain * self._kinematic_novelty(obs))
                )
                if norm > trust_radius:
                    self.adapter = old + delta * (trust_radius / norm)
            threshold = max(self.cfg.anchor_threshold, 0.05)
            if (
                self.method == "campe"
                and self.ablation != "no_old_anchor"
                and self.model_drift_score < threshold
                and next_info.get("risk", 1.0) < 0.55
                and self._kinematic_novelty(next_obs) < 0.38
            ):
                stability_gate = float(np.clip(1.0 - self.model_drift_score / threshold, 0.0, 1.0))
                anchor_rate = 0.006 + 0.034 * stability_gate
                self.anchor_adapter = (1.0 - anchor_rate) * self.anchor_adapter + anchor_rate * self.adapter
            self.update_norms.append(float(np.linalg.norm(self.adapter - old)))
        else:
            self.update_norms.append(0.0)
        if self.last_predicted_score:
            realized_q = -(
                1.45 * next_info["radius_error"] / cfg.desired_radius
                + 1.30 * max(0.0, next_info["max_gap"] / ideal_gap(cfg.n_auv) - 1.0)
            )
            self.overestimation.append(max(0.0, self.last_predicted_score - realized_q))
        self.drift_history.append(self.drift_score)
        self.model_drift_history.append(self.model_drift_score)
        self.weight_history.append(self.update_weight)
        self.step_id += 1
        self.adaptation_times.append(time.perf_counter() - t0)


def run_oracle_episode(
    root: Path,
    cfg: SimConfig,
    channel: str,
    scenario: str,
    seed: int,
    *,
    planner: str = "full_mpc",
    backbone: str = "td3",
    strength: float = 1.0,
    device: Optional[str] = None,
    aerial_config: Optional[LegacyAerialConfig] = None,
) -> Dict[str, Any]:
    """Run one matched episode under a single per-channel Oracle configuration."""
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel: {channel}")
    spec = CHANNELS[channel]
    settings = aerial_config or LegacyAerialConfig()
    env = OracleDiagnosisEnv(cfg, aerial_config=settings, seed=seed, oracle_state=spec.oracle_state)
    obs = env.reset()
    info = _initial_info(env)
    controller = OracleDiagnosisController(
        cfg=cfg,
        method="campe",
        checkpoint=checkpoint_path(root, backbone, cfg.n_auv),
        spec=spec,
        seed=seed,
        ablation="full",
        device=device,
    )
    tracker = OracleAttributionTracker(cfg.dt)
    horizon = max(1, int(cfg.prediction_horizon))

    target_pos_errors: List[float] = []
    current_est_errors: List[float] = []
    learning_active_steps: List[float] = []
    unchanged_learning_steps: List[float] = []
    pred_h6_targets: List[np.ndarray] = []
    gate_multipliers: List[float] = []

    wall_start = time.perf_counter()
    while env.step_id < cfg.max_steps:
        step_idx = env.step_id
        domain = _domain_for(scenario, step_idx, cfg.max_steps, strength)
        true_mean_current = np.mean(env._current(domain), axis=0)
        ambient = np.array([domain.current_x, domain.current_y], dtype=np.float64) * 0.25
        true_target_vel = env.target_vel + ambient
        uav_phys_shifted, uav_target_maneuver, recent_shift = tracker.update(domain, step_idx)
        phys_unchanged = is_physically_unchanged(domain)

        if spec.oracle_intent_score or spec.oracle_intent_guard:
            _, delta_traj = predict_oracle_target_trajectory(env, scenario, strength, horizon)
        else:
            delta_traj = np.zeros((horizon + 1, 2), dtype=np.float64)

        signal = OracleSignal(
            true_target_pos=env.target_pos.copy(),
            true_target_vel=true_target_vel.copy(),
            delta_traj=delta_traj,
            true_mean_current=true_mean_current.copy(),
            uav_phys_shifted=uav_phys_shifted,
            uav_target_maneuver=uav_target_maneuver,
            recent_shift=recent_shift,
            phys_unchanged=phys_unchanged,
        )
        controller.set_oracle_signal(signal)

        # Log sensing/model errors right before acting.
        obs_target_pos = np.asarray(obs["target_pos"], dtype=np.float64)
        obs_target_vel = np.asarray(obs["target_vel"], dtype=np.float64)
        target_pos_errors.append(float(np.linalg.norm(obs_target_pos - env.target_pos)))
        current_est_errors.append(float(np.linalg.norm(np.mean(controller.residual_ensemble, axis=0) - true_mean_current)))
        if spec.oracle_intent_score:
            pred_h6_targets.append((obs_target_pos + delta_traj[horizon]).copy())
        else:
            pred_h6_targets.append((obs_target_pos + horizon * cfg.dt * obs_target_vel).copy())

        action = controller.act(obs, info)
        learning_active_steps.append(float(controller.learning_active > 0.5))
        if phys_unchanged:
            unchanged_learning_steps.append(float(controller.learning_active > 0.5))

        next_obs, _, done, next_info = env.step(
            action,
            domain,
            planner=planner,
            drift=controller.drift_score,
            learning_active=controller.learning_active,
        )

        if spec.oracle_current:
            next_dom = _domain_for(scenario, min(env.step_id, cfg.max_steps - 1), cfg.max_steps, strength)
            controller.next_oracle_current = np.mean(env._current(next_dom), axis=0)

        controller.feedback(obs, next_obs, action, next_info)
        gate_multipliers.append(controller.last_gate_multiplier)
        obs, info = next_obs, next_info
        if done:
            break

    # Realized h=horizon target prediction error against actual target trajectory.
    actual_targets = np.asarray(env.target_history, dtype=np.float64)  # length steps + 1
    pred_h6_errors = []
    for t, pred_xy in enumerate(pred_h6_targets):
        if t + horizon < len(actual_targets):
            pred_h6_errors.append(float(np.linalg.norm(pred_xy - actual_targets[t + horizon])))

    metrics: Dict[str, Any] = {}
    metrics.update(env.summary())
    metrics.update(_capture_profiles(env, scenario))
    metrics.update(controller.summary())
    metrics.update(env.aerial_summary())
    metrics.update({
        "channel": channel,
        "scenario": scenario,
        "scenario_group": "structured" if scenario in STRUCTURED_SCENARIOS else "ood",
        "seed": int(seed),
        "method": "campe",
        "planner": planner,
        "backbone": backbone,
        "n_auv": int(cfg.n_auv),
        "strength": float(strength),
        "recovery_time": _recovery_time(env.score_history, scenario, cfg.dt),
        "wall_time": time.perf_counter() - wall_start,
        "target_pos_rmse": float(np.mean(target_pos_errors)) if target_pos_errors else 0.0,
        "current_est_rmse": float(np.mean(current_est_errors)) if current_est_errors else 0.0,
        "pred_target_rmse_h6": float(np.mean(pred_h6_errors)) if pred_h6_errors else float("nan"),
        "learning_active_rate": float(np.mean(learning_active_steps)) if learning_active_steps else 0.0,
        "false_update_rate": float(np.mean(unchanged_learning_steps)) if unchanged_learning_steps else float("nan"),
        "unchanged_steps": int(len(unchanged_learning_steps)),
        "mean_gate_multiplier": float(np.mean(gate_multipliers)) if gate_multipliers else 1.0,
        "device": str(controller.device),
    })
    return metrics


def paired_seed_means(method: pd.DataFrame, reference: pd.DataFrame, metrics: Sequence[str],
                      conditions: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Average only the episode conditions observed for both methods within each seed."""
    keys = ["seed", *conditions]
    left = method.set_index(keys, verify_integrity=True)[list(metrics)]
    right = reference.set_index(keys, verify_integrity=True)[list(metrics)]
    left, right = left.align(right, join="inner", axis=0)
    valid = left.notna() & right.notna()
    return left.where(valid).groupby(level="seed").mean(), right.where(valid).groupby(level="seed").mean()


def paired_t_summary(diffs: np.ndarray) -> Dict[str, float]:
    values = np.asarray(diffs, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = int(len(values))
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    mean = float(np.mean(values))
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci_low": mean, "ci_high": mean, "p_value": float("nan")}
    std = float(np.std(values, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    if se <= 1e-15:
        p_val = 1.0 if abs(mean) <= 1e-15 else 0.0
    else:
        p_val = float(2.0 * stats.t.sf(abs(mean) / se, df=n - 1))
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci_low": mean - t_crit * se,
        "ci_high": mean + t_crit * se,
        "p_value": p_val,
    }


def build_diagnosis_report(df: pd.DataFrame, output_dir: Path) -> Dict[str, Any]:
    """Compute paired seed-level statistics, tables, figures, and Chinese report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    present_channels = [c for c in CHANNEL_ORDER if c in set(df["channel"])]
    present_scenarios = [s for s in ALL_DIAG_SCENARIOS if s in set(df["scenario"])]
    key_metrics = [
        "formation_score",
        "capture_success_medium",
        "capture_success_strict",
        "final_performance",
        "radius_error",
        "max_angle_gap",
        "recovery_time",
        "auv_energy",
        "false_update_rate",
        "target_pos_rmse",
        "current_est_rmse",
        "pred_target_rmse_h6",
    ]

    # 1. Main summary table across all scenarios / structured / OOD.
    group_defs = [
        ("all_14", present_scenarios),
        ("structured_4", [s for s in STRUCTURED_SCENARIOS if s in present_scenarios]),
        ("ood_10", [s for s in OOD_DIAG_SCENARIOS if s in present_scenarios]),
    ]
    main_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    base_df = df[df["channel"] == "baseline"]

    for group_name, sc_list in group_defs:
        if not sc_list:
            continue
        sub = df[df["scenario"].isin(sc_list)]
        base_sub = base_df[base_df["scenario"].isin(sc_list)]
        base_seed = base_sub.groupby("seed")[key_metrics].mean()

        for ch in present_channels:
            ch_sub = sub[sub["channel"] == ch]
            ch_seed = ch_sub.groupby("seed")[key_metrics].mean()
            row: Dict[str, Any] = {"scope": group_name, "channel": ch, "n_seeds": int(len(ch_seed))}
            for m in key_metrics:
                vals = ch_seed[m].dropna().to_numpy(dtype=np.float64)
                row[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            main_rows.append(row)

            if ch == "baseline":
                continue
            common_seeds = ch_seed.index.intersection(base_seed.index)
            for m in key_metrics:
                diffs = (ch_seed.loc[common_seeds, m] - base_seed.loc[common_seeds, m]).to_numpy(dtype=np.float64)
                st = paired_t_summary(diffs)
                paired_rows.append({
                    "scope": group_name,
                    "channel": ch,
                    "metric": m,
                    "baseline_mean": float(base_seed.loc[common_seeds, m].mean()),
                    "channel_mean": float(ch_seed.loc[common_seeds, m].mean()),
                    "delta_mean": st["mean"],
                    "delta_ci_low": st["ci_low"],
                    "delta_ci_high": st["ci_high"],
                    "p_value": st["p_value"],
                    "n_seeds": st["n"],
                })

    main_table = pd.DataFrame(main_rows)
    paired_table = pd.DataFrame(paired_rows)
    main_table.to_csv(output_dir / "main_table.csv", index=False)
    paired_table.to_csv(output_dir / "paired_differences.csv", index=False)

    # 2. Per-scenario paired deltas for formation_score, capture_success_medium, radius_error, false_update_rate.
    per_sc_rows: List[Dict[str, Any]] = []
    for sc in present_scenarios:
        base_sc = df[(df["scenario"] == sc) & (df["channel"] == "baseline")].set_index("seed")
        for ch in present_channels:
            ch_sc = df[(df["scenario"] == sc) & (df["channel"] == ch)].set_index("seed")
            common = ch_sc.index.intersection(base_sc.index)
            entry: Dict[str, Any] = {
                "scenario": sc,
                "scenario_group": "structured" if sc in STRUCTURED_SCENARIOS else "ood",
                "channel": ch,
                "n_seeds": int(len(common)),
            }
            for m in ("formation_score", "capture_success_medium", "radius_error", "recovery_time", "false_update_rate"):
                entry[f"{m}_mean"] = float(ch_sc.loc[common, m].mean())
                if ch != "baseline":
                    st = paired_t_summary((ch_sc.loc[common, m] - base_sc.loc[common, m]).to_numpy(dtype=np.float64))
                    entry[f"delta_{m}"] = st["mean"]
                    entry[f"delta_{m}_ci_low"] = st["ci_low"]
                    entry[f"delta_{m}_ci_high"] = st["ci_high"]
                else:
                    entry[f"delta_{m}"] = 0.0
                    entry[f"delta_{m}_ci_low"] = 0.0
                    entry[f"delta_{m}_ci_high"] = 0.0
            per_sc_rows.append(entry)

    per_scenario_df = pd.DataFrame(per_sc_rows)
    per_scenario_df.to_csv(output_dir / "per_scenario_deltas.csv", index=False)

    # 3. Figures (PNG): channel headroom bars + per-scenario heatmap.
    _plot_diagnosis_figures(paired_table, per_scenario_df, present_channels, present_scenarios, output_dir)

    # 4. Chinese markdown report.
    _write_chinese_report(df, main_table, paired_table, per_scenario_df, present_channels, present_scenarios, output_dir)

    # Compact machine-readable summary for quick inspection.
    summary: Dict[str, Any] = {
        "episodes": int(len(df)),
        "seeds": sorted(int(s) for s in df["seed"].unique()),
        "scenarios": present_scenarios,
        "channels": present_channels,
        "ood_10_score_deltas": {},
        "ood_10_success_deltas": {},
        "all_14_score_deltas": {},
    }
    for _, r in paired_table[paired_table["metric"] == "formation_score"].iterrows():
        key = "ood_10_score_deltas" if r["scope"] == "ood_10" else ("all_14_score_deltas" if r["scope"] == "all_14" else None)
        if key is not None:
            summary[key][r["channel"]] = {
                "mean": float(r["delta_mean"]),
                "ci_low": float(r["delta_ci_low"]),
                "ci_high": float(r["delta_ci_high"]),
            }
    for _, r in paired_table[(paired_table["scope"] == "ood_10") & (paired_table["metric"] == "capture_success_medium")].iterrows():
        summary["ood_10_success_deltas"][r["channel"]] = {
            "mean": float(r["delta_mean"]),
            "ci_low": float(r["delta_ci_low"]),
            "ci_high": float(r["delta_ci_high"]),
        }
    return summary


def _plot_diagnosis_figures(
    paired_table: pd.DataFrame,
    per_scenario_df: pd.DataFrame,
    channels: Sequence[str],
    scenarios: Sequence[str],
    output_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    non_base = [c for c in channels if c != "baseline"]
    if not non_base:
        return

    # Figure 1: OOD-10 & All-14 paired deltas with 95% CI.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    specs = [
        ("formation_score", "Δ Formation Score (OOD-10)", "ood_10"),
        ("capture_success_medium", "Δ Capture Success (OOD-10, pp)", "ood_10"),
        ("radius_error", "Δ Radial Error (OOD-10, m)", "ood_10"),
    ]
    x = np.arange(len(non_base))
    for ax, (metric, title, scope) in zip(axes, specs):
        sub = paired_table[(paired_table["scope"] == scope) & (paired_table["metric"] == metric)].set_index("channel")
        scale = 100.0 if metric == "capture_success_medium" else 1.0
        means = [float(sub.loc[c, "delta_mean"]) * scale if c in sub.index else 0.0 for c in non_base]
        lows = [float(sub.loc[c, "delta_mean"] - sub.loc[c, "delta_ci_low"]) * scale if c in sub.index else 0.0 for c in non_base]
        highs = [float(sub.loc[c, "delta_ci_high"] - sub.loc[c, "delta_mean"]) * scale if c in sub.index else 0.0 for c in non_base]
        colors = ["#2b6cb0" if (m >= 0 if metric != "radius_error" else m <= 0) else "#c53030" for m in means]
        ax.bar(x, means, yerr=[lows, highs], capsize=4, color=colors, alpha=0.88)
        ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(non_base, rotation=32, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(output_dir / "channel_headroom_bars.png", dpi=170)
    plt.close(fig)

    # Figure 2: Scenario x Channel heatmap of delta formation_score & delta capture_success_medium.
    pivot_score = per_scenario_df[per_scenario_df["channel"] != "baseline"].pivot(
        index="scenario", columns="channel", values="delta_formation_score"
    ).reindex(index=scenarios, columns=non_base)
    pivot_succ = per_scenario_df[per_scenario_df["channel"] != "baseline"].pivot(
        index="scenario", columns="channel", values="delta_capture_success_medium"
    ).reindex(index=scenarios, columns=non_base) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), constrained_layout=True)
    for ax, mat, title, vmax, fmt in (
        (axes[0], pivot_score.to_numpy(dtype=np.float64), "Δ Formation Score (Channel − Baseline)", 0.12, "{:+.3f}"),
        (axes[1], pivot_succ.to_numpy(dtype=np.float64), "Δ Capture Success Medium (pp)", 50.0, "{:+.0f}"),
    ):
        im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(non_base)))
        ax.set_xticklabels(non_base, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(scenarios)))
        ax.set_yticklabels(scenarios, fontsize=9)
        ax.set_title(title, fontsize=11)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isfinite(val):
                    text_color = "white" if abs(val) > 0.60 * vmax else "black"
                    ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=7.5, color=text_color)
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.savefig(output_dir / "scenario_channel_heatmap.png", dpi=170)
    plt.close(fig)


def _fmt_ci(mean: float, low: float, high: float, digits: int = 4, scale: float = 1.0) -> str:
    if not (math.isfinite(mean) and math.isfinite(low) and math.isfinite(high)):
        return "N/A"
    return f"{mean * scale:+.{digits}f} [{low * scale:+.{digits}f}, {high * scale:+.{digits}f}]"


def _write_chinese_report(
    df: pd.DataFrame,
    main_table: pd.DataFrame,
    paired_table: pd.DataFrame,
    per_scenario_df: pd.DataFrame,
    channels: Sequence[str],
    scenarios: Sequence[str],
    output_dir: Path,
) -> None:
    seeds = sorted(int(s) for s in df["seed"].unique())
    lines: List[str] = [
        "# 分通道 Oracle 上限诊断报告（开发种子）",
        "",
        f"- 场景数：{len(scenarios)}（原论文 4 结构化 + 10 OOD，未人为加大难度）",
        f"- 开发种子：{seeds[0]}–{seeds[-1]}（共 {len(seeds)} 个配对种子；未使用测试种子 0–29）",
        f"- 通道数：{len(channels)}（总计 {len(df)} 回合，基线为 `legacy_uav` CAMPE + Full MPC + TD3）",
        "",
        "## 1. 总体与 OOD-10 通道上限（按种子配对，95% Student-t CI）",
        "",
    ]

    for scope, title in (("ood_10", "### 1.1 OOD-10 场景（主要提升空间）"), ("all_14", "### 1.2 全部 14 场景（4 结构化 + 10 OOD）"), ("structured_4", "### 1.3 结构化 4 场景")):
        sub_main = main_table[main_table["scope"] == scope].set_index("channel")
        sub_pair = paired_table[paired_table["scope"] == scope]
        if sub_main.empty:
            continue
        lines.append(title)
        lines.append("")
        lines.append("| 通道 | 任务分数 | Δ任务分数 (95% CI) | 中等成功率 | Δ成功率 pp (95% CI) | 径向误差 (m) | Δ径向误差 (m) | 误更新率 |")
        lines.append("|---|---:|---|---:|---|---:|---|---:|")
        for ch in channels:
            if ch not in sub_main.index:
                continue
            r = sub_main.loc[ch]
            if ch == "baseline":
                d_score = "—"
                d_succ = "—"
                d_rad = "—"
            else:
                ps = sub_pair[(sub_pair["channel"] == ch) & (sub_pair["metric"] == "formation_score")].iloc[0]
                pc = sub_pair[(sub_pair["channel"] == ch) & (sub_pair["metric"] == "capture_success_medium")].iloc[0]
                pr = sub_pair[(sub_pair["channel"] == ch) & (sub_pair["metric"] == "radius_error")].iloc[0]
                d_score = _fmt_ci(ps["delta_mean"], ps["delta_ci_low"], ps["delta_ci_high"], 4, 1.0)
                d_succ = _fmt_ci(pc["delta_mean"], pc["delta_ci_low"], pc["delta_ci_high"], 1, 100.0)
                d_rad = _fmt_ci(pr["delta_mean"], pr["delta_ci_low"], pr["delta_ci_high"], 3, 1.0)
            fur = r["false_update_rate_mean"]
            fur_s = f"{fur * 100:.1f}%" if math.isfinite(fur) else "N/A"
            lines.append(
                f"| `{ch}` | {r['formation_score_mean']:.4f} | {d_score} | "
                f"{r['capture_success_medium_mean'] * 100:.1f}% | {d_succ} | "
                f"{r['radius_error_mean']:.3f} | {d_rad} | {fur_s} |"
            )
        lines.append("")

    # Section 2: Per-scenario formation_score deltas
    non_base = [c for c in channels if c != "baseline"]
    lines.append("## 2. 分场景任务分数增量（Channel − Baseline）")
    lines.append("")
    header = "| 场景 | Baseline 分数 | Baseline 成功率 | " + " | ".join(f"`{c}`" for c in non_base) + " |"
    sep = "|---|---:|---:|" + "---:|" * len(non_base)
    lines.extend([header, sep])
    for sc in scenarios:
        sc_df = per_scenario_df[per_scenario_df["scenario"] == sc].set_index("channel")
        if "baseline" not in sc_df.index:
            continue
        b_score = sc_df.loc["baseline", "formation_score_mean"]
        b_succ = sc_df.loc["baseline", "capture_success_medium_mean"] * 100.0
        cells = []
        for c in non_base:
            if c in sc_df.index:
                val = sc_df.loc[c, "delta_formation_score"]
                ci_l = sc_df.loc[c, "delta_formation_score_ci_low"]
                ci_h = sc_df.loc[c, "delta_formation_score_ci_high"]
                sig = "*" if (ci_l > 0 or ci_h < 0) else ""
                cells.append(f"{val:+.4f}{sig}")
            else:
                cells.append("—")
        lines.append(f"| `{sc}` | {b_score:.4f} | {b_succ:.0f}% | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("> 注：带 `*` 表示该场景内配对 95% CI 不跨零（仅作诊断参考，非主假设检验）。")
    lines.append("")

    # Section 3: Per-scenario capture success deltas
    lines.append("## 3. 分场景中等捕获成功率增量（百分点，Channel − Baseline）")
    lines.append("")
    header2 = "| 场景 | Baseline | " + " | ".join(f"`{c}`" for c in non_base) + " |"
    sep2 = "|---|---:|" + "---:|" * len(non_base)
    lines.extend([header2, sep2])
    for sc in scenarios:
        sc_df = per_scenario_df[per_scenario_df["scenario"] == sc].set_index("channel")
        if "baseline" not in sc_df.index:
            continue
        b_succ = sc_df.loc["baseline", "capture_success_medium_mean"] * 100.0
        cells = []
        for c in non_base:
            if c in sc_df.index:
                val = sc_df.loc[c, "delta_capture_success_medium"] * 100.0
                cells.append(f"{val:+.1f}")
            else:
                cells.append("—")
        lines.append(f"| `{sc}` | {b_succ:.0f}% | " + " | ".join(cells) + " |")
    lines.append("")

    # Section 4: Sensing / Model-layer verification
    sub_all = main_table[main_table["scope"] == "all_14"].set_index("channel")
    lines.append("## 4. 感知与模型误差核验（全部 14 场景均值）")
    lines.append("")
    lines.append("| 通道 | 目标位置 RMSE (m) | 3s 目标预测 RMSE (m) | 流速估计 RMSE (m/s) | 误更新率 |")
    lines.append("|---|---:|---:|---:|---:|")
    for ch in channels:
        if ch not in sub_all.index:
            continue
        r = sub_all.loc[ch]
        fur = r["false_update_rate_mean"]
        fur_s = f"{fur * 100:.1f}%" if math.isfinite(fur) else "N/A"
        lines.append(
            f"| `{ch}` | {r['target_pos_rmse_mean']:.3f} | "
            f"{r['pred_target_rmse_h6_mean']:.3f} | "
            f"{r['current_est_rmse_mean']:.3f} | {fur_s} |"
        )
    lines.append("")
    lines.append("## 5. 图像产物")
    lines.append("")
    lines.append("- [各通道 OOD-10 上限柱状图](channel_headroom_bars.png)")
    lines.append("- [14 场景 × 通道热图](scenario_channel_heatmap.png)")
    lines.append("")

    (output_dir / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
