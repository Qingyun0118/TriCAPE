"""Causal cross-domain estimators for UAV-USV-AUV closed-loop collaboration (v2).

All estimators operate strictly on arrived RF/acoustic measurements and cached
AUV states. Ground-truth target states, domain parameters, and scenario labels
never enter this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import SimConfig


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.zeros(2, dtype=np.float64)
    return v / n


def _clip_vec(v: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= limit or n < 1e-12:
        return v.copy()
    return v * (limit / n)


def _escape_geometry_features(
    target_pos: np.ndarray,
    auv_pos: np.ndarray,
    arena_size: float,
    desired_radius: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Universal encirclement-evasion geometric features (no simulator constants)."""
    rel = auv_pos - target_pos[None, :]
    angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gaps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2.0 * math.pi])
    k = int(np.argmax(gaps))
    gap_dir = float(sorted_angles[k] + 0.5 * gaps[k])
    u_gap = np.array([math.cos(gap_dir), math.sin(gap_dir)], dtype=np.float64)
    u_away = _unit_vec(target_pos - np.mean(auv_pos, axis=0))

    margin = desired_radius + 18.0
    wall = np.zeros(2, dtype=np.float64)
    wall += np.where(target_pos < margin, (margin - target_pos) / max(margin, 1.0), 0.0)
    wall -= np.where(
        target_pos > arena_size - margin,
        (target_pos - (arena_size - margin)) / max(margin, 1.0),
        0.0,
    )
    return u_gap, u_away, wall


@dataclass
class CausalEvidence:
    """Fused cross-domain evidence packet delivered from USV to CAMPE."""

    time_s: float
    target_pos: np.ndarray
    target_vel: np.ndarray
    target_cov: np.ndarray
    delta_traj: np.ndarray          # (H+1, 2) predicted pure displacement from target_pos
    intent_confidence: float        # [0, 1] online skill of intent predictor vs CV
    intent_trace_cov: float         # scalar trace of RLS parameter covariance
    intent_innovation: float        # recent velocity innovation norm (m/s)
    current_est: np.ndarray         # (2,) estimated deep current at AUV centroid
    current_cov_trace: float        # tr(P_c)
    current_trust: float            # [0, 1] surface-to-deep consistency health
    current_freshness: float        # [0, 1] recency of UAV current sample
    uav_maneuver_conf: float        # [0, 1] UAV-verified target maneuvering
    uav_phys_shift: float           # [0, 1] UAV-verified physical shift (current or target)
    uav_recent_shift: float         # [0, 1] recency of UAV-verified physical shift
    uav_calm_conf: float            # [0, 1] UAV-verified physical calm (no current/target shift)
    acoustic_bias_norm: float       # statistically gated acoustic bias norm (m)
    uav_target_age: float           # seconds since last UAV target detection
    uav_obs_age: float              # seconds since last UAV RF packet


class TargetIntentEstimator:
    """Causal delayed-measurement intent-aided Kalman tracker + RLS intent model.

    v2 upgrades:
      - Statistically gated (deadzone-shrunk) acoustic bias estimator so zero-mean
        camera/acoustic noise never injects fake bias into clean acoustic updates.
      - 2-step (1.0 s) position-displacement RLS updates to avoid CV-KF lag.
      - Intent-aided KF prediction step so missed UAV detections & acoustic outages
        propagate along the learned pursuit-evasion dynamics.
    """

    def __init__(self, cfg: SimConfig, initial_pos: np.ndarray, initial_vel: np.ndarray):
        self.cfg = cfg
        self.dt = float(cfg.dt)
        self.horizon = max(1, int(cfg.prediction_horizon))

        # 4-state Kalman filter: [x, y, vx, vy]
        self.x = np.array([
            float(initial_pos[0]),
            float(initial_pos[1]),
            float(initial_vel[0]),
            float(initial_vel[1]),
        ], dtype=np.float64)
        self.P = np.diag([0.8, 0.8, 0.35, 0.35]).astype(np.float64)
        self.current_time = 0.0
        self.smoothed_vel = np.asarray(initial_vel, dtype=np.float64).copy()

        # Replay buffer of post-update (time_s, state_x, cov_P) snapshots for causal delayed updates.
        self._init_x = self.x.copy()
        self._init_P = self.P.copy()
        self._state_history: List[Tuple[float, np.ndarray, np.ndarray]] = [
            (0.0, self.x.copy(), self.P.copy())
        ]
        self._meas_history: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
        # Position snapshots for 1.0 s displacement RLS regression: (time_s, pos, vel, auv_pos)
        self._pos_ring: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

        # Source health & statistically gated acoustic bias estimator.
        self._bias_raw = np.zeros(2, dtype=np.float64)
        self._bias_samples = 0
        self.acoustic_bias = np.zeros(2, dtype=np.float64)
        self.acoustic_health = 0.92
        self.last_uav_detect_time = -1e6
        self.last_uav_obs_time = -1e6
        self.last_uav_target_z: Optional[np.ndarray] = None
        self.last_uav_target_time: float = -1e6

        # Online velocity-transition intent model (regularized RLS):
        #   v_{t+1} ≈ w_v * v_t + w_gap * u_gap + w_away * u_away + w_wall * wall + b_drift
        self.theta_prior = np.array([0.80, 0.22, 0.08, 0.28, 0.0, 0.0], dtype=np.float64)
        self.theta = self.theta_prior.copy()
        self.P_rls = np.diag([0.15, 0.45, 0.28, 0.25, 0.12, 0.12]).astype(np.float64)
        self.rls_lambda = 0.955
        self.rls_updates = 0

        self._vel_prev = np.asarray(initial_vel, dtype=np.float64).copy()
        self._residual_ema = np.zeros(2, dtype=np.float64)
        self._speed_cap_ema = max(1.15, float(np.linalg.norm(initial_vel)))
        self.intent_innovation_ema = 0.0
        self.turn_rate_ema = 0.0

        # Online 2-step (1.0 s) skill comparison: RLS intent vs constant velocity.
        self._pending_evals: List[Tuple[float, np.ndarray, np.ndarray]] = []
        self.mse_cv_ema = 0.40
        self.mse_rls_ema = 0.40
        self.intent_confidence = 0.0

        # Latest cached AUV positions used for intent-aided prediction.
        self._last_auv_pos: Optional[np.ndarray] = None

    def _F(self, dt: float) -> np.ndarray:
        return np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def _Q(self, dt: float, accel_var: float) -> np.ndarray:
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        return np.array([
            [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
            [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
            [0.5 * dt3, 0.0, dt2, 0.0],
            [0.0, 0.5 * dt3, 0.0, dt2],
        ], dtype=np.float64) * accel_var

    def _design_matrix(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        auv_pos: np.ndarray,
    ) -> np.ndarray:
        u_gap, u_away, wall = _escape_geometry_features(
            pos, auv_pos, self.cfg.arena_size, self.cfg.desired_radius
        )
        Phi = np.zeros((2, 6), dtype=np.float64)
        Phi[:, 0] = vel
        Phi[:, 1] = u_gap
        Phi[:, 2] = u_away
        Phi[:, 3] = wall
        Phi[0, 4] = 1.0
        Phi[1, 5] = 1.0
        return Phi

    def _predict_kf(self, x: np.ndarray, P: np.ndarray, dt: float, accel_var: float) -> Tuple[np.ndarray, np.ndarray]:
        if dt <= 1e-9:
            return x.copy(), P.copy()
        F = self._F(dt)
        x_next = F @ x
        # Intent-aided velocity prediction when RLS model is confident and AUV ring is known.
        if self._last_auv_pos is not None and self.intent_confidence > 0.15:
            Phi = self._design_matrix(x[0:2], x[2:4], self._last_auv_pos)
            v_intent = _clip_vec(Phi @ self.theta, self.cfg.target_max_speed + 0.6)
            blend = 0.45 * self.intent_confidence * min(1.0, dt / max(self.dt, 1e-6))
            v_mid = (1.0 - blend) * x[2:4] + blend * v_intent
            x_next[0:2] = x[0:2] + dt * v_mid
            x_next[2:4] = v_mid
        x_next[0:2] = np.clip(x_next[0:2], 0.0, self.cfg.arena_size)
        x_next[2:4] = _clip_vec(x_next[2:4], self.cfg.target_max_speed + 0.8)
        P_next = F @ P @ F.T + self._Q(dt, accel_var)
        P_next = 0.5 * (P_next + P_next.T)
        return x_next, P_next

    def _update_kf(
        self,
        x: np.ndarray,
        P: np.ndarray,
        z: np.ndarray,
        R: np.ndarray,
        gate: float,
    ) -> Tuple[np.ndarray, np.ndarray, float, bool]:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        nu = z - x[0:2]
        S = P[0:2, 0:2] + R
        S = 0.5 * (S + S.T) + np.eye(2) * 1e-6
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
        nis = float(nu @ S_inv @ nu)
        if nis > gate:
            return x, P, nis, False
        K = P @ H.T @ S_inv
        x_new = x + K @ nu
        x_new[0:2] = np.clip(x_new[0:2], 0.0, self.cfg.arena_size)
        x_new[2:4] = _clip_vec(x_new[2:4], self.cfg.target_max_speed + 0.8)
        I_KH = np.eye(4) - K @ H
        P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)
        for d in range(4):
            P_new[d, d] = max(P_new[d, d], 1e-4)
        return x_new, P_new, nis, True

    def _effective_acoustic_bias(self) -> np.ndarray:
        """Deadzone-shrunk acoustic bias: zero unless persistent bias > 1.15 m."""
        if self._bias_samples < 4:
            return np.zeros(2, dtype=np.float64)
        raw_norm = float(np.linalg.norm(self._bias_raw))
        if raw_norm <= 1.15:
            return np.zeros(2, dtype=np.float64)
        # Soft-threshold shrinkage removes noise bias while preserving true sensor_anomaly bias.
        shrink = float(np.clip((raw_norm - 1.15) / 0.85, 0.0, 1.0))
        return shrink * self._bias_raw

    def _replay_from(self, rewind_time: float, now: float, accel_var: float) -> None:
        # Anchor strictly BEFORE rewind_time so measurements at rewind_time are never double-fused.
        anchor_idx: Optional[int] = None
        for idx, (ts, _, _) in enumerate(self._state_history):
            if ts < rewind_time - 1e-9:
                anchor_idx = idx
            else:
                break

        if anchor_idx is not None:
            t_cur, x_anc, P_anc = self._state_history[anchor_idx]
            x_cur = x_anc.copy()
            P_cur = P_anc.copy()
            kept_history = list(self._state_history[:anchor_idx + 1])
            prior_epochs = [ts for ts, _, _ in self._state_history[anchor_idx + 1:] if ts < now - 1e-9]
            relevant = [m for m in self._meas_history if m[0] > t_cur + 1e-9 and m[0] <= now + 1e-9]
        else:
            # Rewinding to or before the earliest retained snapshot.
            first_ts = self._state_history[0][0]
            if first_ts <= 1e-9:
                t_cur = 0.0
                x_cur = self._init_x.copy()
                P_cur = self._init_P.copy()
                kept_history = []
                prior_epochs = [ts for ts, _, _ in self._state_history if ts > 1e-9 and ts < now - 1e-9]
                relevant = [m for m in self._meas_history if m[0] >= -1e-9 and m[0] <= now + 1e-9]
            else:
                # Measurement predates retained replay window; anchor at earliest snapshot and only replay strictly after it.
                t_cur, x_anc, P_anc = self._state_history[0]
                x_cur = x_anc.copy()
                P_cur = P_anc.copy()
                kept_history = [self._state_history[0]]
                prior_epochs = [ts for ts, _, _ in self._state_history[1:] if ts < now - 1e-9]
                relevant = [m for m in self._meas_history if m[0] > t_cur + 1e-9 and m[0] <= now + 1e-9]

        relevant.sort(key=lambda item: (item[0], 0 if item[1] == "uav" else 1))
        eff_bias = self.acoustic_bias

        # Collect distinct epoch timestamps to rebuild _state_history accurately during replay.
        epoch_targets = sorted(set(prior_epochs + [now]))
        rebuilt: List[Tuple[float, np.ndarray, np.ndarray]] = list(kept_history)
        meas_ptr = 0
        n_meas = len(relevant)

        for ep_t in epoch_targets:
            while meas_ptr < n_meas and relevant[meas_ptr][0] <= ep_t + 1e-9:
                m_time, source, z, R = relevant[meas_ptr]
                meas_ptr += 1
                if m_time > t_cur + 1e-9:
                    x_cur, P_cur = self._predict_kf(x_cur, P_cur, m_time - t_cur, accel_var)
                    t_cur = m_time
                if source == "uav":
                    x_cur, P_cur, _, _ = self._update_kf(x_cur, P_cur, z, R, gate=30.0)
                else:
                    z_corr = z - eff_bias
                    scale = 1.0 / max(self.acoustic_health, 0.25) ** 2
                    recent_uav = (now - self.last_uav_detect_time) <= 2.5
                    bias_active = float(np.linalg.norm(eff_bias)) > 0.5
                    gate = 11.0 if (recent_uav and bias_active) else 35.0
                    x_cur, P_cur, _, _ = self._update_kf(x_cur, P_cur, z_corr, R * scale, gate=gate)
            if ep_t > t_cur + 1e-9:
                x_cur, P_cur = self._predict_kf(x_cur, P_cur, ep_t - t_cur, accel_var)
                t_cur = ep_t
            rebuilt.append((ep_t, x_cur.copy(), P_cur.copy()))

        self._state_history = rebuilt
        self.x = x_cur
        self.P = P_cur
        self.current_time = now

    def _update_rls(
        self,
        prev_pos: np.ndarray,
        prev_vel: np.ndarray,
        prev_auv: np.ndarray,
        measured_next_vel: np.ndarray,
        weight: float,
    ) -> None:
        if weight <= 0.05:
            return
        Phi = self._design_matrix(prev_pos, prev_vel, prev_auv)
        pred_v = Phi @ self.theta
        err = measured_next_vel - pred_v
        err_norm = float(np.linalg.norm(err))
        self.intent_innovation_ema = 0.78 * self.intent_innovation_ema + 0.22 * err_norm
        self._residual_ema = 0.68 * self._residual_ema + 0.32 * _clip_vec(err, 1.0)

        if err_norm > 1.4:
            err = err * (1.4 / err_norm)

        R_obs = np.eye(2, dtype=np.float64) * (0.14 / max(weight, 0.20))
        P_pred = np.clip(self.P_rls / self.rls_lambda, -2.5, 2.5)
        S = Phi @ P_pred @ Phi.T + R_obs
        K = P_pred @ Phi.T @ np.linalg.inv(S)
        self.theta = self.theta + K @ err
        self.theta = 0.990 * self.theta + 0.010 * self.theta_prior
        self.theta[0] = float(np.clip(self.theta[0], 0.15, 0.98))
        self.theta[1] = float(np.clip(self.theta[1], 0.00, 2.20))
        self.theta[2] = float(np.clip(self.theta[2], 0.00, 1.50))
        self.theta[3] = float(np.clip(self.theta[3], 0.00, 2.00))
        self.theta[4] = float(np.clip(self.theta[4], -0.90, 0.90))
        self.theta[5] = float(np.clip(self.theta[5], -0.90, 0.90))

        I_KP = np.eye(6) - K @ Phi
        self.P_rls = I_KP @ P_pred @ I_KP.T + K @ R_obs @ K.T
        self.P_rls = 0.5 * (self.P_rls + self.P_rls.T)
        self.rls_updates += 1

    def step(
        self,
        now: float,
        *,
        acoustic_z: Optional[np.ndarray],
        acoustic_sigma: float,
        aerial_obs: Optional[dict],
        aerial_is_new: bool,
        cached_auv: np.ndarray,
        cached_auv_vel: np.ndarray,
        sensor_disagreement: float,
        acoustic_measurements: Optional[Sequence[Tuple[float, np.ndarray, float]]] = None,
    ) -> None:
        self._last_auv_pos = cached_auv.copy()
        accel_var = float(np.clip(0.50 + 1.15 * self.intent_innovation_ema + 0.65 * self.turn_rate_ema, 0.40, 2.6))
        window_floor = self._state_history[0][0] if self._state_history else 0.0

        uav_detected_now = False
        rewind_to: Optional[float] = None

        if aerial_is_new and aerial_obs is not None:
            self.last_uav_obs_time = float(aerial_obs["time"])
            if aerial_obs.get("target") is not None:
                obs_t = float(aerial_obs["time"])
                if obs_t >= window_floor - 1e-9 or window_floor <= 1e-9:
                    z_uav = np.asarray(aerial_obs["target"], dtype=np.float64)
                    R_uav = np.asarray(aerial_obs["target_cov"], dtype=np.float64)
                    R_uav = np.maximum(R_uav, np.eye(2) * 0.08)
                    self._meas_history.append((obs_t, "uav", z_uav, R_uav))
                    self.last_uav_detect_time = obs_t
                    self.last_uav_target_z = z_uav.copy()
                    self.last_uav_target_time = obs_t
                    uav_detected_now = True
                    rewind_to = obs_t if rewind_to is None else min(rewind_to, obs_t)

        ac_list: List[Tuple[float, np.ndarray, float]] = []
        if acoustic_measurements is not None:
            for obs_t, z_raw, sig in acoustic_measurements:
                ac_list.append((float(obs_t), np.asarray(z_raw, dtype=np.float64), float(sig)))
        elif acoustic_z is not None:
            ac_list.append((float(now), np.asarray(acoustic_z, dtype=np.float64), float(acoustic_sigma)))

        has_acoustic = len(ac_list) > 0
        if has_acoustic:
            ac_list.sort(key=lambda item: item[0])
            for ac_t, z_ac, sig_ac in ac_list:
                if ac_t < window_floor - 1e-9 and window_floor > 1e-9:
                    continue
                # Only update raw acoustic bias when UAV visual reference is temporally close to the acoustic sample time.
                if self.last_uav_target_z is not None and abs(ac_t - self.last_uav_target_time) <= 0.60:
                    dt_proj = ac_t - self.last_uav_target_time
                    uav_ref = self.last_uav_target_z + dt_proj * self.smoothed_vel
                    discrepancy = _clip_vec(z_ac - uav_ref, 6.0)
                    self._bias_samples += 1
                    alpha_b = 0.08 if self._bias_samples > 6 else 0.16
                    self._bias_raw = (1.0 - alpha_b) * self._bias_raw + alpha_b * discrepancy
                elif sensor_disagreement < 0.08 and (now - self.last_uav_detect_time) > 4.0:
                    self._bias_raw *= 0.96

                self.acoustic_bias = self._effective_acoustic_bias()
                bias_norm = float(np.linalg.norm(self.acoustic_bias))

                # Evaluate NIS against predicted state at ac_t (or current state if ac_t <= current_time).
                if ac_t >= self.current_time - 1e-9:
                    x_pred, P_pred = self._predict_kf(self.x, self.P, max(0.0, ac_t - self.current_time), accel_var)
                else:
                    # Interpolate/predict from nearest prior snapshot for delayed multi-hop sonar.
                    anc_t, anc_x, anc_P = self._state_history[0]
                    for ts, sx, sP in self._state_history:
                        if ts <= ac_t + 1e-9:
                            anc_t, anc_x, anc_P = ts, sx, sP
                        else:
                            break
                    x_pred, P_pred = self._predict_kf(anc_x, anc_P, max(0.0, ac_t - anc_t), accel_var)

                R_ac = np.eye(2, dtype=np.float64) * max(sig_ac ** 2, 0.14)
                R_ac = R_ac * (1.0 + 0.85 * bias_norm ** 2 + 2.5 * max(0.0, sensor_disagreement - 0.12) ** 2)
                nu_ac = (z_ac - self.acoustic_bias) - x_pred[0:2]
                S_ac = P_pred[0:2, 0:2] + R_ac + np.eye(2) * 1e-6
                nis_ac = float(nu_ac @ np.linalg.inv(S_ac) @ nu_ac)
                in_gate = nis_ac < 11.0
                floor_h = 0.15 if (bias_norm > 0.8 or sensor_disagreement > 0.25) else 0.55
                self.acoustic_health = float(np.clip(0.90 * self.acoustic_health + 0.10 * float(in_gate), floor_h, 0.98))
                self._meas_history.append((ac_t, "acoustic", z_ac, R_ac))
                rewind_to = ac_t if rewind_to is None else min(rewind_to, ac_t)
        else:
            self.acoustic_bias = self._effective_acoustic_bias()

        if rewind_to is not None and (rewind_to < now - 1e-9 or uav_detected_now or len(ac_list) > 1):
            self._replay_from(rewind_to, now, accel_var)
        else:
            if now > self.current_time + 1e-9:
                self.x, self.P = self._predict_kf(self.x, self.P, now - self.current_time, accel_var)
                self.current_time = now
            if has_acoustic and rewind_to is not None:
                _, _, z_ac, R_ac = self._meas_history[-1]
                z_corr = z_ac - self.acoustic_bias
                scale = 1.0 / max(self.acoustic_health, 0.25) ** 2
                recent_uav = (now - self.last_uav_detect_time) <= 2.5
                bias_active = float(np.linalg.norm(self.acoustic_bias)) > 0.5
                gate = 11.0 if (recent_uav and bias_active) else 35.0
                self.x, self.P, _, _ = self._update_kf(self.x, self.P, z_corr, R_ac * scale, gate=gate)
            if not self._state_history or abs(self._state_history[-1][0] - now) > 1e-9:
                self._state_history.append((now, self.x.copy(), self.P.copy()))
            else:
                self._state_history[-1] = (now, self.x.copy(), self.P.copy())

        cutoff = now - 5.0
        self._state_history = [item for item in self._state_history if item[0] >= cutoff - 1e-9] or [(now, self.x.copy(), self.P.copy())]
        keep_meas_floor = self._state_history[0][0]
        self._meas_history = [item for item in self._meas_history if item[0] >= keep_meas_floor - 1e-9]

        # Smooth output velocity gently to keep make_features/kinematic_novelty low-noise.
        vel_alpha = 0.65 if uav_detected_now else 0.45
        self.smoothed_vel = (1.0 - vel_alpha) * self.smoothed_vel + vel_alpha * self.x[2:4]
        vel = self.smoothed_vel.copy()
        speed = float(np.linalg.norm(vel))
        self._speed_cap_ema = max(1.15, 0.94 * self._speed_cap_ema + 0.06 * max(speed, self._speed_cap_ema))
        turn_step = float(np.linalg.norm(vel - self._vel_prev)) / max(self.dt, 1e-6)
        self.turn_rate_ema = 0.80 * self.turn_rate_ema + 0.20 * turn_step
        self._vel_prev = vel.copy()

        # Fit RLS using 1.0 s position-displacement velocity (less CV lag, lower camera noise).
        fresh_meas = uav_detected_now or (has_acoustic and self.acoustic_health > 0.45)
        if fresh_meas:
            self._pos_ring.append((now, self.x[0:2].copy(), vel.copy(), cached_auv.copy()))
            self._pos_ring = [item for item in self._pos_ring if now - item[0] <= 2.5]
            # Find snapshot ~0.9-1.1 s ago for lag-free displacement velocity.
            anchor = None
            for item in reversed(self._pos_ring[:-1]):
                dt_gap = now - item[0]
                if 0.85 <= dt_gap <= 1.60:
                    anchor = item
                    break
            if anchor is not None:
                t_a, p_a, v_a, auv_a = anchor
                disp_vel = _clip_vec((self.x[0:2] - p_a) / max(now - t_a, 1e-6), self.cfg.target_max_speed + 0.8)
                pos_trace = max(float(np.trace(self.P[0:2, 0:2])), 0.15)
                precision_boost = float(np.clip(0.85 / pos_trace, 0.70, 2.00)) if uav_detected_now else 1.0
                meas_weight = (1.0 * precision_boost) if uav_detected_now else 0.55 * self.acoustic_health
                self._update_rls(p_a, v_a, auv_a, disp_vel, meas_weight)

        # Online 2-step (1.0 s) skill scoring: RLS intent vs CV.
        if fresh_meas and self._pending_evals:
            remaining = []
            for eval_t, cv_pred, rls_pred in self._pending_evals:
                if abs(now - eval_t) <= 0.26:
                    err_cv = float(np.sum((self.x[0:2] - cv_pred) ** 2))
                    err_rls = float(np.sum((self.x[0:2] - rls_pred) ** 2))
                    self.mse_cv_ema = 0.86 * self.mse_cv_ema + 0.14 * min(err_cv, 25.0)
                    self.mse_rls_ema = 0.86 * self.mse_rls_ema + 0.14 * min(err_rls, 25.0)
                elif eval_t > now + 0.26:
                    remaining.append((eval_t, cv_pred, rls_pred))
            self._pending_evals = remaining[-8:]

        delta_rls = self._rollout_rls_delta(cached_auv, cached_auv_vel, horizon=2)
        cv_2 = self.x[0:2] + 2.0 * self.dt * self.smoothed_vel
        rls_2 = self.x[0:2] + delta_rls[2]
        self._pending_evals.append((now + 2.0 * self.dt, cv_2, rls_2))

        maturity = float(np.clip(self.rls_updates / 6.0, 0.0, 1.0))
        skill_ratio = (self.mse_cv_ema - self.mse_rls_ema) / max(self.mse_cv_ema + 0.15, 0.15)
        skill_gate = float(1.0 / (1.0 + math.exp(-6.0 * (skill_ratio + 0.10))))
        self.intent_confidence = float(np.clip(maturity * skill_gate, 0.0, 0.95))

    def _rollout_rls_delta(
        self,
        cached_auv: np.ndarray,
        cached_auv_vel: np.ndarray,
        horizon: int,
        theta_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        theta = self.theta if theta_override is None else theta_override
        pos = self.x[0:2].copy()
        vel = self.smoothed_vel.copy()
        auv = cached_auv.copy()
        v_cap = min(self.cfg.target_max_speed + 0.6, max(1.25, 1.15 * self._speed_cap_ema))
        traj = np.zeros((horizon + 1, 2), dtype=np.float64)
        traj[0] = pos
        margin = self.cfg.desired_radius + 6.0
        for h in range(1, horizon + 1):
            Phi = self._design_matrix(pos, vel, auv)
            v_next = Phi @ theta + (0.45 ** h) * _clip_vec(self._residual_ema, 0.60)
            vel = _clip_vec(v_next, v_cap)
            pos = pos + vel * self.dt
            hit = np.logical_or(pos < margin, pos > self.cfg.arena_size - margin)
            if np.any(hit):
                vel = vel.copy()
                vel[hit] *= -0.7
                pos = np.clip(pos, margin, self.cfg.arena_size - margin)
            traj[h] = pos
            auv = np.clip(auv + cached_auv_vel * self.dt, 0.0, self.cfg.arena_size)
        return traj - traj[0:1]

    def predict_delta_trajectory(
        self,
        cached_auv: np.ndarray,
        cached_auv_vel: np.ndarray,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        H = self.horizon if horizon is None else int(horizon)
        delta_rls = self._rollout_rls_delta(cached_auv, cached_auv_vel, H)
        delta_cv = np.zeros((H + 1, 2), dtype=np.float64)
        for h in range(1, H + 1):
            delta_cv[h] = h * self.dt * self.smoothed_vel
        w = self.intent_confidence
        return (1.0 - w) * delta_cv + w * delta_rls

    def predict_perturbed_deltas(
        self,
        cached_auv: np.ndarray,
        cached_auv_vel: np.ndarray,
        horizon: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        H = self.horizon if horizon is None else int(horizon)
        sigma = np.sqrt(np.maximum(np.diag(self.P_rls), 1e-6))
        step_dir = np.array([0.0, sigma[1], 0.5 * sigma[2], 0.0, 0.0, 0.0], dtype=np.float64)
        theta_hi = np.clip(self.theta + step_dir, [0.15, 0.0, 0.0, 0.0, -0.9, -0.9], [0.98, 2.2, 1.5, 2.0, 0.9, 0.9])
        theta_lo = np.clip(self.theta - step_dir, [0.15, 0.0, 0.0, 0.0, -0.9, -0.9], [0.98, 2.2, 1.5, 2.0, 0.9, 0.9])
        return (
            self._rollout_rls_delta(cached_auv, cached_auv_vel, H, theta_override=theta_hi),
            self._rollout_rls_delta(cached_auv, cached_auv_vel, H, theta_override=theta_lo),
        )


class CurrentMappingEstimator:
    """Causal surface-to-deep current estimator with online kappa RLS and CUSUM guard."""

    def __init__(self, dt: float):
        self.dt = float(dt)
        self.c_est = np.zeros(2, dtype=np.float64)
        self.P_c = np.eye(2, dtype=np.float64) * 0.25
        self.c_fast = np.zeros(2, dtype=np.float64)
        self.c_slow = np.zeros(2, dtype=np.float64)

        self.kappa = 1.0
        self.P_kappa = 0.20
        self.trust = 0.92
        self.cusum = 0.0
        self.decoupled = False
        self._calm_streak = 0
        self.last_sample_time = -1e6
        self.last_sample_xy: Optional[np.ndarray] = None
        self.last_surface_obs = np.zeros(2, dtype=np.float64)

    def step(
        self,
        now: float,
        *,
        aerial_obs: Optional[dict],
        aerial_is_new: bool,
        auv_centroid: np.ndarray,
        auv_residual_est: np.ndarray,
        auv_effectiveness_est: float,
    ) -> None:
        self.P_c = self.P_c + np.eye(2) * (0.04 * self.dt)

        if aerial_is_new and aerial_obs is not None and aerial_obs.get("surface_current") is not None:
            s_obs = np.asarray(aerial_obs["surface_current"], dtype=np.float64)
            s_xy = np.asarray(aerial_obs["sensor_xy"], dtype=np.float64)
            obs_t = float(aerial_obs["time"])
            self.last_sample_time = obs_t
            self.last_sample_xy = s_xy.copy()
            self.last_surface_obs = s_obs.copy()

            dist_to_team = float(np.linalg.norm(s_xy - auv_centroid))
            spatial_var = (0.004 * dist_to_team) ** 2
            sea_state = float(aerial_obs.get("sea_state", 0.2))
            base_var = (0.08 * (1.0 + sea_state)) ** 2

            thrusters_healthy = abs(1.0 - auv_effectiveness_est) < 0.14
            s_norm = float(np.linalg.norm(s_obs))
            if thrusters_healthy and dist_to_team <= 65.0 and s_norm < 1.50:
                s_norm2 = s_norm * s_norm
                innov_vec = auv_residual_est - self.kappa * s_obs
                innov_norm = float(np.linalg.norm(innov_vec))
                self.cusum = max(0.0, self.cusum + (innov_norm - 0.38) * self.dt)
                if self.cusum > 2.4:
                    self.decoupled = True
                    self._calm_streak = 0
                elif self.decoupled:
                    if innov_norm < 0.30:
                        self._calm_streak += 1
                        if self._calm_streak >= 16:
                            self.decoupled = False
                            self.cusum = 0.0
                    else:
                        self._calm_streak = 0

                if not self.decoupled and s_norm2 > 0.10 and float(np.linalg.norm(auv_residual_est)) < 1.40:
                    P_pred = self.P_kappa / 0.992
                    r_k = 0.08 + spatial_var
                    gain = (P_pred * s_norm2) / (s_norm2 * P_pred * s_norm2 + r_k * s_norm2 + 1e-6)
                    proj = float(np.dot(auv_residual_est, s_obs)) / max(s_norm2, 1e-6)
                    self.kappa = float(np.clip(self.kappa + gain * s_norm2 * (proj - self.kappa), 0.55, 1.25))
                    self.P_kappa = float(np.clip((1.0 - gain * s_norm2) * P_pred, 0.005, 0.35))

                consistent = float(innov_norm < 0.55)
                target_trust = 0.15 if self.decoupled else (0.95 if consistent else 0.50)
                self.trust = float(np.clip(0.88 * self.trust + 0.12 * target_trust, 0.12, 0.98))

            z_c = self.kappa * s_obs
            R_val = (self.kappa ** 2) * base_var + spatial_var + self.P_kappa * float(np.dot(s_obs, s_obs)) * 0.18 + 0.01
            R_eff = np.eye(2, dtype=np.float64) * (R_val / max(self.trust, 0.15) ** 2)
            S = self.P_c + R_eff
            K = self.P_c @ np.linalg.inv(S)
            self.c_est = self.c_est + K @ (z_c - self.c_est)
            self.P_c = (np.eye(2) - K) @ self.P_c
            self.P_c = 0.5 * (self.P_c + self.P_c.T)

            self.c_fast = 0.55 * self.c_fast + 0.45 * self.c_est
            self.c_slow = 0.92 * self.c_slow + 0.08 * self.c_est


class CrossDomainFusionHub:
    """USV-side causal fusion hub producing CausalEvidence from arrived RF & acoustics."""

    def __init__(self, cfg: SimConfig, initial_target_pos: np.ndarray, initial_target_vel: np.ndarray):
        self.cfg = cfg
        self.target = TargetIntentEstimator(cfg, initial_target_pos, initial_target_vel)
        self.current = CurrentMappingEstimator(cfg.dt)
        self._maneuver_fast = 0.0
        self._maneuver_slow = 0.0
        self._recent_shift_age = 1e6
        self._has_shifted = False

    def step(
        self,
        now: float,
        *,
        acoustic_z: Optional[np.ndarray],
        acoustic_sigma: float,
        aerial_obs: Optional[dict],
        aerial_is_new: bool,
        cached_auv: np.ndarray,
        cached_auv_vel: np.ndarray,
        auv_residual_est: np.ndarray,
        auv_effectiveness_est: float,
        sensor_disagreement: float,
        acoustic_measurements: Optional[Sequence[Tuple[float, np.ndarray, float]]] = None,
    ) -> CausalEvidence:
        self.target.step(
            now,
            acoustic_z=acoustic_z,
            acoustic_sigma=acoustic_sigma,
            aerial_obs=aerial_obs,
            aerial_is_new=aerial_is_new,
            cached_auv=cached_auv,
            cached_auv_vel=cached_auv_vel,
            sensor_disagreement=sensor_disagreement,
            acoustic_measurements=acoustic_measurements,
        )
        auv_centroid = np.mean(cached_auv, axis=0)
        self.current.step(
            now,
            aerial_obs=aerial_obs,
            aerial_is_new=aerial_is_new,
            auv_centroid=auv_centroid,
            auv_residual_est=auv_residual_est,
            auv_effectiveness_est=auv_effectiveness_est,
        )

        uav_target_age = max(0.0, now - self.target.last_uav_detect_time)
        uav_obs_age = max(0.0, now - self.target.last_uav_obs_time)
        cur_age = max(0.0, now - self.current.last_sample_time)
        f_vis = math.exp(-uav_target_age / 4.5) if self.target.last_uav_detect_time >= 0.0 else 0.0
        f_cur = math.exp(-cur_age / 3.0) if self.current.last_sample_time >= 0.0 else 0.0

        # 1. UAV-verified target maneuver confidence.
        v_norm = float(np.linalg.norm(self.target.smoothed_vel))
        s_speed = float(np.clip((v_norm - 1.18) / 0.50, 0.0, 1.0))
        s_turn = float(np.clip((self.target.turn_rate_ema - 0.30) / 0.65, 0.0, 1.0))
        evade_param = float(self.target.theta[1] + 0.5 * self.target.theta[2])
        s_evade = float(np.clip((evade_param - 0.28) / 0.45, 0.0, 1.0)) * float(
            np.clip(self.target.rls_updates / 5.0, 0.0, 1.0)
        )
        raw_maneuver = max(s_speed, 0.85 * s_turn, s_evade)
        uav_maneuver_conf = float(np.clip(f_vis * raw_maneuver, 0.0, 1.0))
        self._maneuver_fast = 0.55 * self._maneuver_fast + 0.45 * uav_maneuver_conf
        self._maneuver_slow = 0.92 * self._maneuver_slow + 0.08 * uav_maneuver_conf

        # 2. UAV-verified current shift & recent transition detection.
        cur_norm = float(np.linalg.norm(self.current.c_est))
        cur_mag_conf = float(np.clip((cur_norm - 0.16) / 0.45, 0.0, 1.0)) * f_cur * self.current.trust
        cur_change_norm = float(np.linalg.norm(self.current.c_fast - self.current.c_slow))
        cur_change_conf = float(np.clip((cur_change_norm - 0.12) / 0.32, 0.0, 1.0)) * f_cur * self.current.trust
        maneuver_change_conf = float(np.clip((abs(self._maneuver_fast - self._maneuver_slow) - 0.10) / 0.28, 0.0, 1.0))

        uav_phys_shift = float(np.clip(max(uav_maneuver_conf, cur_mag_conf), 0.0, 1.0))
        instant_change = max(cur_change_conf, maneuver_change_conf)
        if instant_change > 0.32 or (now <= 3.0 and uav_phys_shift > 0.40):
            self._has_shifted = True
            self._recent_shift_age = 0.0
        elif self._has_shifted:
            self._recent_shift_age += self.cfg.dt
        uav_recent_shift = (
            float(math.exp(-self._recent_shift_age / 10.0) * uav_phys_shift)
            if self._has_shifted
            else 0.0
        )

        # 3. Strict UAV-verified physical calm (only high when current < 0.15 m/s,
        # target calm, AND AUV effectiveness shows no thruster fault).
        strict_cur_shift = float(np.clip((cur_norm - 0.12) / 0.28, 0.0, 1.0))
        strict_tgt_shift = float(np.clip(max(
            (v_norm - 1.12) / 0.35,
            (self.target.turn_rate_ema - 0.25) / 0.45,
        ), 0.0, 1.0))
        strict_any_shift = max(strict_cur_shift, strict_tgt_shift, uav_phys_shift)
        effect_shift = abs(1.0 - auv_effectiveness_est)
        thruster_calm = float(np.clip(1.0 - max(0.0, effect_shift - 0.06) / 0.12, 0.0, 1.0))
        uav_calm_conf = float(np.clip(min(f_vis, f_cur) * (1.0 - strict_any_shift) * thruster_calm, 0.0, 1.0))

        delta_traj = self.target.predict_delta_trajectory(cached_auv, cached_auv_vel)
        return CausalEvidence(
            time_s=float(now),
            target_pos=self.target.x[0:2].copy(),
            target_vel=self.target.smoothed_vel.copy(),
            target_cov=self.target.P[0:2, 0:2].copy(),
            delta_traj=delta_traj,
            intent_confidence=self.target.intent_confidence,
            intent_trace_cov=float(np.trace(self.target.P_rls)),
            intent_innovation=float(self.target.intent_innovation_ema),
            current_est=self.current.c_est.copy(),
            current_cov_trace=float(np.trace(self.current.P_c)),
            current_trust=float(self.current.trust),
            current_freshness=float(f_cur),
            uav_maneuver_conf=uav_maneuver_conf,
            uav_phys_shift=uav_phys_shift,
            uav_recent_shift=uav_recent_shift,
            uav_calm_conf=uav_calm_conf,
            acoustic_bias_norm=float(np.linalg.norm(self.target.acoustic_bias)),
            uav_target_age=float(uav_target_age),
            uav_obs_age=float(uav_obs_age),
        )
