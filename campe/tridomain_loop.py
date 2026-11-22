"""Step-2 causal tri-domain (UAV-USV-AUV) closed-loop architecture.

Connects:
  1. AUV decision-sensitivity need vector (n_target, n_intent, n_current)
  2. USV decision-value 3D UAV planner (altitude + position trade-off)
  3. Causal multi-channel fusion (Channel S+A state/RLS intent, Channel B
     thruster-gated soft current prior, Channel C cross-domain attribution gate)
  4. CAMPE adaptation-strength & predictive guard/scoring hooks via subclassing

All baseline files remain completely untouched.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .aerial import AerialConfig
from .config import DomainConfig, SimConfig, ideal_gap
from .experiment import _capture_profiles, _domain_for, _initial_info, _recovery_time, checkpoint_path
from .legacy_aerial import LegacyAerialConfig, LegacyAerialEnv
from .messaging import RadioConfig
from .oracle_diagnosis import (
    ALL_DIAG_SCENARIOS,
    OOD_DIAG_SCENARIOS,
    STRUCTURED_SCENARIOS,
    _base_current_vector,
    _current_at,
    _interp_delta,
    is_physically_unchanged,
    paired_seed_means,
    paired_t_summary,
)
from .evidence_codec import (
    DEFAULT_EVIDENCE_CODEC,
    EVIDENCE_CODECS,
    NEED_PACKET_BYTES,
    decode_evidence,
    decode_needs_bytes,
    encode_evidence,
    encode_needs_bytes,
    evidence_packet_bytes,
)
from .policy import AdaptiveController, _clip_norm_np
from .tridomain_fusion import CausalEvidence, CrossDomainFusionHub


EVIDENCE_PACKET_BYTES = evidence_packet_bytes(DEFAULT_EVIDENCE_CODEC)
EVIDENCE_MIN_RECEIVERS = 2
CAUSAL_BASELINE = "baseline_causal"


def _advance_stale_evidence(ev: CausalEvidence, dt: float, arena_size: float) -> CausalEvidence:
    """Propagate local held evidence during dropped/budget-blocked downlinks without USV access."""
    vel_decay = math.exp(-dt / 1.5)
    new_vel = ev.target_vel * vel_decay
    new_pos = np.clip(ev.target_pos + 0.5 * (ev.target_vel + new_vel) * dt, 0.0, arena_size)
    return replace(
        ev,
        target_pos=new_pos,
        target_vel=new_vel,
        uav_target_age=ev.uav_target_age + dt,
        uav_obs_age=ev.uav_obs_age + dt,
        current_freshness=ev.current_freshness * math.exp(-dt / 3.0),
        uav_maneuver_conf=ev.uav_maneuver_conf * math.exp(-dt / 3.2),
        uav_phys_shift=ev.uav_phys_shift * math.exp(-dt / 3.2),
        uav_recent_shift=ev.uav_recent_shift * math.exp(-dt / 3.2 - dt / 10.0),
        uav_calm_conf=ev.uav_calm_conf * math.exp(-dt / 3.2),
    )


def _evidence_packet(
    evidence: CausalEvidence,
    fusion: CrossDomainFusionHub,
    team: np.ndarray,
    include_needs: bool,
    *,
    codec: str = DEFAULT_EVIDENCE_CODEC,
) -> CausalEvidence:
    """Encode to fixed-size binary bytes and decode, matching the acoustic wire."""
    wire = encode_evidence(evidence, fusion, team, include_needs=include_needs, codec=codec)
    return decode_evidence(wire, codec=codec)


@dataclass(frozen=True)
class TriLoopSpec:
    name: str
    description: str
    uav_mode: str = "follow"          # "follow" | "active_track" | "decision_value"
    use_state_fusion: bool = False    # Channel S: UAV+acoustic causal KF & bias rejection
    use_intent: bool = False          # Channel A: RLS target intent -> guard & scoring
    use_current_prior: bool = False   # Channel B: thruster-gated soft current prior
    use_attrib_gate: bool = False     # Channel C: cross-domain attribution -> act & feedback
    use_need_feedback: bool = False   # Layer D: AUV decision-value need uplink
    use_usv_coopt: bool = False       # Layer E: USV mobility + dual-plane bandwidth co-optimization


TRI_METHODS: Dict[str, TriLoopSpec] = {
    "baseline": TriLoopSpec(
        name="baseline",
        description="Exact legacy_uav CAMPE sidecar baseline",
        uav_mode="follow",
    ),
    "baseline_causal": TriLoopSpec(
        name="baseline_causal",
        description="Strictly causal two-domain CAMPE baseline (no UAV fusion, causal info/USV/retransmission)",
        uav_mode="follow",
    ),
    "uav_follow_state": TriLoopSpec(
        name="uav_follow_state",
        description="Follow UAV + state fusion only (simple sharing baseline)",
        uav_mode="follow",
        use_state_fusion=True,
    ),
    "uav_active_state": TriLoopSpec(
        name="uav_active_state",
        description="Simple active target tracking (40m) + state fusion only",
        uav_mode="active_track",
        use_state_fusion=True,
    ),
    "uav_ch_SA": TriLoopSpec(
        name="uav_ch_SA",
        description="Decision-value UAV + Channel S+A (state fusion + causal RLS intent)",
        uav_mode="decision_value",
        use_state_fusion=True,
        use_intent=True,
        use_need_feedback=True,
    ),
    "uav_ch_SAB": TriLoopSpec(
        name="uav_ch_SAB",
        description="Decision-value UAV + Channel S+A+B (adds thruster-gated soft current prior)",
        uav_mode="decision_value",
        use_state_fusion=True,
        use_intent=True,
        use_current_prior=True,
        use_need_feedback=True,
    ),
    "uav_ch_C": TriLoopSpec(
        name="uav_ch_C",
        description="Decision-value UAV + Channel C only (cross-domain attribution gating)",
        uav_mode="decision_value",
        use_attrib_gate=True,
        use_need_feedback=True,
    ),
    "uav_full_follow": TriLoopSpec(
        name="uav_full_follow",
        description="Ablation: all channels S+A+B+C with follow UAV (no active UAV scheduling)",
        uav_mode="follow",
        use_state_fusion=True,
        use_intent=True,
        use_current_prior=True,
        use_attrib_gate=True,
    ),
    "uav_full_track": TriLoopSpec(
        name="uav_full_track",
        description="Ablation: all channels S+A+B+C with simple 40m target tracking (no 3D decision-value scheduling)",
        uav_mode="active_track",
        use_state_fusion=True,
        use_intent=True,
        use_current_prior=True,
        use_attrib_gate=True,
    ),
    "uav_full_closed_loop": TriLoopSpec(
        name="uav_full_closed_loop",
        description="Full tri-domain closed loop: AUV decision needs -> USV 3D UAV scheduling -> Channels S+A+B+C",
        uav_mode="decision_value",
        use_state_fusion=True,
        use_intent=True,
        use_current_prior=True,
        use_attrib_gate=True,
        use_need_feedback=True,
    ),
    "uav_tridomain_coopt": TriLoopSpec(
        name="uav_tridomain_coopt",
        description="Complete 3-platform co-optimization: AUV needs -> joint UAV 3D + USV link-aware mobility + dual-plane bandwidth -> Channels S+A+B+C",
        uav_mode="decision_value",
        use_state_fusion=True,
        use_intent=True,
        use_current_prior=True,
        use_attrib_gate=True,
        use_need_feedback=True,
        use_usv_coopt=True,
    ),
}

TRI_METHOD_ORDER: Tuple[str, ...] = tuple(TRI_METHODS.keys())


@dataclass(frozen=True)
class DecisionNeeds:
    n_target: float
    n_intent: float
    n_current: float
    regret_target: float
    regret_intent: float
    regret_current: float
    auv_needs: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)


def _estimated_geometry(auv_pos: np.ndarray, target_pos: np.ndarray, cfg: SimConfig) -> Dict[str, float]:
    rel = auv_pos - target_pos[None, :]
    radii = np.linalg.norm(rel, axis=1)
    angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
    ordered = np.sort(angles)
    gaps = np.diff(np.r_[ordered, ordered[0] + 2.0 * math.pi])
    max_gap = float(np.max(gaps))
    radius_error = float(np.mean(np.abs(radii - cfg.desired_radius)))
    return {"max_gap": max_gap, "radius_error": radius_error}


def _quick_guard_command(
    own: np.ndarray,
    auv_vel: np.ndarray,
    target_pos: np.ndarray,
    delta_future: np.ndarray,
    lead_time: float,
    residual_mean: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """Fast causal ring-guard action used to evaluate decision sensitivity."""
    rel = own - target_pos[None, :]
    angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
    order = np.argsort(angles)
    unwrapped = np.unwrap(angles[order])
    anchors = unwrapped - np.arange(cfg.n_auv) * ideal_gap(cfg.n_auv)
    anchor = float(np.median(anchors))
    desired_angles_sorted = anchor + np.arange(cfg.n_auv) * ideal_gap(cfg.n_auv)
    target_future = target_pos + delta_future
    desired = np.zeros_like(own)
    desired[order] = target_future + cfg.desired_radius * np.stack(
        [np.cos(desired_angles_sorted), np.sin(desired_angles_sorted)], axis=1
    )
    pred_vel = delta_future / max(lead_time, cfg.dt)
    cmd = pred_vel[None, :] + 0.95 * (desired - own) - 0.20 * auv_vel - 0.38 * residual_mean[None, :]
    return _clip_norm_np(cmd, cfg.auv_max_speed)


def compute_auv_decision_needs(
    obs: Dict[str, np.ndarray],
    evidence: CausalEvidence,
    controller: "TriLoopController",
    cfg: SimConfig,
) -> DecisionNeeds:
    """Compute strictly causal AUV decision-sensitivity needs (n_target, n_intent, n_current)."""
    own = np.asarray(obs["self_pos"], dtype=np.float64)
    auv_vel = np.asarray(obs["auv_vel"], dtype=np.float64)
    team = np.asarray(obs["team_pos"], dtype=np.float64)
    mean_aoi = float(np.mean(obs["aoi"]))
    mean_per = float(np.mean(obs["per"]))
    lead_time = float(np.clip(0.75 + 1.10 * mean_aoi, 0.65, 2.0))
    residual_mean = np.mean(controller.residual_ensemble, axis=0)
    residual_spread = float(np.mean(np.linalg.norm(
        controller.residual_ensemble - residual_mean[None, :], axis=1
    )))

    # 1. Decision sensitivity to target position uncertainty (along principal eigenvector of P_T).
    eigvals, eigvecs = np.linalg.eigh(evidence.target_cov)
    max_idx = int(np.argmax(eigvals))
    sigma_pos = math.sqrt(max(float(eigvals[max_idx]), 1e-4))
    axis = eigvecs[:, max_idx]
    delta_nom = _interp_delta(evidence.delta_traj, lead_time, cfg.dt)
    cmd_p = _quick_guard_command(own, auv_vel, evidence.target_pos + sigma_pos * axis, delta_nom, lead_time, residual_mean, cfg)
    cmd_m = _quick_guard_command(own, auv_vel, evidence.target_pos - sigma_pos * axis, delta_nom, lead_time, residual_mean, cfg)
    regret_target = float(np.clip(
        np.mean(np.linalg.norm(cmd_p - cmd_m, axis=1)) / max(cfg.auv_max_speed, 1e-6),
        0.0,
        1.0,
    ))

    # 2. Decision sensitivity to target intent uncertainty (+/- 1-sigma RLS rollout).
    delta_hi_traj, delta_lo_traj = evidence.intent_alternatives or (evidence.delta_traj, evidence.delta_traj)
    d_hi = _interp_delta(delta_hi_traj, lead_time, cfg.dt)
    d_lo = _interp_delta(delta_lo_traj, lead_time, cfg.dt)
    cmd_hi = _quick_guard_command(own, auv_vel, evidence.target_pos, d_hi, lead_time, residual_mean, cfg)
    cmd_lo = _quick_guard_command(own, auv_vel, evidence.target_pos, d_lo, lead_time, residual_mean, cfg)
    regret_intent = float(np.clip(
        np.mean(np.linalg.norm(cmd_hi - cmd_lo, axis=1)) / max(cfg.auv_max_speed, 1e-6),
        0.0,
        1.0,
    ))

    # 3. Decision sensitivity to current uncertainty (from CAMPE ensemble uncertainty & spread).
    last_unc = float(controller.uncertainties[-1]) if controller.uncertainties else 0.0
    regret_current = float(np.clip(
        2.5 * last_unc + 0.85 * residual_spread / max(cfg.auv_max_speed, 1.0),
        0.0,
        1.0,
    ))

    # Combine decision sensitivity with causal formation/link/model urgency.
    est_geom = _estimated_geometry(team, evidence.target_pos, cfg)
    form_urg = float(np.clip(
        max(
            est_geom["radius_error"] / (2.0 * cfg.radial_tolerance),
            (est_geom["max_gap"] / ideal_gap(cfg.n_auv) - 1.0) / 0.8,
        ),
        0.0,
        1.0,
    ))
    comm_stress = float(np.clip(0.70 * mean_per + 0.25 * mean_aoi, 0.0, 1.0))
    pos_unc = float(np.clip(math.sqrt(max(float(np.trace(evidence.target_cov)), 0.0)) / 3.5, 0.0, 1.0))
    bias_urg = float(np.clip(evidence.acoustic_bias_norm / 2.5, 0.0, 1.0))
    age_urg = float(np.clip(evidence.uav_target_age / 4.0, 0.0, 1.0))
    n_target = float(np.clip(
        0.35 * regret_target + 0.25 * pos_unc + 0.20 * max(comm_stress, bias_urg) + 0.12 * age_urg + 0.08 * form_urg,
        0.05,
        1.0,
    ))

    intent_unc = float(np.clip(evidence.intent_innovation / 1.2, 0.0, 1.0))
    maneuver_urg = float(np.clip(max(evidence.uav_maneuver_conf, controller.kinematic_novelty_score, controller.maneuver_pressure_score), 0.0, 1.0))
    n_intent = float(np.clip(
        0.40 * regret_intent + 0.30 * intent_unc + 0.30 * maneuver_urg,
        0.05,
        1.0,
    ))

    effect_hat = float(np.mean(controller.effectiveness_ensemble))
    g_healthy = float(np.clip(1.0 - max(0.0, (1.0 - effect_hat) - 0.08) / 0.16, 0.0, 1.0))
    cur_diff = float(np.linalg.norm(evidence.current_est - residual_mean))
    cur_unc = float(np.clip(math.sqrt(max(evidence.current_cov_trace, 0.0)) / 0.6, 0.0, 1.0))
    cur_urg = float(np.clip(cur_diff / 0.9, 0.0, 1.0))
    n_current = float(np.clip(
        g_healthy * (0.35 * regret_current + 0.35 * cur_urg + 0.30 * cur_unc),
        0.0,
        1.0,
    ))

    # Per-AUV causal decision need for USV acoustic retransmission prioritization:
    # prioritizes AUVs bordering the RLS-predicted target escape direction, with high radial error or stale links.
    rel_team = team - evidence.target_pos[None, :]
    radii_team = np.linalg.norm(rel_team, axis=1)
    angles_team = np.mod(np.arctan2(rel_team[:, 1], rel_team[:, 0]), 2.0 * math.pi)
    escape_vec = evidence.delta_traj[min(3, len(evidence.delta_traj) - 1)]
    escape_norm = float(np.linalg.norm(escape_vec))
    escape_align = np.zeros(cfg.n_auv, dtype=np.float64)
    if escape_norm > 0.35:
        esc_angle = math.atan2(escape_vec[1], escape_vec[0]) % (2.0 * math.pi)
        ang_diff = np.abs(np.arctan2(np.sin(angles_team - esc_angle), np.cos(angles_team - esc_angle)))
        escape_align = np.clip(1.0 - ang_diff / (0.75 * math.pi), 0.0, 1.0)
    radial_dev = np.clip(np.abs(radii_team - cfg.desired_radius) / max(2.0 * cfg.radial_tolerance, 1e-6), 0.0, 1.0)
    stale_i = np.clip(np.asarray(obs["aoi"], dtype=np.float64) / 2.5, 0.0, 1.0)
    per_i = np.clip(np.asarray(obs["per"], dtype=np.float64), 0.0, 1.0)
    auv_need_vec = np.clip(0.38 * escape_align + 0.28 * radial_dev + 0.20 * stale_i + 0.14 * per_i, 0.0, 1.0)

    return DecisionNeeds(
        n_target=n_target,
        n_intent=n_intent,
        n_current=n_current,
        regret_target=regret_target,
        regret_intent=regret_intent,
        regret_current=regret_current,
        auv_needs=tuple(float(v) for v in auv_need_vec),
    )


def merge_usv_local_needs(
    delivered_needs: DecisionNeeds,
    evidence: CausalEvidence,
    fusion: CrossDomainFusionHub,
    cached_auv: np.ndarray,
    cached_auv_vel: np.ndarray,
    latest_auv_residual: np.ndarray,
    aoi: np.ndarray,
    per_ema: np.ndarray,
    cfg: SimConfig,
) -> DecisionNeeds:
    """Compute USV-local target/intent decision sensitivity (for 48 B codec without downlink matrices)."""
    mean_aoi = float(np.mean(aoi))
    mean_per = float(np.mean(per_ema))
    lead_time = float(np.clip(0.75 + 1.10 * mean_aoi, 0.65, 2.0))

    eigvals, eigvecs = np.linalg.eigh(evidence.target_cov)
    max_idx = int(np.argmax(eigvals))
    sigma_pos = math.sqrt(max(float(eigvals[max_idx]), 1e-4))
    axis = eigvecs[:, max_idx]
    delta_nom = _interp_delta(evidence.delta_traj, lead_time, cfg.dt)
    cmd_p = _quick_guard_command(
        cached_auv, cached_auv_vel, evidence.target_pos + sigma_pos * axis, delta_nom, lead_time, latest_auv_residual, cfg
    )
    cmd_m = _quick_guard_command(
        cached_auv, cached_auv_vel, evidence.target_pos - sigma_pos * axis, delta_nom, lead_time, latest_auv_residual, cfg
    )
    regret_target = float(np.clip(
        np.mean(np.linalg.norm(cmd_p - cmd_m, axis=1)) / max(cfg.auv_max_speed, 1e-6),
        0.0,
        1.0,
    ))

    delta_hi_traj, delta_lo_traj = fusion.target.predict_perturbed_deltas(cached_auv, cached_auv_vel)
    d_hi = _interp_delta(delta_hi_traj, lead_time, cfg.dt)
    d_lo = _interp_delta(delta_lo_traj, lead_time, cfg.dt)
    cmd_hi = _quick_guard_command(cached_auv, cached_auv_vel, evidence.target_pos, d_hi, lead_time, latest_auv_residual, cfg)
    cmd_lo = _quick_guard_command(cached_auv, cached_auv_vel, evidence.target_pos, d_lo, lead_time, latest_auv_residual, cfg)
    regret_intent = float(np.clip(
        np.mean(np.linalg.norm(cmd_hi - cmd_lo, axis=1)) / max(cfg.auv_max_speed, 1e-6),
        0.0,
        1.0,
    ))

    est_geom = _estimated_geometry(cached_auv, evidence.target_pos, cfg)
    form_urg = float(np.clip(
        max(
            est_geom["radius_error"] / (2.0 * cfg.radial_tolerance),
            (est_geom["max_gap"] / ideal_gap(cfg.n_auv) - 1.0) / 0.8,
        ),
        0.0,
        1.0,
    ))
    comm_stress = float(np.clip(0.70 * mean_per + 0.25 * mean_aoi, 0.0, 1.0))
    pos_unc = float(np.clip(math.sqrt(max(float(np.trace(evidence.target_cov)), 0.0)) / 3.5, 0.0, 1.0))
    bias_urg = float(np.clip(evidence.acoustic_bias_norm / 2.5, 0.0, 1.0))
    age_urg = float(np.clip(evidence.uav_target_age / 4.0, 0.0, 1.0))
    n_target = float(np.clip(
        0.35 * regret_target + 0.25 * pos_unc + 0.20 * max(comm_stress, bias_urg) + 0.12 * age_urg + 0.08 * form_urg,
        0.05,
        1.0,
    ))

    intent_unc = float(np.clip(evidence.intent_innovation / 1.2, 0.0, 1.0))
    auv_maneuver_est = max(evidence.uav_maneuver_conf, delivered_needs.n_intent)
    n_intent = float(np.clip(
        0.40 * regret_intent + 0.30 * intent_unc + 0.30 * auv_maneuver_est,
        0.05,
        1.0,
    ))
    return replace(
        delivered_needs,
        n_target=n_target,
        n_intent=n_intent,
        regret_target=regret_target,
        regret_intent=regret_intent,
    )


class DecisionValueUAVPlanner:
    """USV-side causal 3D UAV waypoint planner driven by AUV decision needs."""

    # Deterministic 13-point Gaussian quadrature ring for fast P_in_fov calculation.
    _QUAD_OFFSETS = np.array(
        [[0.0, 0.0]]
        + [[0.75 * math.cos(a), 0.75 * math.sin(a)] for a in np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)]
        + [[1.65 * math.cos(a), 1.65 * math.sin(a)] for a in np.linspace(math.pi / 6.0, 2.0 * math.pi + math.pi / 6.0, 6, endpoint=False)],
        dtype=np.float64,
    )
    _QUAD_WEIGHTS = np.array([0.22] + [0.09] * 6 + [0.04] * 6, dtype=np.float64)

    def __init__(self, cfg: SimConfig, aerial: AerialConfig, radio: RadioConfig):
        self.cfg = cfg
        self.aerial = aerial
        self.radio = radio
        self.selected_modes: List[str] = []

    def _footprint_radius(self, z: float) -> float:
        air_angle = math.radians(self.aerial.camera_fov / 2.0)
        water_angle = math.asin(math.sin(air_angle) / 1.333)
        return z * math.tan(air_angle) + self.aerial.target_depth * math.tan(water_angle)

    def _optics_metrics(self, cand_xyz: np.ndarray, target_xy: np.ndarray, target_cov: np.ndarray) -> Tuple[float, float, float]:
        """Return (P_in_fov, expected_p_det, expected_sigma) using nominal AerialConfig optics."""
        z = float(cand_xyz[2])
        r_fov = self._footprint_radius(z)
        # Cholesky of 2x2 target covariance for deterministic quadrature.
        cov = 0.5 * (target_cov + target_cov.T) + np.eye(2) * 1e-4
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-4)))
        pts = target_xy[None, :] + self._QUAD_OFFSETS @ L.T
        dists = np.linalg.norm(pts - cand_xyz[None, :2], axis=1)
        inside = dists <= r_fov
        w = self._QUAD_WEIGHTS
        p_in_fov = float(np.sum(w[inside]))
        if p_in_fov < 1e-6:
            return 0.0, 0.0, 10.0
        img_r = np.clip(dists[inside] / max(r_fov, 1e-6), 0.0, 1.0)
        c = self.aerial
        base_det = c.detection_base * math.exp(-c.attenuation * c.target_depth) * (1.0 - 0.55 * c.sea_state)
        p_det_pts = np.clip(base_det * (1.0 - 0.25 * img_r ** 2), 0.0, 1.0)
        sig_pts = c.camera_noise * (z / 40.0) * (1.0 + c.attenuation * c.target_depth + c.sea_state + img_r ** 2)
        w_in = w[inside] / max(p_in_fov, 1e-6)
        return p_in_fov, float(np.sum(w_in * p_det_pts)), float(np.sum(w_in * sig_pts))

    def plan(
        self,
        mode: str,
        *,
        evidence: CausalEvidence,
        cached_auv: np.ndarray,
        usv_pos: np.ndarray,
        uav_pos_known: np.ndarray,
        needs: DecisionNeeds,
        coopt: bool = False,
        link_stress: float = 0.0,
    ) -> np.ndarray:
        c = self.aerial
        if mode == "follow":
            self.selected_modes.append("follow")
            return np.array([float(usv_pos[0]), float(usv_pos[1]), c.altitude], dtype=np.float64)

        lead_15 = _interp_delta(evidence.delta_traj, 1.5, self.cfg.dt)
        t_pred_15 = np.clip(evidence.target_pos + lead_15, 0.0, self.cfg.arena_size)

        if mode == "active_track":
            self.selected_modes.append("active_track")
            t_lin = np.clip(evidence.target_pos + 1.0 * evidence.target_vel, 0.0, self.cfg.arena_size)
            return np.array([float(t_lin[0]), float(t_lin[1]), c.altitude], dtype=np.float64)

        # mode == "decision_value" (v4): continuous energy-optimal 3D need-driven planning.
        # Avoids discrete altitude jumping/bobbing that wastes climb power (12 * max(0, v_z)),
        # while smoothly diving to low nadir ONLY when AUV decision need (n_target / n_intent)
        # demands higher visual precision, and pulling toward AUV centroid when n_current dominates.
        lead_10 = _interp_delta(evidence.delta_traj, 1.0, self.cfg.dt)
        t_lead = np.clip(evidence.target_pos + lead_10, 0.0, self.cfg.arena_size)
        auv_centroid = np.clip(np.mean(cached_auv, axis=0), 0.0, self.cfg.arena_size)
        tr_P = max(float(np.trace(evidence.target_cov)), 0.15)
        u_sense = max(needs.n_target, needs.n_intent)

        # 1. Smooth continuous altitude driven by target uncertainty and AUV decision need.
        if tr_P > 6.5:
            z_des = 50.0  # wide FOV reacquisition
            mode_label = "wide_reacq"
        elif u_sense > 0.36:
            dive_frac = float(np.clip((u_sense - 0.36) / 0.28, 0.0, 1.0))
            z_des = 40.0 - 18.0 * dive_frac  # smoothly down to 22 m when high precision needed
            mode_label = "precision_nadir"
        else:
            z_des = 39.0  # cruise efficiently near nominal 40 m without wasting dive/climb power
            mode_label = "cruise_track"

        z_prev = float(uav_pos_known[2])
        if z_des < z_prev:
            # Descending costs zero climb power; smooth to avoid accel spikes.
            z_cmd = max(z_des, z_prev - 6.5)
        elif z_des > z_prev + 6.0:
            # Climb slowly and only when genuinely warranted (eliminates vertical bobbing).
            z_cmd = min(z_des, z_prev + 1.5)
        else:
            z_cmd = z_prev
        z_cmd = float(np.clip(z_cmd, c.min_altitude, c.max_altitude))

        # 2. Need-weighted horizontal vantage between RLS-predicted target and AUV centroid.
        alpha_cap = (
            0.22 * (1.0 - evidence.uav_maneuver_conf)
            if (coopt and link_stress > 1e-6 and needs.n_target > 0.45)
            else 0.48
        )
        alpha_c = float(np.clip(
            0.60 * needs.n_current / (needs.n_target + needs.n_intent + needs.n_current + 0.22),
            0.0,
            alpha_cap,
        ))
        if alpha_c > 0.28:
            mode_label = "joint_current"
        xy_des = (1.0 - alpha_c) * t_lead + alpha_c * auv_centroid

        # Keep RF link safely inside 0.78 * radio.range_m from USV.
        usv_vec = xy_des - usv_pos
        usv_dist = float(np.linalg.norm(usv_vec))
        rf_cap = 0.78 * self.radio.range_m
        if usv_dist > rf_cap:
            xy_des = usv_pos + usv_vec * (rf_cap / usv_dist)

        xy_des = np.clip(xy_des, 0.0, self.cfg.arena_size)
        best_wp = np.array([float(xy_des[0]), float(xy_des[1]), z_cmd], dtype=np.float64)
        self.selected_modes.append(mode_label)
        return best_wp


FAULT_PROFILES: Tuple[str, ...] = (
    "none",
    "normal",
    "visual_occlusion",
    "rf_blackout",
    "air_dual_cascade",
    "air_water_compound",
)


def apply_compound_domain_fault(domain: DomainConfig, now: float, fault_profile: str) -> DomainConfig:
    """Apply deterministic cross-domain underwater shock during [35, 65) s for compound air-water fault tests."""
    if fault_profile != "air_water_compound" or not (35.0 <= now < 65.0):
        return domain
    return replace(
        domain,
        packet_loss=max(domain.packet_loss, 0.32),
        burst_loss=max(domain.burst_loss, 0.72),
        channel_shadow=max(domain.channel_shadow, 0.65),
        localization_noise=max(domain.localization_noise, 1.85),
        localization_bias_x=domain.localization_bias_x + 2.2,
        localization_bias_y=domain.localization_bias_y - 1.8,
        sensor_fault=max(domain.sensor_fault, 0.12),
    )


class TriLoopEnv(LegacyAerialEnv):
    """Causal tri-domain environment extending LegacyAerialEnv without modifying it."""

    def __init__(
        self,
        cfg: SimConfig,
        spec: TriLoopSpec,
        aerial_config: Optional[LegacyAerialConfig] = None,
        seed: int = 0,
        fault_profile: str = "none",
        evidence_codec: str = DEFAULT_EVIDENCE_CODEC,
    ):
        if fault_profile not in FAULT_PROFILES:
            raise ValueError(f"Unknown fault_profile: {fault_profile}")
        if evidence_codec not in EVIDENCE_CODECS:
            raise ValueError(f"Unknown evidence_codec: {evidence_codec!r}")
        self.spec = spec
        self.fault_profile = fault_profile
        self.evidence_codec = evidence_codec
        self.evidence_packet_bytes = evidence_packet_bytes(evidence_codec)
        self._last_evidence_wire: Optional[bytes] = None
        self._last_needs_wire: Optional[bytes] = None
        self.fusion: Optional[CrossDomainFusionHub] = None
        self.uav_planner: Optional[DecisionValueUAVPlanner] = None
        self.latest_evidence: Optional[CausalEvidence] = None   # USV-local fused evidence
        self.held_evidence: Optional[CausalEvidence] = None     # AUV-held evidence via budgeted acoustic downlink
        self.latest_needs = DecisionNeeds(0.5, 0.5, 0.3, 0.0, 0.0, 0.0, (0.0,) * cfg.n_auv)
        self.pending_needs = self.latest_needs
        self.latest_auv_residual = np.zeros(2, dtype=np.float64)
        self.pending_auv_residual = np.zeros(2, dtype=np.float64)
        self.latest_auv_effectiveness = 1.0
        self.pending_auv_effectiveness = 1.0
        self.latest_sensor_disagreement = 0.0
        self.pending_sensor_disagreement = 0.0
        self._last_uplink_success = np.zeros(cfg.n_auv, dtype=bool)
        self._last_base_per = np.zeros(cfg.n_auv, dtype=np.float64)
        self.uav_pos_known = np.zeros(3, dtype=np.float64)
        self._last_fused_aerial_time = -1.0
        self._last_planned_waypoint: Optional[np.ndarray] = None
        self.need_bytes = 0.0
        self.evidence_bytes = 0.0
        self.need_deliveries = 0
        self.evidence_deliveries = 0
        self.slot_budget_ok = True
        super().__init__(cfg, aerial_config=aerial_config, seed=seed)

    def _air_fault(self, name: str, now: float) -> bool:
        if self.fault_profile in {"air_dual_cascade", "air_water_compound"}:
            if name == "visual_occlusion":
                return 30.0 <= now < 60.0
            if name == "rf_blackout":
                return 40.0 <= now < 70.0
            return False
        return super()._air_fault(name, now)

    def reset(self):
        obs = super().reset()
        self.need_bytes = 0.0
        self.evidence_bytes = 0.0
        self.need_deliveries = 0
        self.evidence_deliveries = 0
        self.slot_budget_ok = True
        self._last_fused_aerial_time = -1.0
        self._last_uplink_success = np.zeros(self.cfg.n_auv, dtype=bool)
        self._last_base_per = np.zeros(self.cfg.n_auv, dtype=np.float64)
        msg_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x4E454544]))
        self._ev_downlink_draws = msg_rng.random((self.cfg.max_steps, self.cfg.n_auv))
        self.latest_auv_residual = np.zeros(2, dtype=np.float64)
        self.pending_auv_residual = np.zeros(2, dtype=np.float64)
        self.latest_auv_effectiveness = 1.0
        self.pending_auv_effectiveness = 1.0
        self.latest_sensor_disagreement = 0.0
        self.pending_sensor_disagreement = 0.0
        self.latest_needs = DecisionNeeds(0.5, 0.5, 0.3, 0.0, 0.0, 0.0, (0.0,) * self.cfg.n_auv)
        self.pending_needs = self.latest_needs
        self.uav_pos_known = np.array([
            float(self.usv_pos[0]),
            float(self.usv_pos[1]),
            float(self.aerial_config.aerial.altitude),
        ], dtype=np.float64)
        self._last_planned_waypoint = self.uav_pos_known.copy()
        self.fusion = CrossDomainFusionHub(self.cfg, self.cached_target, self.cached_target_vel)
        self.uav_planner = DecisionValueUAVPlanner(
            self.cfg, self.aerial_config.aerial, self.aerial_config.radio
        )
        self.latest_evidence = self.fusion.step(
            0.0,
            acoustic_z=None,
            acoustic_sigma=0.5,
            aerial_obs=None,
            aerial_is_new=False,
            cached_auv=self.cached_auv,
            cached_auv_vel=self.cached_auv_vel,
            auv_residual_est=self.latest_auv_residual,
            auv_effectiveness_est=self.latest_auv_effectiveness,
            sensor_disagreement=self.latest_sensor_disagreement,
        )
        self.held_evidence = _evidence_packet(
            self.latest_evidence, self.fusion, self.cached_auv, include_needs=False, codec=self.evidence_codec
        )
        return obs

    def _causal_target_pos(self) -> np.ndarray:
        if self.spec.use_state_fusion and self.latest_evidence is not None:
            return self.latest_evidence.target_pos
        return self.cached_target

    def _causal_geometry(self, target: np.ndarray) -> Dict[str, float]:
        c = self.cfg
        rel = self.cached_auv - target[None, :]
        radii = np.linalg.norm(rel, axis=1)
        angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
        ordered = np.sort(angles)
        gaps = np.diff(np.r_[ordered, ordered[0] + 2.0 * math.pi])
        max_gap = float(np.max(gaps))
        radius_error = float(np.mean(np.abs(radii - c.desired_radius)))
        pair = self.cached_auv[:, None, :] - self.cached_auv[None, :, :]
        dist = np.linalg.norm(pair + np.eye(c.n_auv)[:, :, None] * 1e6, axis=2)
        min_pair = float(np.min(dist))
        radial_score = math.exp(-radius_error / max(c.radial_tolerance, 1e-6))
        gap_excess = max(0.0, max_gap / ideal_gap(c.n_auv) - 1.0)
        gap_score = math.exp(-1.35 * gap_excess)
        safety_score = min(1.0, min_pair / c.safety_distance)
        score = float(0.48 * radial_score + 0.42 * gap_score + 0.10 * safety_score)
        target_inside = bool(max_gap <= math.pi + 1e-8)
        stable = (
            max_gap <= c.capture_gap_multiplier * ideal_gap(c.n_auv)
            and radius_error <= c.radial_tolerance
            and target_inside
            and min_pair >= c.collision_distance
        )
        return {
            "max_gap": max_gap,
            "radius_error": radius_error,
            "min_pair": min_pair,
            "score": score,
            "target_inside": float(target_inside),
            "stable": float(stable),
        }

    def _escape_risk(self, geom: Dict[str, float]) -> float:
        if self.spec.name == "baseline":
            return super()._escape_risk(geom)
        return self._estimated_risk(geom, self._causal_target_pos())

    def _estimated_risk(self, geom: Dict[str, float], target: np.ndarray) -> float:
        centroid_offset = float(np.linalg.norm(target - np.mean(self.cached_auv, axis=0)))
        gap_risk = float(np.clip(geom["max_gap"] / (1.8 * ideal_gap(self.cfg.n_auv)), 0.0, 1.5))
        radial_risk = float(np.clip(geom["radius_error"] / (2.0 * self.cfg.radial_tolerance), 0.0, 1.5))
        return float(np.clip(0.45 * gap_risk + 0.35 * radial_risk + 0.20 * centroid_offset / 18.0, 0.0, 1.5))

    def causal_control_info(self) -> Dict[str, float]:
        target = self.cached_target
        if self.spec.use_state_fusion and self.held_evidence is not None:
            target = self.held_evidence.target_pos
        geom = self._causal_geometry(target)
        return {
            **geom,
            "risk": self._estimated_risk(geom, target),
            "aoi": float(np.mean(self.aoi)),
            "per": float(np.mean(self.per_ema)),
            "control_ratio": float(self.control_ratio),
            "current_displacement_x": 0.0,
            "current_displacement_y": 0.0,
        }

    def _link_stress(self) -> float:
        if not self.spec.use_usv_coopt:
            return 0.0
        mean_per = float(np.mean(self.per_ema))
        max_per = float(np.max(self.per_ema))
        mean_aoi = float(np.mean(self.aoi))
        max_aoi = float(np.max(self.aoi))
        return max(
            float(np.clip((mean_per - 0.30) / 0.24, 0.0, 1.0)),
            float(np.clip((max_per - 0.45) / 0.28, 0.0, 1.0)) if mean_per >= 0.27 else 0.0,
            float(np.clip((mean_aoi - 0.85) / 0.85, 0.0, 1.0)),
            float(np.clip((max_aoi - 1.45) / 1.35, 0.0, 1.0)),
        )

    def _prepare_air(self, domain: DomainConfig, now: float) -> None:
        if self.spec.name == "baseline":
            super()._prepare_air(domain, now)
            return
        settings = self.aerial_config
        if not settings.uav_enabled:
            return
        distance = float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0.0]))
        blackout = self._air_fault("rf_blackout", now)

        # USV plans UAV waypoint strictly from causal USV state and sends over RF.
        if self.spec.uav_mode == "follow":
            waypoint = np.r_[self.usv_pos.copy(), settings.aerial.altitude]
        else:
            # Replan every 2 control steps (1.0 s) to avoid needless RF/actuation chatter.
            if self.step_id % 2 == 0 or self._last_planned_waypoint is None:
                raw_wp = self.uav_planner.plan(
                    self.spec.uav_mode,
                    evidence=self.latest_evidence,
                    cached_auv=self.cached_auv,
                    usv_pos=self.usv_pos,
                    uav_pos_known=self.uav_pos_known,
                    needs=self.latest_needs,
                    coopt=self.spec.use_usv_coopt,
                    link_stress=self._link_stress(),
                )
                if self.spec.uav_mode == "decision_value" and self._last_planned_waypoint is not None:
                    prev_wp = self._last_planned_waypoint
                    u_sense = max(self.latest_needs.n_target, self.latest_needs.n_intent)
                    horiz_db = 5.0 if u_sense >= 0.42 else 7.5
                    dh = float(np.linalg.norm(raw_wp[:2] - prev_wp[:2]))
                    if dh < horiz_db:
                        xy_out = prev_wp[:2].copy()
                    else:
                        xy_out = 0.50 * raw_wp[:2] + 0.50 * prev_wp[:2]
                    z_out = float(raw_wp[2])
                    waypoint = np.array([xy_out[0], xy_out[1], z_out], dtype=np.float64)
                else:
                    waypoint = raw_wp
                self._last_planned_waypoint = waypoint.copy()
            else:
                waypoint = self._last_planned_waypoint.copy()

        self.radio.send(
            distance=distance,
            time=now,
            sampled_at=now,
            kind="uav_waypoint",
            source="usv",
            receiver="uav",
            payload={"waypoint": waypoint},
            blackout=blackout,
        )

        # Spatially local surface current at UAV's actual ground footprint center.
        uav_xy = self.uav.pos[:2].reshape(1, 2)
        surface_current = _current_at(self.cfg, uav_xy, domain, self.step_id)[0]
        exposure = self.uav.observe(
            self.target_pos,
            self.usv_pos,
            surface_current,
            now,
            occluded=self._air_fault("visual_occlusion", now),
        )
        self.camera_observation = exposure
        if exposure["time"] <= self._last_exposure_sent:
            return
        self._last_exposure_sent = exposure["time"]
        self.camera_observations += 1
        self.camera_detections += int(exposure["target"] is not None)
        self.radio.send(
            distance=distance,
            time=now,
            sampled_at=exposure["time"],
            kind="aerial_observation",
            source="uav",
            receiver="usv",
            payload=exposure,
            blackout=blackout,
        )

    def plan_usv(self, planner: str, drift: float, geom: Dict[str, float]) -> float:
        if self.spec.name == "baseline":
            return super().plan_usv(planner, drift, geom)

        causal_geom = self._causal_geometry(self._causal_target_pos())
        if not self.spec.use_usv_coopt or planner != "full_mpc" or self.latest_evidence is None:
            return super().plan_usv(planner, drift, causal_geom)

        c = self.cfg
        mean_per = float(np.mean(self.per_ema))
        mean_aoi = float(np.mean(self.aoi))
        link_stress = self._link_stress()
        # When acoustic links are already clean, fall back to strictly causal baseline USV planning
        # so clean-communication scenarios experience zero perturbation.
        if link_stress <= 1e-6:
            return super().plan_usv(planner, drift, causal_geom)

        ev = self.latest_evidence
        needs = self.latest_needs
        self.active_planner = planner

        # Strictly causal risk & aerial coverage confidence (never reads privileged geom/truth).
        est_geom = _estimated_geometry(self.cached_auv, ev.target_pos, c)
        centroid_offset = float(np.linalg.norm(ev.target_pos - np.mean(self.cached_auv, axis=0)))
        gap_risk = float(np.clip(est_geom["max_gap"] / (1.8 * ideal_gap(c.n_auv)), 0.0, 1.5))
        radial_risk = float(np.clip(est_geom["radius_error"] / (2.0 * c.radial_tolerance), 0.0, 1.5))
        causal_risk = float(np.clip(0.45 * gap_risk + 0.35 * radial_risk + 0.20 * centroid_offset / 18.0, 0.0, 1.5))
        target_speed_ratio = float(np.linalg.norm(ev.target_vel) / max(c.target_max_speed, 1e-6))
        self.planner_target_speed_history.append(target_speed_ratio)
        planning_risk = float(np.clip(causal_risk + 0.12 * target_speed_ratio + 0.08 * drift, 0.0, 1.5))

        # Aerial visual lock confidence: drops smoothly to 0 during occlusion or RF blackout.
        vis_fresh = math.exp(-ev.uav_target_age / 3.2) if ev.uav_target_age < 100.0 else 0.0
        pos_sigma = math.sqrt(max(float(np.trace(ev.target_cov)), 0.0))
        uav_vis_conf = float(np.clip(vis_fresh * np.clip(1.0 - max(0.0, pos_sigma - 1.0) / 3.5, 0.0, 1.0), 0.0, 1.0))

        # 1. Cross-domain work-conserving acoustic bandwidth allocation within [min, max].
        calm_relief = 0.85 * float(np.clip((ev.uav_calm_conf - 0.55) / 0.35, 0.0, 1.0))
        alloc_pressure = max(link_stress, calm_relief, 0.40 * float(np.clip(planning_risk, 0.0, 1.0)))
        self.control_ratio = float(np.clip(
            c.mpc_control_ratio_min + (c.mpc_control_ratio_max - c.mpc_control_ratio_min) * alloc_pressure,
            c.mpc_control_ratio_min,
            c.mpc_control_ratio_max,
        ))

        # 2. Keep standard replanning cadence (usv_update_period = 5) so obs["phase"]
        # and acoustic byte accounting stay strictly aligned with baseline full_mpc.
        remaining_budget = max(0.0, c.usv_movement_budget - self.usv_distance)
        remaining_steps = max(1, c.max_steps - self.step_id)
        self.usv_period = c.usv_update_period
        self.usv_period_history.append(float(self.usv_period))

        if self.step_id - self.last_usv_plan < self.usv_period:
            return self.control_ratio
        self.last_usv_plan = self.step_id

        # 3. Aerial-released USV candidate generation (need-weighted AUV centroid + shadow-clear + RLS lead).
        auv_needs = np.asarray(needs.auv_needs, dtype=np.float64)
        if len(auv_needs) != c.n_auv:
            auv_needs = np.zeros(c.n_auv, dtype=np.float64)
        auv_weights = 0.25 + 0.55 * auv_needs + 0.70 * self.per_ema + 0.35 * np.clip(self.aoi / 2.5, 0.0, 1.0)
        auv_weights = auv_weights / max(float(np.sum(auv_weights)), 1e-6)
        auv_weighted = np.sum(auv_weights[:, None] * self.cached_auv, axis=0)
        auv_mean = np.mean(self.cached_auv, axis=0)

        # Release USV from chasing target when UAV holds strong visual lock.
        target_anchor_w = 0.38 * (1.0 - 0.75 * uav_vis_conf)
        center = (1.0 - target_anchor_w) * auv_weighted + target_anchor_w * ev.target_pos
        delta_h = ev.delta_traj[min(c.prediction_horizon, len(ev.delta_traj) - 1)]
        lead_center = np.clip(center + 0.85 * delta_h, 3.0, c.arena_size - 3.0)

        base_offsets = np.array(
            [(x, y) for x in (-20.0, -10.0, 0.0, 10.0, 20.0) for y in (-20.0, -10.0, 0.0, 10.0, 20.0)],
            dtype=np.float64,
        )
        lead_offsets = np.array(
            [(x, y) for x in (-14.0, 0.0, 14.0) for y in (-14.0, 0.0, 14.0)],
            dtype=np.float64,
        )

        # Explicit shadow-avoidance candidates pushed radially away from known bathymetric shadow centers.
        shadow_centers = np.array([[68.0, 118.0], [138.0, 76.0]], dtype=np.float64)
        shadow_escape_pts = []
        for anchor_pt in (auv_weighted, lead_center):
            dists = np.linalg.norm(shadow_centers - anchor_pt[None, :], axis=1)
            sc_idx = int(np.argmin(dists))
            away_vec = anchor_pt - shadow_centers[sc_idx]
            norm_a = float(np.linalg.norm(away_vec))
            u_away = away_vec / norm_a if norm_a > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
            for push in (16.0, 28.0):
                shadow_escape_pts.append(np.clip(anchor_pt + push * u_away, 3.0, c.arena_size - 3.0))

        candidates = np.concatenate([
            np.clip(center[None, :] + base_offsets, 3.0, c.arena_size - 3.0),
            np.clip(lead_center[None, :] + lead_offsets, 3.0, c.arena_size - 3.0),
            np.asarray(shadow_escape_pts, dtype=np.float64),
            np.clip(auv_weighted[None, :], 3.0, c.arena_size - 3.0),
            np.clip(auv_mean[None, :], 3.0, c.arena_size - 3.0),
            self.usv_pos[None, :],
        ], axis=0)
        stay_index = len(candidates) - 1
        baseline_count = len(base_offsets)

        # 4. Evaluate joint air-surface-subsea objective along causal RLS trajectory.
        rf_range = float(self.aerial_config.radio.range_m)
        uav_anchor_xy = self.uav_pos_known[:2] if uav_vis_conf > 0.2 else ev.target_pos
        horizon = max(1, int(c.prediction_horizon))
        budget_scarcity = float(np.clip(22.0 / max(remaining_budget, 4.0), 0.35, 3.0))

        raw_feats = np.zeros((len(candidates), 7), dtype=np.float64)
        for idx, cand in enumerate(candidates):
            move = float(np.linalg.norm(cand - self.usv_pos))
            fim = self._fim(cand, self.cached_auv)
            cur_links = self._prospective_link_quality(cand, self.cached_auv)
            need_fresh_now = float(np.dot(auv_weights, cur_links))
            worst_fresh_now = float(np.min(cur_links))

            # Multi-step RLS-guided formation & link rollout.
            pred_auv = self.cached_auv.copy()
            fut_need_fresh = 0.0
            fut_worst_fresh = 0.0
            fut_form = 0.0
            for h in range(1, horizon + 1):
                pred_target = ev.target_pos + ev.delta_traj[min(h, len(ev.delta_traj) - 1)]
                rel_now = pred_auv - pred_target[None, :]
                angles = np.mod(np.arctan2(rel_now[:, 1], rel_now[:, 0]), 2.0 * math.pi)
                order = np.argsort(angles)
                unwrapped = np.unwrap(angles[order])
                anchor_ang = float(np.median(unwrapped - np.arange(c.n_auv) * ideal_gap(c.n_auv)))
                desired_angles = anchor_ang + np.arange(c.n_auv) * ideal_gap(c.n_auv)
                desired = np.zeros_like(pred_auv)
                desired[order] = pred_target + c.desired_radius * np.stack(
                    [np.cos(desired_angles), np.sin(desired_angles)], axis=1
                )
                links_h = self._prospective_link_quality(cand, pred_auv)
                resp = 0.055 + 0.285 * links_h
                pred_auv = pred_auv + resp[:, None] * (desired - pred_auv)
                rel = pred_auv - pred_target[None, :]
                rr = np.linalg.norm(rel, axis=1)
                fut_need_fresh += float(np.dot(auv_weights, links_h))
                fut_worst_fresh += float(np.min(links_h))
                fut_form -= 0.25 * float(np.mean(np.abs(rr - c.desired_radius))) / c.desired_radius
            fut_need_fresh /= horizon
            fut_worst_fresh /= horizon
            fut_form /= horizon

            # Air-surface RF link margin penalty (soft knee at 0.68 * rf_range).
            rf_dist = float(np.linalg.norm(cand - uav_anchor_xy))
            rf_pen = max(0.0, rf_dist - 0.68 * rf_range) / max(0.32 * rf_range, 1.0)
            move_pen = (move / 24.0) * budget_scarcity

            raw_feats[idx] = (
                need_fresh_now,
                worst_fresh_now,
                fut_need_fresh,
                fut_worst_fresh,
                fim,
                fut_form,
                -(0.35 * rf_pen + 0.12 * move_pen),
            )

        # Normalize FIM & rollout formation cleanly; keep link probabilities in natural [0, 1] scale!
        fim_med = float(np.median(raw_feats[:, 4]))
        fim_std = float(np.std(raw_feats[:, 4])) + 1e-6
        fim_norm = np.clip((raw_feats[:, 4] - fim_med) / fim_std, -3.0, 3.0)

        form_med = float(np.median(raw_feats[:, 5]))
        form_std = float(np.std(raw_feats[:, 5])) + 1e-6
        form_norm = np.clip((raw_feats[:, 5] - form_med) / form_std, -3.0, 3.0)

        # Effective forecast confidence lifted by causal UAV visual lock!
        acoustic_conf = float(np.clip(math.exp(-mean_aoi / 2.2) * (1.0 - mean_per), 0.0, 1.0))
        eff_conf = max(acoustic_conf, 0.85 * uav_vis_conf)

        # When UAV locks target, relax FIM weight and focus USV directly on acoustic freshness & shadow escape.
        w_fim = 0.055 * (1.0 - 0.65 * uav_vis_conf) + 0.045 * (1.0 - eff_conf)
        w_link = 1.0 + 0.80 * link_stress
        scores = (
            w_link * (1.05 * raw_feats[:, 0] + 0.95 * raw_feats[:, 1] + 0.85 * raw_feats[:, 2] + 0.75 * raw_feats[:, 3])
            + w_fim * fim_norm
            + 0.06 * eff_conf * form_norm
            + raw_feats[:, 6]
        )

        best_idx = int(np.argmax(scores))
        fim_idx = int(np.argmax(raw_feats[:baseline_count, 4]))

        # Only fall back toward FIM when BOTH acoustic AND aerial confidence collapse (double-blind safety).
        double_blind = eff_conf < 0.28
        if double_blind:
            desired_usv = 0.72 * candidates[fim_idx] + 0.28 * candidates[best_idx]
        else:
            stay_link = raw_feats[stay_index, 0] + 0.7 * raw_feats[stay_index, 1]
            best_link = raw_feats[best_idx, 0] + 0.7 * raw_feats[best_idx, 1]
            if link_stress < 0.18 and (best_link - stay_link) < 0.012 and raw_feats[stay_index, 1] > 0.88:
                desired_usv = self.usv_pos.copy()
            else:
                coopt_gain = float(np.clip(0.35 + 0.50 * max(uav_vis_conf, link_stress), 0.28, 0.85))
                desired_usv = (1.0 - coopt_gain) * candidates[fim_idx] + coopt_gain * candidates[best_idx]

        self.full_mpc_fallback_active = double_blind
        self.full_mpc_fallback_history.append(float(double_blind))
        self.full_mpc_residual_history.append(float(not double_blind))
        self.full_mpc_terminal_link_history.append(0.0)
        self.usv_waypoint = desired_usv.copy()
        self._advance_usv(
            self.usv_waypoint,
            budget_paced=(planner == "full_mpc" and c.mpc_budget_pacing),
            urgency=planning_risk,
        )
        return self.control_ratio

    def _communicate(self, domain: DomainConfig) -> None:
        if self.spec.name == "baseline":
            super()._communicate(domain)
            return
        # Strictly causal version of PursuitEnv._communicate: priority retransmission
        # uses only cached telemetry (per_ema, aoi, cached_auv, cached_target, and optional
        # causal auv_needs) — NEVER ground-truth base_per or privileged auv_pos.
        c = self.cfg
        distances = np.linalg.norm(self.auv_pos - self.usv_pos, axis=1)
        acoustic = np.clip((distances / c.acoustic_range) ** 2, 0.0, 0.62)
        midpoint = 0.5 * (self.auv_pos + self.usv_pos[None, :])
        shadow_centers = np.array([[68.0, 118.0], [138.0, 76.0]])
        shadow_distance = np.linalg.norm(midpoint[:, None, :] - shadow_centers[None, :, :], axis=2)
        shadow = np.max(np.exp(-0.5 * (shadow_distance / 24.0) ** 2), axis=1)
        temporal_fade = 0.5 + 0.5 * math.sin(0.11 * self.step_id + 0.4 * self.seed)
        base_per = np.clip(
            domain.packet_loss + acoustic + domain.channel_shadow * shadow * temporal_fade,
            0.0,
            0.96,
        )
        packet_capacity = int((c.total_bandwidth * c.dt * self.control_ratio) / max(c.control_packet_bytes, 1.0))
        attempts_per_step = min(c.max_retransmissions, packet_capacity // max(c.n_auv, 1))
        attempt_budget = np.full(c.n_auv, attempts_per_step, dtype=np.int64)
        priority_extras = 0
        if (
            self.active_planner == "full_mpc"
            and c.mpc_priority_retransmission
            and packet_capacity > 0
            and (
                float(np.mean(self.per_ema)) >= c.mpc_priority_per_threshold
                or float(np.max(self.aoi)) >= c.mpc_priority_aoi_threshold
            )
        ):
            remaining = max(0, packet_capacity - int(np.sum(attempt_budget)))
            rel = self.cached_auv - self.cached_target[None, :]
            radii = np.linalg.norm(rel, axis=1)
            angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
            order = np.argsort(angles)
            sorted_angles = angles[order]
            gaps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2.0 * math.pi])
            angular_pressure = np.zeros(c.n_auv, dtype=np.float64)
            for rank, index in enumerate(order):
                angular_pressure[index] = max(gaps[rank - 1], gaps[rank])
            angular_pressure = np.clip(angular_pressure / max(ideal_gap(c.n_auv), 1e-6) - 0.75, 0.0, 1.5) / 1.5
            radial_pressure = np.clip(np.abs(radii - c.desired_radius) / max(2.0 * c.radial_tolerance, 1e-6), 0.0, 1.0)
            geometry_priority = 0.62 * angular_pressure + 0.38 * radial_pressure
            est_dist = np.linalg.norm(self.cached_auv - self.usv_pos[None, :], axis=1)
            est_ac_loss = np.clip((est_dist / c.acoustic_range) ** 2, 0.0, 0.62)
            causal_per_est = np.clip(0.68 * self.per_ema + 0.32 * est_ac_loss, 0.0, 0.96)
            need_term = np.zeros(c.n_auv, dtype=np.float64)
            if self.spec.use_need_feedback:
                need_vec = np.asarray(self.latest_needs.auv_needs, dtype=np.float64)
                if len(need_vec) == c.n_auv:
                    need_term = 0.45 * need_vec
            priority_score = (
                0.52 * self.per_ema
                + 0.18 * np.clip(self.aoi / 3.0, 0.0, 1.0)
                + 0.30 * causal_per_est
                + max(0.0, c.mpc_geometry_priority_weight) * geometry_priority
                + need_term
            )
            if self.spec.use_usv_coopt and (
                float(np.mean(self.per_ema)) >= 0.30
                or (float(np.max(self.per_ema)) >= 0.45 and float(np.mean(self.per_ema)) >= 0.27)
            ):
                base_slots = min(1, packet_capacity // max(c.n_auv, 1))
                attempt_budget = np.full(c.n_auv, base_slots, dtype=np.int64)
                remaining = max(0, packet_capacity - int(np.sum(attempt_budget)))
                p_loss_est = np.clip(causal_per_est, 0.08, 0.95)
                auv_value = 0.40 + 0.55 * priority_score
                while remaining > 0:
                    best_i = -1
                    best_gain = -1.0
                    for i in range(c.n_auv):
                        if attempt_budget[i] >= c.max_retransmissions:
                            continue
                        # Marginal delivery gain of adding one more attempt to AUV i.
                        marg_p = (p_loss_est[i] ** int(attempt_budget[i])) * (1.0 - p_loss_est[i])
                        gain = float(marg_p * auv_value[i])
                        if gain > best_gain:
                            best_gain = gain
                            best_i = i
                    if best_i < 0:
                        break
                    attempt_budget[best_i] += 1
                    remaining -= 1
                    priority_extras += 1
            else:
                priority_order = list(np.argsort(-priority_score))
                while remaining > 0:
                    assigned = False
                    for index in priority_order:
                        if attempt_budget[index] >= c.max_retransmissions:
                            continue
                        attempt_budget[index] += 1
                        remaining -= 1
                        priority_extras += 1
                        assigned = True
                        if remaining <= 0:
                            break
                    if not assigned:
                        break
        if self.active_planner == "full_mpc":
            self.full_mpc_priority_extra_history.append(float(priority_extras))
        step_packet_attempts = 0
        any_success = False
        noisy_targets = []
        uplink_success = np.zeros(c.n_auv, dtype=bool)
        self.aoi += c.dt
        if int(np.sum(attempt_budget)) <= 0:
            self.per_ema = 0.90 * self.per_ema + 0.10
        for i in range(c.n_auv):
            burst_draw = self.channel_draws[self.step_id, i, 0, 0]
            if self.burst_state[i]:
                self.burst_state[i] = burst_draw < (0.52 + 0.40 * domain.burst_loss)
            else:
                self.burst_state[i] = burst_draw < 0.08 * domain.burst_loss
            per = min(0.98, base_per[i] + (0.52 if self.burst_state[i] else 0.0))
            success = False
            for attempt in range(int(attempt_budget[i])):
                lost = self.channel_draws[self.step_id, i, attempt, 1] < per
                self.packet_attempts += 1
                step_packet_attempts += 1
                self.packet_losses += int(lost)
                self.per_ema[i] = 0.92 * self.per_ema[i] + 0.08 * float(lost)
                if not lost:
                    success = True
                    break
            uplink_success[i] = success
            if success:
                elapsed = max(c.dt, float(self.aoi[i]))
                fault = self.sensor_fault_draws[self.step_id, i] < domain.sensor_fault
                noise_scale = domain.localization_noise * (5.0 if fault else 1.0)
                bias = np.array([domain.localization_bias_x, domain.localization_bias_y])
                observed_auv = self.auv_pos[i] + bias + noise_scale * self.sensor_auv_noise[self.step_id, i]
                if self.active_planner == "full_mpc" and c.mpc_robust_information_filter:
                    predicted_auv = self.cached_auv[i] + self.cached_auv_vel[i] * elapsed
                    innovation_limit = max(0.0, c.mpc_innovation_slack) + 1.25 * c.auv_max_speed * elapsed
                    innovation = _clip_norm_np((observed_auv - predicted_auv)[None, :], innovation_limit)[0]
                    observed_auv = predicted_auv + innovation
                observed_velocity = (observed_auv - self.cached_auv[i]) / elapsed
                observed_velocity = _clip_norm_np(observed_velocity[None, :], 1.25 * c.auv_max_speed)[0]
                self.cached_auv_vel[i] = 0.78 * self.cached_auv_vel[i] + 0.22 * observed_velocity
                self.cached_auv[i] = observed_auv
                noisy_targets.append(
                    self.target_pos + 0.55 * bias + noise_scale * self.sensor_target_noise[self.step_id, i]
                )
                self.aoi[i] = distances[i] / 1500.0 + 0.10 + self.sensor_aoi_jitter[self.step_id, i]
                any_success = True
        self.target_measurement_age += 1
        if any_success and noisy_targets:
            target_samples = np.asarray(noisy_targets, dtype=np.float64)
            measurement = np.mean(target_samples, axis=0)
            if self.active_planner == "full_mpc" and c.mpc_robust_information_filter and len(target_samples) >= 2:
                coordinate_median = np.median(target_samples, axis=0)
                residual = np.linalg.norm(target_samples - coordinate_median[None, :], axis=1)
                mad = float(np.median(residual))
                huber_radius = max(0.75, 2.5 * mad)
                weights = np.minimum(1.0, huber_radius / np.maximum(residual, 1e-6))
                measurement = np.sum(weights[:, None] * target_samples, axis=0) / max(float(np.sum(weights)), 1e-6)
                target_prediction = self.cached_target + self.cached_target_vel * c.dt
                target_innovation_limit = max(0.0, c.mpc_innovation_slack) + 1.35 * c.target_max_speed * c.dt
                measurement = target_prediction + _clip_norm_np(
                    (measurement - target_prediction)[None, :], target_innovation_limit
                )[0]
            self.prev_cached_target = self.cached_target.copy()
            self.cached_target = 0.68 * measurement + 0.32 * self.cached_target
            velocity = (self.cached_target - self.prev_cached_target) / max(c.dt, 1e-6)
            self.cached_target_vel = 0.72 * self.cached_target_vel + 0.28 * velocity
            self.last_target_measurement = measurement.copy()
            self.target_measurement_age = 0
        self.last_control_bytes_step = step_packet_attempts * c.control_packet_bytes
        self.control_bytes += self.last_control_bytes_step
        self._last_uplink_success = uplink_success
        self._last_base_per = base_per

    def step(
        self,
        command: np.ndarray,
        domain: DomainConfig,
        planner: str,
        drift: float,
        learning_active: float = 0.0,
    ):
        if self.spec.name == "baseline":
            return super().step(command, domain, planner, drift, learning_active)

        prev_learning_bytes = self.learning_bytes
        slot_step = self.step_id
        obs, reward, done, _ = super().step(command, domain, planner, drift, learning_active)
        replanned = self.last_usv_plan == slot_step
        now = self.step_id * self.cfg.dt

        slot_cap = self.cfg.total_bandwidth * self.cfg.dt
        spare = max(0.0, slot_cap - self.last_control_bytes_step)
        actual_extra = 0.0

        # These telemetry fields describe the shared controller. Their epoch is
        # complete only when the corresponding base uplink arrived from each AUV.
        if np.all(self._last_uplink_success):
            self.latest_auv_residual = self.pending_auv_residual.copy()
            self.latest_auv_effectiveness = float(self.pending_auv_effectiveness)
            self.latest_sensor_disagreement = float(self.pending_sensor_disagreement)

        needs_delivered_count = 0
        if self.spec.use_need_feedback:
            # Encode DecisionNeeds into strict 10-byte wire format (<= 12 B NEED_PACKET_BYTES).
            need_wire = encode_needs_bytes(
                self.pending_needs.n_target,
                self.pending_needs.n_intent,
                self.pending_needs.n_current,
                self.pending_needs.regret_target,
                self.pending_needs.regret_intent,
                self.pending_needs.regret_current,
                self.pending_needs.auv_needs,
            )
            self._last_needs_wire = need_wire
            decoded_pending = DecisionNeeds(*decode_needs_bytes(need_wire))
            delivered_auv_needs = list(self.latest_needs.auv_needs)
            delivered = 0
            for i in range(self.cfg.n_auv):
                if spare < NEED_PACKET_BYTES - 1e-9:
                    break
                spare -= NEED_PACKET_BYTES
                actual_extra += NEED_PACKET_BYTES
                self.need_bytes += NEED_PACKET_BYTES
                if self._last_uplink_success[i]:
                    delivered_auv_needs[i] = decoded_pending.auv_needs[i]
                    delivered += 1
            self.need_deliveries += delivered
            needs_delivered_count = delivered
            # Partial deliveries update only the sending AUV's priority.
            aggregate = decoded_pending if delivered == self.cfg.n_auv else self.latest_needs
            self.latest_needs = replace(aggregate, auv_needs=tuple(delivered_auv_needs))

        needs_evidence_link = (
            self.spec.use_state_fusion
            or self.spec.use_intent
            or self.spec.use_current_prior
            or self.spec.use_attrib_gate
        )
        ev_bytes = float(self.evidence_packet_bytes)
        ev_budget_ok = needs_evidence_link and spare >= ev_bytes - 1e-9
        if ev_budget_ok:
            spare -= ev_bytes
            actual_extra += ev_bytes
            self.evidence_bytes += ev_bytes

        # Ensure learning_bytes + extra_bytes + control_bytes <= slot_cap.
        step_learning = self.learning_bytes - prev_learning_bytes
        max_learning = max(0.0, spare)
        if step_learning > max_learning:
            self.learning_bytes = prev_learning_bytes + max_learning
            step_learning = max_learning
        if self.last_control_bytes_step + actual_extra + step_learning > slot_cap + 1e-6:
            self.slot_budget_ok = False
        self.last_control_bytes_step += actual_extra
        self.control_bytes += actual_extra

        # Consume arrived RF aerial observation strictly causally on USV.
        aerial_obs = self.aerial_observation
        aerial_is_new = (
            aerial_obs is not None
            and float(aerial_obs["time"]) > self._last_fused_aerial_time + 1e-9
        )
        if aerial_is_new:
            self._last_fused_aerial_time = float(aerial_obs["time"])
            self.uav_pos_known = np.asarray(aerial_obs["sensor_pos"], dtype=np.float64).copy()

        acoustic_z = self.last_target_measurement.copy() if self.target_measurement_age == 0 else None
        acoustic_sigma = float(np.clip(0.35 + 1.2 * float(np.mean(self.per_ema)), 0.30, 1.80))

        self.latest_evidence = self.fusion.step(
            now,
            acoustic_z=acoustic_z,
            acoustic_sigma=acoustic_sigma,
            aerial_obs=aerial_obs,
            aerial_is_new=aerial_is_new,
            cached_auv=self.cached_auv,
            cached_auv_vel=self.cached_auv_vel,
            auv_residual_est=self.latest_auv_residual,
            auv_effectiveness_est=self.latest_auv_effectiveness,
            sensor_disagreement=self.latest_sensor_disagreement,
        )

        # Scheme 1B ("48b"): target/intent sensitivity stays local on the USV after AUV need delivery.
        if (
            self.spec.use_need_feedback
            and self.evidence_codec == "48b"
            and needs_delivered_count == self.cfg.n_auv
        ):
            self.latest_needs = merge_usv_local_needs(
                self.latest_needs,
                self.latest_evidence,
                self.fusion,
                self.cached_auv,
                self.cached_auv_vel,
                self.latest_auv_residual,
                self.aoi,
                self.per_ema,
                self.cfg,
            )

        # One broadcast of real serialized bytes, independent receptions per physical link.
        if ev_budget_ok:
            ev_wire = encode_evidence(
                self.latest_evidence,
                self.fusion,
                self.cached_auv,
                include_needs=self.spec.use_need_feedback,
                codec=self.evidence_codec,
            )
            self._last_evidence_wire = ev_wire
            if np.count_nonzero(
                self._ev_downlink_draws[slot_step] >= self._last_base_per
            ) >= EVIDENCE_MIN_RECEIVERS:
                self.held_evidence = decode_evidence(ev_wire, codec=self.evidence_codec)
                self.evidence_deliveries += 1
            elif self.held_evidence is not None:
                self.held_evidence = _advance_stale_evidence(self.held_evidence, self.cfg.dt, self.cfg.arena_size)
        elif self.held_evidence is not None:
            self.held_evidence = _advance_stale_evidence(self.held_evidence, self.cfg.dt, self.cfg.arena_size)

        if self.spec.use_state_fusion:
            # USV planning sees USV-local latest_evidence; AUV observation receives delivered held_evidence.
            self.cached_target = self.latest_evidence.target_pos.copy()
            self.cached_target_vel = self.latest_evidence.target_vel.copy()
            if self.held_evidence is not None:
                obs["target_pos"] = self.held_evidence.target_pos.astype(np.float32).copy()
                obs["target_vel"] = self.held_evidence.target_vel.astype(np.float32).copy()

        return obs, reward, done, self.causal_control_info()


class TriLoopController(AdaptiveController):
    """Causal CAMPE subclass driven by USV CausalEvidence."""

    def __init__(
        self,
        cfg: SimConfig,
        method: str,
        checkpoint: Path,
        spec: TriLoopSpec,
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
        self.evidence: Optional[CausalEvidence] = None
        self.latest_needs: Optional[DecisionNeeds] = None
        self.last_gate_multiplier: float = 1.0
        self.last_current_beta: float = 0.0
        self.uav_eff_ema: float = 1.0

    def set_evidence(self, evidence: CausalEvidence, needs: Optional[DecisionNeeds] = None) -> None:
        self.evidence = evidence
        self.latest_needs = needs

    def _apply_soft_current_prior(self, evidence: Optional[CausalEvidence]) -> None:
        if not self.spec.use_current_prior or evidence is None:
            self.last_current_beta = 0.0
            return
        cur_mag = float(np.linalg.norm(evidence.current_est))
        effect_hat = float(np.mean(self.effectiveness_ensemble))
        # When UAV measures a strong current (> 1.35 m/s), CAMPE's 1.60 m/s residual clip
        # biases effect_hat downward; use the unclipped UAV-consistent effectiveness estimate.
        eff_for_gate = max(effect_hat, self.uav_eff_ema) if cur_mag > 1.35 else min(effect_hat, self.uav_eff_ema)
        g_healthy = float(np.clip(1.0 - max(0.0, (1.0 - eff_for_gate) - 0.08) / 0.16, 0.0, 1.0))
        res_mean = np.mean(self.residual_ensemble, axis=0)
        diff_cur = float(np.linalg.norm(evidence.current_est - res_mean))
        raw_beta = float(np.clip(0.18 + 0.50 * np.clip((diff_cur - 0.15) / 0.75, 0.0, 1.0), 0.0, 0.65))
        beta = float(evidence.current_trust * evidence.current_freshness * g_healthy * raw_beta)
        self.last_current_beta = beta
        if beta > 1e-4:
            self.residual_ensemble = (1.0 - beta) * self.residual_ensemble + beta * evidence.current_est[None, :]

    def _compute_causal_attrib_gate(self, obs: Dict[str, np.ndarray]) -> Tuple[float, float]:
        ev = self.evidence
        if ev is None:
            return 1.0, 1.0
        comm_p = float(np.clip(0.65 * float(np.mean(obs["per"])) + 0.10 * float(np.mean(obs["aoi"])), 0.0, 1.0))
        bias_p = float(np.clip(ev.acoustic_bias_norm / 2.5, 0.0, 1.0))
        disturb_p = max(comm_p, self.sensor_disagreement_score, bias_p)
        if ev.uav_phys_shift > 0.30:
            need_boost = 1.0
            if self.spec.use_need_feedback and self.latest_needs is not None:
                need_boost = 0.70 + 0.65 * max(self.latest_needs.n_intent, self.latest_needs.n_current)
            gate = float(np.clip(1.0 + 1.35 * need_boost * ev.uav_recent_shift, 0.3, 2.50))
            return gate, gate
        rate_mult = float(np.clip(1.0 - 0.65 * ev.uav_calm_conf * comm_p, 0.30, 1.0))
        weight_mult = float(np.clip(1.0 - 0.82 * ev.uav_calm_conf * disturb_p, 0.15, 1.0))
        return rate_mult, weight_mult

    def _robust_observation(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if not self.spec.use_attrib_gate or self.evidence is None or self.evidence.uav_maneuver_conf <= 0.05:
            return super()._robust_observation(obs)
        prev_pressure = self.maneuver_pressure_score
        filtered = super()._robust_observation(obs)
        if self.last_obs is not None and self.robust_target_vel is not None:
            mean_aoi = float(np.mean(obs["aoi"]))
            mean_per = float(np.mean(obs["per"]))
            acoustic_rel = math.exp(-mean_aoi / 2.6) * (1.0 - mean_per) ** 1.15
            eff_rel = max(acoustic_rel, self.evidence.uav_maneuver_conf)
            previous_velocity = np.asarray(self.last_obs["target_vel"], dtype=np.float64)
            velocity_change = float(np.linalg.norm(
                self.robust_target_vel - previous_velocity
            )) / max(self.cfg.target_max_speed, 1e-6)
            raw_pressure = float(np.clip((velocity_change - 0.025) / 0.22, 0.0, 1.0)) * eff_rel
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
        if not self.spec.use_attrib_gate or self.evidence is None or self.evidence.uav_maneuver_conf <= 0.05:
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
        mean_aoi = float(np.mean(obs["aoi"]))
        mean_per = float(np.mean(obs["per"]))
        ac_rel = math.exp(-mean_aoi / 1.8) * (1.0 - mean_per) ** 1.35
        ac_fresh = float(np.clip((1.55 - mean_aoi) / 1.25, 0.0, 1.0))
        eff_rel = max(ac_rel, self.evidence.uav_maneuver_conf)
        eff_fresh = max(ac_fresh, self.evidence.uav_maneuver_conf)
        raw_score = float(np.clip(persistent_change * coherence * eff_rel * eff_fresh, 0.0, 1.0))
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
        if not self.spec.use_intent or self.evidence is None:
            return super()._formation_guard_action(obs, use_mode_priors=use_mode_priors)
        cfg = self.cfg
        own = np.asarray(obs["self_pos"], dtype=np.float64)
        target = np.asarray(obs["target_pos"], dtype=np.float64)
        mean_aoi = float(np.mean(obs["aoi"]))
        mean_per = float(np.mean(obs["per"]))
        if self.spec.use_usv_coopt and mean_per >= 0.32:
            tgt_speed_ratio = min(1.0, float(np.linalg.norm(self.evidence.target_vel)) / max(cfg.target_max_speed, 1e-6))
            eff_aoi = max(mean_aoi, 0.50 * self.evidence.uav_maneuver_conf + 0.35 * tgt_speed_ratio)
            lead_time = float(np.clip(0.75 + 1.10 * eff_aoi, 0.65, 2.0))
        else:
            lead_time = float(np.clip(0.75 + 1.10 * mean_aoi, 0.65, 2.0))
        incoherent_manoeuvre = float(np.clip(
            self.maneuver_pressure_score
            * (1.0 - self.kinematic_coherence_score)
            * (1.0 - 0.85 * self.sensor_disagreement_score),
            0.0,
            1.0,
        ))
        # When intent_confidence is low, preserve legacy damping of lead_time under deception.
        lead_time *= 1.0 - 0.45 * (1.0 - self.evidence.intent_confidence) * incoherent_manoeuvre
        delta_future = _interp_delta(self.evidence.delta_traj, lead_time, cfg.dt)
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
        if not self.spec.use_intent or self.evidence is None:
            return super()._score_candidates(candidates, obs, info)
        cfg = self.cfg
        device = self.device
        cand = torch.as_tensor(candidates, dtype=torch.float32, device=device)
        own = torch.as_tensor(obs["self_pos"], dtype=torch.float32, device=device)
        vel = torch.as_tensor(obs["auv_vel"], dtype=torch.float32, device=device)
        target = torch.as_tensor(obs["target_pos"], dtype=torch.float32, device=device)
        delta_traj = torch.as_tensor(self.evidence.delta_traj, dtype=torch.float32, device=device)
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
        if self.spec.name == "baseline":
            return super().act(obs, info)
        action = super().act(obs, info)
        if self.spec.use_attrib_gate and self.evidence is not None:
            ev = self.evidence
            comm_p = float(np.clip(
                0.65 * float(np.mean(obs["per"])) + 0.10 * float(np.mean(obs["aoi"])),
                0.0,
                1.0,
            ))
            bias_p = float(np.clip(ev.acoustic_bias_norm / 2.5, 0.0, 1.0))
            disturb_p = max(comm_p, self.sensor_disagreement_score, bias_p)
            est_rad = float(np.mean(np.abs(
                np.linalg.norm(np.asarray(obs["team_pos"], dtype=np.float64) - ev.target_pos[None, :], axis=1)
                - self.cfg.desired_radius
            )))
            ring_ok = est_rad < 1.15 * self.cfg.radial_tolerance
            if ev.uav_calm_conf > 0.65 and disturb_p > 0.16 and ring_ok:
                self.update_weight *= max(0.10, 1.0 - 0.88 * ev.uav_calm_conf)
                self.learning_active = float(self.update_weight > 0.12)
            elif ev.uav_calm_conf > 0.78 and ev.uav_phys_shift < 0.10 and ring_ok:
                self.update_weight *= 0.38
                self.learning_active = float(self.update_weight > 0.12)
            elif ev.uav_recent_shift > 0.18:
                need_scale = 1.0
                if self.spec.use_need_feedback and self.latest_needs is not None:
                    need_scale = 0.75 + 0.60 * max(self.latest_needs.n_intent, self.latest_needs.n_current)
                self.update_weight = float(min(0.95, self.update_weight * (1.0 + 0.45 * need_scale * ev.uav_recent_shift)))
                self.learning_active = float(self.update_weight > 0.12)
        return action

    def feedback(
        self,
        obs: Dict[str, np.ndarray],
        next_obs: Dict[str, np.ndarray],
        action: np.ndarray,
        next_info: Dict[str, float],
        next_evidence: Optional[CausalEvidence] = None,
    ) -> None:
        if self.spec.name == "baseline" or not (self.spec.use_current_prior or self.spec.use_attrib_gate):
            super().feedback(obs, next_obs, action, next_info)
            return

        if next_evidence is not None:
            self.evidence = next_evidence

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
            if (
                self.spec.use_current_prior
                and self.evidence is not None
                and self.evidence.current_freshness > 0.30
                and self.evidence.current_trust > 0.50
            ):
                proj_uav = np.sum((observed_velocity[valid] - self.evidence.current_est[None, :]) * action[valid], axis=1)
                eff_uav_obs = float(np.clip(np.median(proj_uav / denominator), 0.35, 1.25))
                self.uav_eff_ema = 0.84 * self.uav_eff_ema + 0.16 * eff_uav_obs
                # Prevent CAMPE's 1.60 m/s residual clip from hallucinating thruster faults in strong currents.
                if float(np.linalg.norm(self.evidence.current_est)) > 1.40 and self.uav_eff_ema > 0.85:
                    effect_observation = eff_uav_obs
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
            self._compute_causal_attrib_gate(next_obs)
            if self.spec.use_attrib_gate
            else (1.0, 1.0)
        )
        self.last_gate_multiplier = rate_mult
        rates = np.clip(rates * rate_mult, 0.0, 0.95)

        for i, rate in enumerate(rates):
            jitter = self.rng.normal(0.0, 0.015, 2)
            self.residual_ensemble[i] = (1.0 - rate) * self.residual_ensemble[i] + rate * (robust_residual + jitter)
            self.effectiveness_ensemble[i] = (1.0 - rate) * self.effectiveness_ensemble[i] + rate * effect_observation

        # Channel B: thruster-health-gated soft current prior (never erases thruster compensation).
        self._apply_soft_current_prior(self.evidence)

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


def run_triloop_episode(
    root: Path,
    cfg: SimConfig,
    method_key: str,
    scenario: str,
    seed: int,
    *,
    planner: str = "full_mpc",
    backbone: str = "td3",
    strength: float = 1.0,
    device: Optional[str] = None,
    aerial_config: Optional[LegacyAerialConfig] = None,
    fault_profile: str = "none",
    evidence_codec: str = DEFAULT_EVIDENCE_CODEC,
) -> Dict[str, Any]:
    """Run one matched causal tri-domain episode."""
    if method_key not in TRI_METHODS:
        raise ValueError(f"Unknown tri-loop method: {method_key}")
    if fault_profile not in FAULT_PROFILES:
        raise ValueError(f"Unknown fault_profile: {fault_profile}")
    spec = TRI_METHODS[method_key]
    if aerial_config is not None:
        settings = aerial_config
    elif fault_profile in {"visual_occlusion", "rf_blackout"}:
        settings = replace(LegacyAerialConfig(), fault=fault_profile)
    else:
        settings = LegacyAerialConfig()
    env_fault = fault_profile if fault_profile in {"air_dual_cascade", "air_water_compound"} else "none"
    env = TriLoopEnv(
        cfg,
        spec=spec,
        aerial_config=settings,
        seed=seed,
        fault_profile=env_fault,
        evidence_codec=evidence_codec,
    )
    obs = env.reset()
    info = _initial_info(env) if spec.name == "baseline" else env.causal_control_info()
    controller = TriLoopController(
        cfg=cfg,
        method="campe",
        checkpoint=checkpoint_path(root, backbone, cfg.n_auv),
        spec=spec,
        seed=seed,
        ablation="full",
        device=device,
    )
    horizon = max(1, int(cfg.prediction_horizon))

    target_pos_errors: List[float] = []
    current_est_errors: List[float] = []
    learning_active_steps: List[float] = []
    unchanged_learning_steps: List[float] = []
    pred_h6_targets: List[np.ndarray] = []
    need_T_hist: List[float] = []
    need_I_hist: List[float] = []
    need_C_hist: List[float] = []
    uav_alt_hist: List[float] = []

    wall_start = time.perf_counter()
    while env.step_id < cfg.max_steps:
        step_idx = env.step_id
        now = step_idx * cfg.dt
        domain = _domain_for(scenario, step_idx, cfg.max_steps, strength)
        domain = apply_compound_domain_fault(domain, now, env_fault)
        phys_unchanged = is_physically_unchanged(domain)
        true_mean_current = np.mean(env._current(domain), axis=0)

        # Controller receives ONLY AUV-held evidence delivered via budgeted acoustic downlink.
        ev = env.held_evidence
        if spec.name != "baseline" and ev is not None:
            if spec.use_need_feedback:
                needs_now = compute_auv_decision_needs(obs, ev, controller, cfg)
                env.pending_needs = needs_now
                need_T_hist.append(needs_now.n_target)
                need_I_hist.append(needs_now.n_intent)
                need_C_hist.append(needs_now.n_current)
                controller.set_evidence(ev, needs_now)
            else:
                controller.set_evidence(ev, None)

        # Log post-hoc evaluation metrics (never fed to controller/USV/UAV).
        obs_target_pos = np.asarray(obs["target_pos"], dtype=np.float64)
        obs_target_vel = np.asarray(obs["target_vel"], dtype=np.float64)
        target_pos_errors.append(float(np.linalg.norm(obs_target_pos - env.target_pos)))
        current_est_errors.append(float(np.linalg.norm(np.mean(controller.residual_ensemble, axis=0) - true_mean_current)))
        if spec.use_intent and ev is not None:
            pred_h6_targets.append((obs_target_pos + ev.delta_traj[min(horizon, len(ev.delta_traj) - 1)]).copy())
        else:
            pred_h6_targets.append((obs_target_pos + horizon * cfg.dt * obs_target_vel).copy())
        uav_alt_hist.append(float(env.uav.pos[2]))

        action = controller.act(obs, info)
        learning_active_steps.append(float(controller.learning_active > 0.5))
        if phys_unchanged:
            unchanged_learning_steps.append(float(controller.learning_active > 0.5))

        # Stage causal AUV telemetry summary for uplink inside env.step().
        env.pending_auv_residual = np.mean(controller.residual_ensemble, axis=0).copy()
        env.pending_auv_effectiveness = float(np.mean(controller.effectiveness_ensemble))
        env.pending_sensor_disagreement = float(controller.sensor_disagreement_score)

        next_obs, _, done, next_info = env.step(
            action,
            domain,
            planner=planner,
            drift=controller.drift_score,
            learning_active=controller.learning_active,
        )
        controller.feedback(obs, next_obs, action, next_info, next_evidence=env.held_evidence)
        obs, info = next_obs, next_info
        if done:
            break

    actual_targets = np.asarray(env.target_history, dtype=np.float64)
    pred_h6_errors = [
        float(np.linalg.norm(pred_xy - actual_targets[t + horizon]))
        for t, pred_xy in enumerate(pred_h6_targets)
        if t + horizon < len(actual_targets)
    ]

    metrics: Dict[str, Any] = {}
    metrics.update(env.summary())
    metrics.update(_capture_profiles(env, scenario))
    metrics.update(controller.summary())
    metrics.update(env.aerial_summary())
    scores_arr = np.asarray(env.score_history, dtype=np.float64)
    t_steps = np.arange(len(scores_arr), dtype=np.float64) * cfg.dt
    resolved_fault = env_fault if env_fault != "none" else settings.fault
    fault_end_t = 70.0 if resolved_fault in {"air_dual_cascade", "air_water_compound"} else 60.0
    pre_mask = t_steps < 30.0
    dur_mask = (t_steps >= 30.0) & (t_steps < fault_end_t)
    post_mask = t_steps >= fault_end_t
    pre_score = float(np.mean(scores_arr[pre_mask])) if np.any(pre_mask) else float("nan")
    dur_score = float(np.mean(scores_arr[dur_mask])) if np.any(dur_mask) else float("nan")
    post_score = float(np.mean(scores_arr[post_mask])) if np.any(post_mask) else float("nan")
    post_rec_time = float("nan")
    if np.any(post_mask):
        post_scores = scores_arr[post_mask]
        post_times = t_steps[post_mask] - fault_end_t
        hit = np.where(post_scores >= 0.65)[0]
        post_rec_time = float(post_times[hit[0]]) if len(hit) > 0 else float(post_times[-1] + cfg.dt)

    metrics.update({
        "tri_method": method_key,
        "uav_mode": spec.uav_mode,
        "scenario": scenario,
        "scenario_group": "structured" if scenario in STRUCTURED_SCENARIOS else "ood",
        "seed": int(seed),
        "method": "campe",
        "planner": planner,
        "backbone": backbone,
        "n_auv": int(cfg.n_auv),
        "strength": float(strength),
        "air_fault": settings.fault,
        "fault_profile": resolved_fault,
        "pre_fault_score": pre_score,
        "during_fault_score": dur_score,
        "post_fault_score": post_score,
        "post_fault_recovery_time": post_rec_time,
        "recovery_time": _recovery_time(env.score_history, scenario, cfg.dt),
        "wall_time": time.perf_counter() - wall_start,
        "target_pos_rmse": math.sqrt(float(np.mean(np.square(target_pos_errors)))) if target_pos_errors else 0.0,
        "current_est_rmse": math.sqrt(float(np.mean(np.square(current_est_errors)))) if current_est_errors else 0.0,
        "pred_target_rmse_h6": math.sqrt(float(np.mean(np.square(pred_h6_errors)))) if pred_h6_errors else float("nan"),
        "target_pos_mee": float(np.mean(target_pos_errors)) if target_pos_errors else 0.0,
        "current_est_mee": float(np.mean(current_est_errors)) if current_est_errors else 0.0,
        "pred_target_mee_h6": float(np.mean(pred_h6_errors)) if pred_h6_errors else float("nan"),
        "learning_active_rate": float(np.mean(learning_active_steps)) if learning_active_steps else 0.0,
        "false_update_rate": float(np.mean(unchanged_learning_steps)) if unchanged_learning_steps else float("nan"),
        "unchanged_steps": int(len(unchanged_learning_steps)),
        "need_bytes": float(env.need_bytes),
        "evidence_bytes": float(env.evidence_bytes),
        "need_deliveries": int(env.need_deliveries),
        "evidence_deliveries": int(env.evidence_deliveries),
        "evidence_codec": str(env.evidence_codec),
        "evidence_packet_bytes": int(env.evidence_packet_bytes),
        "slot_budget_ok": bool(env.slot_budget_ok),
        "mean_need_target": float(np.mean(need_T_hist)) if need_T_hist else float("nan"),
        "mean_need_intent": float(np.mean(need_I_hist)) if need_I_hist else float("nan"),
        "mean_need_current": float(np.mean(need_C_hist)) if need_C_hist else float("nan"),
        "mean_uav_altitude": float(np.mean(uav_alt_hist)) if uav_alt_hist else float(settings.aerial.altitude),
        "uav_detection_rate": float(env.camera_detections / max(env.camera_observations, 1)),
        "device": str(controller.device),
    })
    return metrics


def build_triloop_report(
    df: pd.DataFrame,
    output_dir: Path,
    *,
    oracle_reference_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate paired tables, Oracle-recovery ratio, figures, and Chinese report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    present_methods = [m for m in TRI_METHOD_ORDER if m in set(df["tri_method"])]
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
        "uav_energy",
        "uav_detection_rate",
        "false_update_rate",
        "target_pos_rmse",
        "current_est_rmse",
        "pred_target_rmse_h6",
    ]

    # Optional Step-1 Oracle reference for exact "% of Oracle headroom recovered".
    oracle_ood_score_gap: Optional[float] = None
    oracle_ood_succ_gap: Optional[float] = None
    if oracle_reference_csv is not None and Path(oracle_reference_csv).is_file():
        odf = pd.read_csv(oracle_reference_csv)
        s_row = odf[(odf["scope"] == "ood_10") & (odf["channel"] == "O_all") & (odf["metric"] == "formation_score")]
        c_row = odf[(odf["scope"] == "ood_10") & (odf["channel"] == "O_all") & (odf["metric"] == "capture_success_medium")]
        if not s_row.empty:
            oracle_ood_score_gap = float(s_row.iloc[0]["delta_mean"])
        if not c_row.empty:
            oracle_ood_succ_gap = float(c_row.iloc[0]["delta_mean"])

    group_defs = [
        ("ood_10", [s for s in OOD_DIAG_SCENARIOS if s in present_scenarios]),
        ("all_14", present_scenarios),
        ("structured_4", [s for s in STRUCTURED_SCENARIOS if s in present_scenarios]),
    ]
    main_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    for group_name, sc_list in group_defs:
        if not sc_list:
            continue
        sub = df[df["scenario"].isin(sc_list)]
        for m_name in present_methods:
            m_sub = sub[sub["tri_method"] == m_name]
            m_seed = m_sub.groupby("seed")[key_metrics].mean()
            row: Dict[str, Any] = {"scope": group_name, "tri_method": m_name, "n_seeds": int(len(m_seed))}
            for metric in key_metrics:
                vals = m_seed[metric].dropna().to_numpy(dtype=np.float64)
                row[f"{metric}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            main_rows.append(row)

            for reference in (CAUSAL_BASELINE, "baseline"):
                if m_name == reference or reference not in present_methods:
                    continue
                method_seed, base_seed = paired_seed_means(
                    m_sub, sub[sub["tri_method"] == reference], key_metrics, ("scenario",),
                )
                for metric in key_metrics:
                    diffs = (method_seed[metric] - base_seed[metric]).to_numpy(dtype=np.float64)
                    st = paired_t_summary(diffs)
                    if not st["n"]:
                        continue
                    paired_rows.append({
                        "scope": group_name,
                        "tri_method": m_name,
                        "reference_method": reference,
                        "metric": metric,
                        "baseline_mean": float(base_seed[metric].mean()),
                        "method_mean": float(method_seed[metric].mean()),
                        "delta_mean": st["mean"],
                        "delta_ci_low": st["ci_low"],
                        "delta_ci_high": st["ci_high"],
                        "p_value": st["p_value"],
                        "n_seeds": st["n"],
                    })

    main_table = pd.DataFrame(main_rows)
    paired_table = pd.DataFrame(paired_rows, columns=[
        "scope", "tri_method", "reference_method", "metric", "baseline_mean", "method_mean",
        "delta_mean", "delta_ci_low", "delta_ci_high", "p_value", "n_seeds",
    ])
    main_table.to_csv(output_dir / "main_table.csv", index=False)
    paired_table.to_csv(output_dir / "paired_differences.csv", index=False)
    causal_pairs = paired_table[paired_table["reference_method"] == CAUSAL_BASELINE]
    historical_ood = paired_table[
        (paired_table["reference_method"] == "baseline") & (paired_table["scope"] == "ood_10")
    ]

    # Pairwise scheduling comparison: uav_full_closed_loop vs uav_full_follow & uav_full_track & uav_active_state.
    sched_comparisons: List[Dict[str, Any]] = []
    if "uav_full_closed_loop" in present_methods:
        for scope_name, sc_list in group_defs:
            if not sc_list:
                continue
            sub = df[df["scenario"].isin(sc_list)]
            full = sub[sub["tri_method"] == "uav_full_closed_loop"]
            for comp in ("uav_full_follow", "uav_full_track", "uav_active_state", "uav_follow_state"):
                if comp not in present_methods:
                    continue
                full_seed, comp_seed = paired_seed_means(
                    full, sub[sub["tri_method"] == comp], key_metrics, ("scenario",),
                )
                for metric in ("formation_score", "capture_success_medium", "capture_success_strict", "radius_error", "uav_energy", "auv_energy", "uav_detection_rate"):
                    st = paired_t_summary((full_seed[metric] - comp_seed[metric]).to_numpy(dtype=np.float64))
                    sched_comparisons.append({
                        "scope": scope_name,
                        "comparison": f"uav_full_closed_loop - {comp}",
                        "metric": metric,
                        "delta_mean": st["mean"],
                        "delta_ci_low": st["ci_low"],
                        "delta_ci_high": st["ci_high"],
                        "p_value": st["p_value"],
                        "n_seeds": st["n"],
                    })
    sched_df = pd.DataFrame(sched_comparisons)
    if not sched_df.empty:
        sched_df.to_csv(output_dir / "closed_loop_comparisons.csv", index=False)

    # Per-scenario deltas vs the causal baseline.
    per_sc_rows: List[Dict[str, Any]] = []
    for sc in present_scenarios:
        base_sc = df[(df["scenario"] == sc) & (df["tri_method"] == CAUSAL_BASELINE)].set_index("seed")
        for m_name in present_methods:
            m_sc = df[(df["scenario"] == sc) & (df["tri_method"] == m_name)].set_index("seed")
            common = m_sc.index.intersection(base_sc.index)
            entry: Dict[str, Any] = {
                "scenario": sc,
                "scenario_group": "structured" if sc in STRUCTURED_SCENARIOS else "ood",
                "tri_method": m_name,
                "n_seeds": int(len(common)),
            }
            for metric in ("formation_score", "capture_success_medium", "radius_error", "false_update_rate"):
                entry[f"{metric}_mean"] = float(m_sc[metric].mean())
                if m_name != CAUSAL_BASELINE:
                    st = paired_t_summary((m_sc.loc[common, metric] - base_sc.loc[common, metric]).to_numpy(dtype=np.float64))
                    entry[f"delta_{metric}"] = st["mean"]
                    entry[f"delta_{metric}_ci_low"] = st["ci_low"]
                    entry[f"delta_{metric}_ci_high"] = st["ci_high"]
                else:
                    entry[f"delta_{metric}"] = 0.0
                    entry[f"delta_{metric}_ci_low"] = 0.0
                    entry[f"delta_{metric}_ci_high"] = 0.0
            per_sc_rows.append(entry)
    per_sc_df = pd.DataFrame(per_sc_rows)
    per_sc_df.to_csv(output_dir / "per_scenario_deltas.csv", index=False)

    historical_recovery = {}
    for metric, gap in (
        ("formation_score", oracle_ood_score_gap),
        ("capture_success_medium", oracle_ood_succ_gap),
    ):
        if gap and gap > 1e-6:
            hist_metric = historical_ood[historical_ood["metric"] == metric]
            historical_recovery[metric] = {
                row.tri_method: round(100.0 * row.delta_mean / gap, 1)
                for row in hist_metric.itertuples(index=False)
            }

    _plot_triloop_figures(causal_pairs, per_sc_df, present_methods, present_scenarios, output_dir)
    _write_triloop_report(
        df, main_table, causal_pairs, sched_df, per_sc_df, present_methods, present_scenarios,
        output_dir, historical_recovery.get("formation_score", {}),
    )

    summary: Dict[str, Any] = {
        "episodes": int(len(df)),
        "seeds": sorted(int(s) for s in df["seed"].unique()),
        "scenarios": present_scenarios,
        "methods": present_methods,
        "all_slot_budgets_ok": bool(df["slot_budget_ok"].all()),
        "reference_method": CAUSAL_BASELINE,
        "oracle_ood_score_gap": oracle_ood_score_gap,
        "oracle_ood_succ_gap": oracle_ood_succ_gap,
        "oracle_recovery_vs_historical_baseline_pct": historical_recovery,
    }
    for metric, key in (
        ("formation_score", "ood_10_score_deltas"),
        ("capture_success_medium", "ood_10_success_deltas"),
    ):
        paired_ood = causal_pairs[(causal_pairs["scope"] == "ood_10") & (causal_pairs["metric"] == metric)]
        summary[key] = {
            row.tri_method: {"mean": float(row.delta_mean), "ci_low": float(row.delta_ci_low), "ci_high": float(row.delta_ci_high)}
            for row in paired_ood.itertuples(index=False)
        }

    return summary


def _plot_triloop_figures(
    paired_table: pd.DataFrame,
    per_sc_df: pd.DataFrame,
    methods: Sequence[str],
    scenarios: Sequence[str],
    output_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    non_base = [m for m in methods if m in set(paired_table["tri_method"])]
    if not non_base:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    specs = [
        ("formation_score", "Δ Formation Score (OOD-10)", 1.0),
        ("capture_success_medium", "Δ Capture Success Medium (OOD-10, pp)", 100.0),
        ("radius_error", "Δ Radial Error (OOD-10, m)", 1.0),
    ]
    x = np.arange(len(non_base))
    for ax, (metric, title, scale) in zip(axes, specs):
        sub = paired_table[(paired_table["scope"] == "ood_10") & (paired_table["metric"] == metric)].set_index("tri_method")
        means = [float(sub.loc[m, "delta_mean"]) * scale if m in sub.index else float("nan") for m in non_base]
        lows = [float(sub.loc[m, "delta_mean"] - sub.loc[m, "delta_ci_low"]) * scale if m in sub.index else 0.0 for m in non_base]
        highs = [float(sub.loc[m, "delta_ci_high"] - sub.loc[m, "delta_mean"]) * scale if m in sub.index else 0.0 for m in non_base]
        colors = ["#1a365d" if m == "uav_full_closed_loop" else "#3182ce" for m in non_base]
        ax.bar(x, means, yerr=[lows, highs], capsize=4, color=colors, alpha=0.88)
        ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(non_base, rotation=32, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(output_dir / "method_comparison_bars.png", dpi=170)
    plt.close(fig)

    pivot_score = per_sc_df.pivot(
        index="scenario", columns="tri_method", values="delta_formation_score"
    ).reindex(index=scenarios, columns=non_base)
    pivot_succ = per_sc_df.pivot(
        index="scenario", columns="tri_method", values="delta_capture_success_medium"
    ).reindex(index=scenarios, columns=non_base) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), constrained_layout=True)
    for ax, mat, title, vmax, fmt in (
        (axes[0], pivot_score.to_numpy(dtype=np.float64), "Δ Formation Score (Method − baseline_causal)", 0.12, "{:+.3f}"),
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
    fig.savefig(output_dir / "scenario_method_heatmap.png", dpi=170)
    plt.close(fig)


def _fmt_ci(mean: float, low: float, high: float, digits: int = 4, scale: float = 1.0) -> str:
    if not (math.isfinite(mean) and math.isfinite(low) and math.isfinite(high)):
        return "N/A"
    return f"{mean * scale:+.{digits}f} [{low * scale:+.{digits}f}, {high * scale:+.{digits}f}]"


def _write_triloop_report(
    df: pd.DataFrame,
    main_table: pd.DataFrame,
    paired_table: pd.DataFrame,
    sched_df: pd.DataFrame,
    per_sc_df: pd.DataFrame,
    methods: Sequence[str],
    scenarios: Sequence[str],
    output_dir: Path,
    historical_recovery: Dict[str, float],
) -> None:
    seeds = sorted(int(s) for s in df["seed"].unique())
    uses_reserved_test = any(0 <= s <= 29 for s in seeds)
    seed_split_title = "正式测试种子" if uses_reserved_test else "开发种子"
    seed_split_note = (
        f"正式测试种子：{seeds[0]}–{seeds[-1]}（共 {len(seeds)} 个配对种子；包含保留测试种子 0–29）"
        if uses_reserved_test
        else f"开发种子：{seeds[0]}–{seeds[-1]}（共 {len(seeds)} 个配对种子；未使用测试种子 0–29）"
    )
    lines: List[str] = [
        f"# 第 2 步：真实 UAV 观测与决策价值驱动三域闭环评估报告（{seed_split_title}）",
        "",
        f"- 场景数：{len(scenarios)}（原论文 4 结构化 + 10 OOD）",
        f"- {seed_split_note}",
        f"- 方法数：{len(methods)}（共 {len(df)} 回合；所有水声时隙预算合规：`{bool(df['slot_budget_ok'].all())}`）",
        "",
        "## 1. 主表（相对 baseline_causal，按种子配对，95% Student-t CI）",
        "",
    ]

    for scope, title in (("ood_10", "### 1.1 OOD-10 场景"), ("all_14", "### 1.2 全部 14 场景"), ("structured_4", "### 1.3 结构化 4 场景")):
        sub_main = main_table[main_table["scope"] == scope].set_index("tri_method")
        sub_pair = paired_table[paired_table["scope"] == scope]
        if sub_main.empty:
            continue
        lines.append(title)
        lines.append("")
        lines.append("| 方法 | 任务分数 | Δ任务分数 (95% CI) | 历史基线口径 Oracle 恢复率 | 中等成功率 | Δ成功率 pp (95% CI) | 严格成功率 | 径向误差 (m) | 误更新率 | UAV 检测率 | UAV 能耗 (J) |")
        lines.append("|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|")
        for m in methods:
            if m not in sub_main.index:
                continue
            r = sub_main.loc[m]
            d_score = d_succ = rec_s = "—"
            pairs = sub_pair[sub_pair["tri_method"] == m].set_index("metric")
            if "formation_score" in pairs.index:
                ps = pairs.loc["formation_score"]
                d_score = _fmt_ci(ps["delta_mean"], ps["delta_ci_low"], ps["delta_ci_high"], 4, 1.0)
            if "capture_success_medium" in pairs.index:
                pc = pairs.loc["capture_success_medium"]
                d_succ = _fmt_ci(pc["delta_mean"], pc["delta_ci_low"], pc["delta_ci_high"], 1, 100.0)
            if scope == "ood_10" and m in historical_recovery:
                rec_s = f"{historical_recovery[m]:.1f}%"
            fur = r["false_update_rate_mean"]
            fur_s = f"{fur * 100:.1f}%" if math.isfinite(fur) else "N/A"
            lines.append(
                f"| `{m}` | {r['formation_score_mean']:.4f} | {d_score} | {rec_s} | "
                f"{r['capture_success_medium_mean'] * 100:.1f}% | {d_succ} | "
                f"{r['capture_success_strict_mean'] * 100:.1f}% | {r['radius_error_mean']:.3f} | "
                f"{fur_s} | {r['uav_detection_rate_mean'] * 100:.1f}% | {r['uav_energy_mean']:.0f} |"
            )
        lines.append("")

    if not sched_df.empty:
        lines.append("## 2. 闭环调度专项配对对比（OOD-10：`uav_full_closed_loop` vs 对照）")
        lines.append("")
        lines.append("| 对比 | 指标 | 差值 (95% CI) | p 值 |")
        lines.append("|---|---|---|---:|")
        for _, r in sched_df[sched_df["scope"] == "ood_10"].iterrows():
            scale = 100.0 if "success" in r["metric"] or "rate" in r["metric"] else 1.0
            digits = 1 if scale == 100.0 else 4
            lines.append(
                f"| `{r['comparison']}` | `{r['metric']}` | "
                f"{_fmt_ci(r['delta_mean'], r['delta_ci_low'], r['delta_ci_high'], digits, scale)} | "
                f"{r['p_value']:.4g} |"
            )
        lines.append("")

    non_base = [m for m in methods if m != CAUSAL_BASELINE]
    lines.append("## 3. 分场景任务分数增量（Method − baseline_causal）")
    lines.append("")
    lines.append("| 场景 | baseline_causal | " + " | ".join(f"`{m}`" for m in non_base) + " |")
    lines.append("|---|---:|" + "---:|" * len(non_base))
    for sc in scenarios:
        sc_df = per_sc_df[per_sc_df["scenario"] == sc].set_index("tri_method")
        if CAUSAL_BASELINE not in sc_df.index:
            continue
        b_s = sc_df.loc[CAUSAL_BASELINE, "formation_score_mean"]
        cells = []
        for m in non_base:
            if m in sc_df.index and pd.notna(sc_df.loc[m, "delta_formation_score"]):
                val = sc_df.loc[m, "delta_formation_score"]
                sig = "*" if (sc_df.loc[m, "delta_formation_score_ci_low"] > 0 or sc_df.loc[m, "delta_formation_score_ci_high"] < 0) else ""
                cells.append(f"{val:+.4f}{sig}")
            else:
                cells.append("—")
        lines.append(f"| `{sc}` | {b_s:.4f} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 4. 分场景中等捕获成功率增量（百分点，Method − baseline_causal）")
    lines.append("")
    lines.append("| 场景 | baseline_causal | " + " | ".join(f"`{m}`" for m in non_base) + " |")
    lines.append("|---|---:|" + "---:|" * len(non_base))
    for sc in scenarios:
        sc_df = per_sc_df[per_sc_df["scenario"] == sc].set_index("tri_method")
        if CAUSAL_BASELINE not in sc_df.index:
            continue
        b_c = sc_df.loc[CAUSAL_BASELINE, "capture_success_medium_mean"] * 100.0
        cells = [
            f"{sc_df.loc[m, 'delta_capture_success_medium'] * 100.0:+.1f}" if m in sc_df.index and pd.notna(sc_df.loc[m, "delta_capture_success_medium"]) else "—"
            for m in non_base
        ]
        lines.append(f"| `{sc}` | {b_c:.0f}% | " + " | ".join(cells) + " |")
    lines.append("")

    sub_all = main_table[main_table["scope"] == "all_14"].set_index("tri_method")
    lines.append("## 5. 感知层与模型层核验（全部 14 场景均值）")
    lines.append("")
    lines.append("| 方法 | 目标位置 RMSE (m) | 3s 目标预测 RMSE (m) | 流速估计 RMSE (m/s) | 误更新率 | UAV 检测率 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m in methods:
        if m not in sub_all.index:
            continue
        r = sub_all.loc[m]
        fur = r["false_update_rate_mean"]
        fur_s = f"{fur * 100:.1f}%" if math.isfinite(fur) else "N/A"
        lines.append(
            f"| `{m}` | {r['target_pos_rmse_mean']:.3f} | "
            f"{r['pred_target_rmse_h6_mean']:.3f} | "
            f"{r['current_est_rmse_mean']:.3f} | {fur_s} | {r['uav_detection_rate_mean'] * 100:.1f}% |"
        )
    lines.append("")
    lines.append("## 6. 图像产物")
    lines.append("")
    if not paired_table.empty:
        lines.append("- [方法 OOD-10 对比柱状图](method_comparison_bars.png)")
        lines.append("- [场景 × 方法热图](scenario_method_heatmap.png)")
    lines.append("")
    (output_dir / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
