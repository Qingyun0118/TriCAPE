#!/usr/bin/env python3
"""Supplementary policy-evolution & closed-loop trace evaluation for TriCAPE.

Zero edits to any frozen baseline or tridomain_* module. Subclasses the existing
causal fusion hub, environment, and controller to evaluate:
  1. Ungated UAV ablation (`uav_ungated`): identical UAV 3D scheduling, USV
     co-optimization, Channels S+A+B+C, and 48 B codec as TriCAPE, but with all
     cross-domain reliability regulation disabled (no acoustic bias/health/NIS
     gating, no thruster-health/CUSUM/trust gating on Channel B, no calm-period
     suppression or freshness/reliability attenuation on Channel C, and no
     age-damped confidence decay during dropouts).
  2. Old-domain knowledge retention (both exact `evaluate_retention()` anchored
     recall and direct evolved-adapter source-domain replay + parameter drift
     norms) across `baseline_causal`, `uav_ungated`, and `uav_tridomain_coopt`
     on 30 paired test seeds (0-29) over 8 key scenarios.
  3. Step-by-step 3-platform closed-loop interaction traces (demand -> UAV ->
     USV -> AUV -> demand drop) for representative episodes on seed 0.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from campe.config import DomainConfig, SimConfig, ideal_gap
from campe.evidence_codec import (
    DEFAULT_EVIDENCE_CODEC,
    NEED_PACKET_BYTES,
    decode_evidence,
    decode_needs_bytes,
    encode_evidence,
    encode_needs_bytes,
)
from campe.experiment import (
    _capture_profiles,
    _domain_for,
    _initial_info,
    _recovery_time,
    checkpoint_path,
    evaluate_retention,
)
from campe.environment import PursuitEnv
from campe.legacy_aerial import LegacyAerialConfig
from campe.oracle_diagnosis import STRUCTURED_SCENARIOS, is_physically_unchanged
from campe.policy import AdaptiveController, _clip_norm_np
from campe.runtime import resolve_device, runtime_metadata, write_json
from campe.tridomain_fusion import (
    CausalEvidence,
    CrossDomainFusionHub,
    CurrentMappingEstimator,
    TargetIntentEstimator,
    _clip_vec,
)
from campe.tridomain_loop import (
    EVIDENCE_MIN_RECEIVERS,
    TRI_METHODS,
    DecisionNeeds,
    TriLoopController,
    TriLoopEnv,
    TriLoopSpec,
    compute_auv_decision_needs,
    merge_usv_local_needs,
)


EVOLUTION_SCENARIOS: Tuple[str, ...] = (
    "gradual",
    "sudden",
    "joint",
    "recurrent",
    "strong_current",
    "severe_thruster",
    "sensor_anomaly",
    "recurrent_shift",
)

EVOLUTION_METHODS: Tuple[str, ...] = (
    "baseline_causal",
    "uav_ungated",
    "uav_tridomain_coopt",
)

TRACE_SCENARIOS: Tuple[str, ...] = (
    "joint",
    "strong_current",
    "deceptive_target",
    "blackout_chase",
)


# ---------------------------------------------------------------------------
# Ungated subclasses (identical information flow to TriCAPE, no reliability regulation)
# ---------------------------------------------------------------------------
class UngatedTargetIntentEstimator(TargetIntentEstimator):
    """Target tracker with UAV fusion enabled but acoustic bias/health/NIS gating disabled."""

    def _effective_acoustic_bias(self) -> np.ndarray:
        return np.zeros(2, dtype=np.float64)

    def _update_kf(
        self,
        x: np.ndarray,
        P: np.ndarray,
        z: np.ndarray,
        R: np.ndarray,
        gate: float,
    ) -> Tuple[np.ndarray, np.ndarray, float, bool]:
        # Disable chi-square outlier rejection gate.
        return super()._update_kf(x, P, z, R, gate=1e9)

    def step(self, *args, **kwargs) -> None:
        self.acoustic_health = 1.0
        super().step(*args, **kwargs)
        self.acoustic_health = 1.0
        self.acoustic_bias = np.zeros(2, dtype=np.float64)


class UngatedCurrentMappingEstimator(CurrentMappingEstimator):
    """Surface-to-deep current estimator with CUSUM decoupling, online kappa, and trust disabled."""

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
        self.kappa = 1.0
        self.trust = 1.0
        self.decoupled = False
        if aerial_is_new and aerial_obs is not None and aerial_obs.get("surface_current") is not None:
            s_obs = np.asarray(aerial_obs["surface_current"], dtype=np.float64)
            obs_t = float(aerial_obs["time"])
            self.last_sample_time = obs_t
            self.last_sample_xy = np.asarray(aerial_obs["sensor_xy"], dtype=np.float64).copy()
            self.last_surface_obs = s_obs.copy()
            # Direct naive fusion without spatial/trust inflation or CUSUM guard.
            R_eff = np.eye(2, dtype=np.float64) * 0.02
            S = self.P_c + R_eff
            K = self.P_c @ np.linalg.inv(S)
            self.c_est = self.c_est + K @ (s_obs - self.c_est)
            self.P_c = (np.eye(2) - K) @ self.P_c
            self.P_c = 0.5 * (self.P_c + self.P_c.T)
            self.c_fast = 0.55 * self.c_fast + 0.45 * self.c_est
            self.c_slow = 0.92 * self.c_slow + 0.08 * self.c_est


class UngatedFusionHub(CrossDomainFusionHub):
    """CrossDomainFusionHub without source reliability, bias deadzone, or calm suppression."""

    def __init__(self, cfg: SimConfig, initial_target_pos: np.ndarray, initial_target_vel: np.ndarray):
        super().__init__(cfg, initial_target_pos, initial_target_vel)
        self.target = UngatedTargetIntentEstimator(cfg, initial_target_pos, initial_target_vel)
        self.current = UngatedCurrentMappingEstimator(cfg.dt)

    def step(self, *args, **kwargs) -> CausalEvidence:
        ev = super().step(*args, **kwargs)
        # Remove freshness/trust/calm reliability regulation.
        return replace(
            ev,
            current_trust=1.0,
            current_freshness=1.0,
            uav_calm_conf=0.0,
            acoustic_bias_norm=0.0,
        )


def _advance_ungated_stale_evidence(ev: CausalEvidence, dt: float, arena_size: float) -> CausalEvidence:
    """Naive hold without age-damped confidence attenuation."""
    new_pos = np.clip(ev.target_pos + ev.target_vel * dt, 0.0, arena_size)
    return replace(
        ev,
        target_pos=new_pos,
        uav_target_age=ev.uav_target_age + dt,
        uav_obs_age=ev.uav_obs_age + dt,
    )


class UngatedTriLoopEnv(TriLoopEnv):
    """TriLoopEnv identical to TriCAPE except using UngatedFusionHub and unattenuated stale hold."""

    def reset(self):
        obs = super().reset()
        self.fusion = UngatedFusionHub(self.cfg, self.cached_target, self.cached_target_vel)
        return obs

    def step(
        self,
        command: np.ndarray,
        domain: DomainConfig,
        planner: str,
        drift: float,
        learning_active: float = 0.0,
    ):
        prev_held = self.held_evidence
        obs, reward, done, info = super().step(command, domain, planner, drift, learning_active)
        # If downlink dropped (no fresh evidence delivery), keep unattenuated stale confidence.
        if prev_held is not None and self.held_evidence is not None and self.held_evidence.uav_target_age > prev_held.uav_target_age + 1e-6:
            self.held_evidence = _advance_ungated_stale_evidence(prev_held, self.cfg.dt, self.cfg.arena_size)
            obs["target_pos"] = self.held_evidence.target_pos.astype(np.float32).copy()
            obs["target_vel"] = self.held_evidence.target_vel.astype(np.float32).copy()
        return obs, reward, done, info


class UngatedTriLoopController(TriLoopController):
    """TriLoopController with UAV information injected WITHOUT reliability/health/calm gating."""

    def _apply_soft_current_prior(self, evidence: Optional[CausalEvidence]) -> None:
        if not self.spec.use_current_prior or evidence is None:
            self.last_current_beta = 0.0
            return
        # Disable thruster-health gate (g_healthy=1), trust gate, and freshness gate:
        # directly overwrite/blend residual ensemble with raw UAV surface current.
        res_mean = np.mean(self.residual_ensemble, axis=0)
        diff_cur = float(np.linalg.norm(evidence.current_est - res_mean))
        beta = float(np.clip(0.35 + 0.45 * np.clip((diff_cur - 0.08) / 0.60, 0.0, 1.0), 0.35, 0.80))
        self.last_current_beta = beta
        self.residual_ensemble = (1.0 - beta) * self.residual_ensemble + beta * evidence.current_est[None, :]

    def _compute_causal_attrib_gate(self, obs: Dict[str, np.ndarray]) -> Tuple[float, float]:
        ev = self.evidence
        if ev is None:
            return 1.0, 1.0
        # Disable calm-period suppression and reliability scaling:
        # always aggressively boost adaptation from raw UAV shift / target activity.
        raw_signal = max(ev.uav_phys_shift, ev.uav_recent_shift, ev.uav_maneuver_conf, 0.25)
        gate = float(np.clip(1.0 + 1.35 * raw_signal, 1.0, 2.50))
        return gate, gate

    def act(self, obs: Dict[str, np.ndarray], info: Dict[str, float]) -> np.ndarray:
        action = AdaptiveController.act(self, obs, info)
        if self.evidence is not None:
            ev = self.evidence
            # Ungated: never suppress update_weight in calm periods; boost whenever any UAV cue is present.
            raw_signal = max(ev.uav_recent_shift, ev.uav_phys_shift, ev.uav_maneuver_conf, 0.20)
            self.update_weight = float(min(0.95, max(self.update_weight, 0.22) * (1.0 + 0.55 * raw_signal)))
            self.learning_active = float(self.update_weight > 0.12)
        return action


# ---------------------------------------------------------------------------
# Retention evaluation (anchored + direct evolved adapter + parameter drift)
# ---------------------------------------------------------------------------
def evaluate_direct_adapter_retention(
    cfg: SimConfig,
    controller: AdaptiveController,
    seed: int,
    reference_score: float,
) -> Dict[str, float]:
    """Evaluate the actually evolved 16-parameter online adapter directly on the source domain.

    Unlike `evaluate_retention()`, which recalls CAMPE's immutable zero-valued
    `source_anchor_adapter`, this keeps `controller.adapter` intact (with
    transient dynamics estimates reset and no online updates) to measure true
    parameter-level forgetting induced by online policy evolution.
    """
    env = PursuitEnv(cfg, seed=seed + 10_000)
    obs = env.reset()
    info = _initial_info(env)

    # 1. Direct execution of source backbone + evolved 16-param adapter (no candidate masking).
    direct = copy.deepcopy(controller)
    direct.residual_ensemble = np.zeros_like(direct.residual_ensemble)
    direct.effectiveness_ensemble = np.ones_like(direct.effectiveness_ensemble)
    direct.drift_score = 0.0
    direct.model_drift_score = 0.0
    direct.update_weight = 0.0
    direct.method = "direct_finetune"
    if hasattr(direct, "evidence"):
        direct.evidence = None
    if hasattr(direct, "latest_needs"):
        direct.latest_needs = None
    if hasattr(direct, "spec"):
        direct.spec = TRI_METHODS["baseline_causal"]
    direct.last_obs = None
    direct.prev_action = np.zeros_like(direct.prev_action)

    for _ in range(min(cfg.max_steps, 160)):
        action = AdaptiveController.act(direct, obs, info)
        next_obs, _, done, next_info = env.step(
            action,
            DomainConfig(),
            planner="full_mpc",
            drift=0.0,
            learning_active=0.0,
        )
        obs, info = next_obs, next_info
        if done:
            break
    direct_retained = float(np.mean(env.score_history[-30:] or [0.0]))
    direct_full = float(np.mean(env.score_history or [0.0]))

    return {
        "direct_adapter_retention": direct_retained,
        "direct_adapter_retention_full": direct_full,
        "direct_adapter_forgetting": max(0.0, reference_score - direct_retained),
        "adapter_drift_norm": float(np.linalg.norm(controller.adapter)),
        "anchor_drift_norm": float(np.linalg.norm(controller.anchor_adapter)),
        "mean_update_norm": float(np.mean(controller.update_norms)) if controller.update_norms else 0.0,
    }


def compute_source_reference_scores(
    root: Path,
    cfg: SimConfig,
    seeds: Sequence[int],
    device: str,
    backbone: str = "td3",
) -> Dict[int, float]:
    """Compute source-domain reference final-30 score per seed using frozen source_only policy."""
    ckpt = checkpoint_path(root, backbone, cfg.n_auv)
    refs: Dict[int, float] = {}
    for seed in seeds:
        env = PursuitEnv(cfg, seed=seed + 10_000)
        obs = env.reset()
        info = _initial_info(env)
        ctrl = AdaptiveController(cfg=cfg, method="source_only", checkpoint=ckpt, seed=seed, device=device)
        for _ in range(min(cfg.max_steps, 160)):
            action = ctrl.act(obs, info)
            next_obs, _, done, next_info = env.step(
                action, DomainConfig(), planner="full_mpc", drift=0.0, learning_active=0.0
            )
            obs, info = next_obs, next_info
            if done:
                break
        refs[int(seed)] = float(np.mean(env.score_history[-30:] or [0.0]))
    return refs


# ---------------------------------------------------------------------------
# Episode runner (supports retention + optional per-step trace recording)
# ---------------------------------------------------------------------------
def run_evolution_episode(
    root: Path,
    cfg: SimConfig,
    method_key: str,
    scenario: str,
    seed: int,
    *,
    source_ref_score: float,
    device: str = "cuda",
    backbone: str = "td3",
    record_trace: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    is_ungated = method_key == "uav_ungated"
    spec = TRI_METHODS["uav_tridomain_coopt"] if is_ungated else TRI_METHODS[method_key]
    settings = LegacyAerialConfig()

    if is_ungated:
        env: TriLoopEnv = UngatedTriLoopEnv(
            cfg, spec=spec, aerial_config=settings, seed=seed,
            fault_profile="none", evidence_codec=DEFAULT_EVIDENCE_CODEC,
        )
    else:
        env = TriLoopEnv(
            cfg, spec=spec, aerial_config=settings, seed=seed,
            fault_profile="none", evidence_codec=DEFAULT_EVIDENCE_CODEC,
        )

    obs = env.reset()
    info = env.causal_control_info()
    ckpt = checkpoint_path(root, backbone, cfg.n_auv)
    if is_ungated:
        controller: TriLoopController = UngatedTriLoopController(
            cfg=cfg, method="campe", checkpoint=ckpt, spec=spec,
            seed=seed, ablation="full", device=device,
        )
    else:
        controller = TriLoopController(
            cfg=cfg, method="campe", checkpoint=ckpt, spec=spec,
            seed=seed, ablation="full", device=device,
        )

    horizon = max(1, int(cfg.prediction_horizon))
    target_pos_errors: List[float] = []
    current_est_errors: List[float] = []
    learning_active_steps: List[float] = []
    unchanged_learning_steps: List[float] = []
    pred_h6_targets: List[np.ndarray] = []
    trace_rows: List[Dict[str, Any]] = []

    prev_usv_pos = env.usv_pos.copy()
    prev_fb_count = 0

    wall_start = time.perf_counter()
    while env.step_id < cfg.max_steps:
        step_idx = env.step_id
        now = step_idx * cfg.dt
        domain = _domain_for(scenario, step_idx, cfg.max_steps, 1.0)
        phys_unchanged = is_physically_unchanged(domain)
        true_mean_current = np.mean(env._current(domain), axis=0)

        ev = env.held_evidence
        needs_now: Optional[DecisionNeeds] = None
        if ev is not None:
            if spec.use_need_feedback:
                needs_now = compute_auv_decision_needs(obs, ev, controller, cfg)
                env.pending_needs = needs_now
                controller.set_evidence(ev, needs_now)
            else:
                controller.set_evidence(ev, None)

        obs_target_pos = np.asarray(obs["target_pos"], dtype=np.float64)
        obs_target_vel = np.asarray(obs["target_vel"], dtype=np.float64)
        t_err = float(np.linalg.norm(obs_target_pos - env.target_pos))
        c_err = float(np.linalg.norm(np.mean(controller.residual_ensemble, axis=0) - true_mean_current))
        target_pos_errors.append(t_err)
        current_est_errors.append(c_err)
        if spec.use_intent and ev is not None:
            pred_h6_targets.append((obs_target_pos + ev.delta_traj[min(horizon, len(ev.delta_traj) - 1)]).copy())
        else:
            pred_h6_targets.append((obs_target_pos + horizon * cfg.dt * obs_target_vel).copy())

        action = controller.act(obs, info)
        learning_active_steps.append(float(controller.learning_active > 0.5))
        if phys_unchanged:
            unchanged_learning_steps.append(float(controller.learning_active > 0.5))

        env.pending_auv_residual = np.mean(controller.residual_ensemble, axis=0).copy()
        env.pending_auv_effectiveness = float(np.mean(controller.effectiveness_ensemble))
        env.pending_sensor_disagreement = float(controller.sensor_disagreement_score)

        next_obs, _, done, next_info = env.step(
            action, domain, planner="full_mpc",
            drift=controller.drift_score, learning_active=controller.learning_active,
        )
        controller.feedback(obs, next_obs, action, next_info, next_evidence=env.held_evidence)

        if record_trace:
            usv_step_dist = float(np.linalg.norm(env.usv_pos - prev_usv_pos))
            prev_usv_pos = env.usv_pos.copy()
            fb_now = int(getattr(env, "mpc_fallback_steps", 0))
            fb_step = int(fb_now > prev_fb_count)
            prev_fb_count = fb_now
            latest_needs = env.latest_needs
            uav_dist_tgt = float(np.linalg.norm(env.uav.pos[:2] - env.target_pos))
            uav_dist_auv = float(np.linalg.norm(env.uav.pos[:2] - np.mean(env.auv_pos, axis=0)))
            true_geom = env._geometry()
            trace_rows.append({
                "scenario": scenario,
                "tri_method": method_key,
                "seed": int(seed),
                "step": int(step_idx),
                "time_s": float(now),
                "phys_unchanged": int(phys_unchanged),
                "n_target": float(latest_needs.n_target) if spec.use_need_feedback else float("nan"),
                "n_intent": float(latest_needs.n_intent) if spec.use_need_feedback else float("nan"),
                "n_current": float(latest_needs.n_current) if spec.use_need_feedback else float("nan"),
                "max_auv_need": float(max(latest_needs.auv_needs)) if spec.use_need_feedback else float("nan"),
                "mean_auv_need": float(np.mean(latest_needs.auv_needs)) if spec.use_need_feedback else float("nan"),
                "uav_alt": float(env.uav.pos[2]),
                "uav_dist_target": uav_dist_tgt,
                "uav_dist_auv_centroid": uav_dist_auv,
                "uav_speed": float(np.linalg.norm(env.uav.vel)),
                "usv_x": float(env.usv_pos[0]),
                "usv_y": float(env.usv_pos[1]),
                "usv_step_dist": usv_step_dist,
                "usv_dist_auv_centroid": float(np.linalg.norm(env.usv_pos - np.mean(env.auv_pos, axis=0))),
                "usv_fallback_step": fb_step,
                "mean_aoi": float(np.mean(env.aoi)),
                "max_aoi": float(np.max(env.aoi)),
                "mean_per": float(np.mean(env.per_ema)),
                "formation_score": float(true_geom["score"]),
                "radius_error": float(true_geom["radius_error"]),
                "max_gap_ratio": float(true_geom["max_gap"] / ideal_gap(cfg.n_auv)),
                "target_pos_err": t_err,
                "current_est_err": c_err,
                "true_current_mag": float(np.linalg.norm(true_mean_current)),
                "true_thruster_health": float(domain.thruster_health),
                "update_weight": float(controller.update_weight),
                "learning_active": float(controller.learning_active),
                "gate_mult": float(controller.last_gate_multiplier),
                "current_beta": float(controller.last_current_beta),
                "adapter_norm": float(np.linalg.norm(controller.adapter)),
                "model_drift": float(controller.model_drift_score),
            })

        obs, info = next_obs, next_info
        if done:
            break

    actual_targets = np.asarray(env.target_history, dtype=np.float64)
    pred_h6_errors = [
        float(np.linalg.norm(pred_xy - actual_targets[t + horizon]))
        for t, pred_xy in enumerate(pred_h6_targets)
        if t + horizon < len(actual_targets)
    ]

    # Retention evaluations after full episode evolution.
    anchored_ret = evaluate_retention(
        root, cfg, controller, seed=seed, backbone=backbone,
        reference_score=source_ref_score, allow_recovery=False,
    )
    direct_ret = evaluate_direct_adapter_retention(
        cfg, controller, seed=seed, reference_score=source_ref_score,
    )

    metrics: Dict[str, Any] = {}
    metrics.update(env.summary())
    metrics.update(_capture_profiles(env, scenario))
    metrics.update(controller.summary())
    metrics.update(env.aerial_summary())
    metrics.update(anchored_ret)
    metrics.update(direct_ret)
    metrics.update({
        "tri_method": method_key,
        "scenario": scenario,
        "scenario_group": "structured" if scenario in STRUCTURED_SCENARIOS else "ood",
        "seed": int(seed),
        "source_ref_score": float(source_ref_score),
        "recovery_time": _recovery_time(env.score_history, scenario, cfg.dt),
        "target_pos_rmse": math.sqrt(float(np.mean(np.square(target_pos_errors)))) if target_pos_errors else 0.0,
        "current_est_rmse": math.sqrt(float(np.mean(np.square(current_est_errors)))) if current_est_errors else 0.0,
        "pred_target_rmse_h6": math.sqrt(float(np.mean(np.square(pred_h6_errors)))) if pred_h6_errors else float("nan"),
        "learning_active_rate": float(np.mean(learning_active_steps)) if learning_active_steps else 0.0,
        "false_update_rate": float(np.mean(unchanged_learning_steps)) if unchanged_learning_steps else float("nan"),
        "evidence_codec": str(env.evidence_codec),
        "device": str(controller.device),
        "wall_time": time.perf_counter() - wall_start,
    })
    return metrics, trace_rows


def _parse_seeds(raw: Sequence[str]) -> List[int]:
    out: List[int] = []
    for tok in raw:
        tok = tok.strip()
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return list(dict.fromkeys(out))


def _partition(items: Sequence[int], count: int) -> List[List[int]]:
    count = max(1, min(count, len(items)))
    return [list(items[i::count]) for i in range(count)]


def _run_worker(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    device = str(resolve_device(args.device))
    cfg = SimConfig() if args.max_steps is None else replace(SimConfig(), max_steps=args.max_steps)
    seeds = _parse_seeds(args.seeds)
    scenarios = list(args.scenarios)
    methods = list(args.methods)

    source_refs = compute_source_reference_scores(root, cfg, seeds, device=device)
    rows: List[Dict[str, Any]] = []
    total = len(seeds) * len(scenarios) * len(methods)
    done = 0
    t0 = time.perf_counter()
    for seed in seeds:
        for scenario in scenarios:
            for method in methods:
                row, _ = run_evolution_episode(
                    root=root, cfg=cfg, method_key=method, scenario=scenario,
                    seed=seed, source_ref_score=source_refs[seed], device=device,
                )
                rows.append(row)
                done += 1
                if done % 10 == 0 or done == total:
                    el = time.perf_counter() - t0
                    print(
                        f"[worker {args.worker_output.name}] {done}/{total} ({el:.1f}s, {el/done:.2f}s/ep) "
                        f"last={scenario}/{method}/s{seed} score={row['formation_score']:.3f} "
                        f"ret={row['direct_adapter_retention']:.3f}",
                        flush=True,
                    )
    out = Path(args.worker_output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("results/triloop/evolution_supplement_test30"))
    parser.add_argument("--seeds", nargs="+", default=["0-29"])
    parser.add_argument("--scenarios", nargs="+", default=list(EVOLUTION_SCENARIOS))
    parser.add_argument("--methods", nargs="+", default=list(EVOLUTION_METHODS))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--skip-traces", action="store_true")
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_output is not None:
        _run_worker(args)
        return

    root = args.root.resolve()
    out_dir = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision(args.precision)
    device = str(resolve_device(args.device))
    cfg = SimConfig() if args.max_steps is None else replace(SimConfig(), max_steps=args.max_steps)
    seeds = _parse_seeds(args.seeds)

    # 1. Run sharded parallel evaluation for evolution + ungated + retention.
    seed_groups = _partition(seeds, args.shards)
    shard_paths: List[Path] = []
    procs: List[Tuple[int, subprocess.Popen]] = []
    started = time.perf_counter()

    def _wait_one() -> None:
        idx, p = procs.pop(0)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Shard {idx} failed with exit code {rc}")

    for idx, group in enumerate(seed_groups):
        sp = shards_dir / f"shard_{idx:02d}.csv"
        shard_paths.append(sp)
        expected_n = len(group) * len(args.scenarios) * len(args.methods)
        if sp.is_file():
            try:
                if len(pd.read_csv(sp)) == expected_n:
                    print(f"[main] Reusing completed shard {sp.name} ({expected_n} rows)", flush=True)
                    continue
            except Exception:
                pass
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--root", str(root),
            "--device", args.device,
            "--precision", args.precision,
            "--seeds", *[str(s) for s in group],
            "--scenarios", *args.scenarios,
            "--methods", *args.methods,
            "--worker-output", str(sp),
        ]
        if args.max_steps is not None:
            cmd.extend(["--max-steps", str(args.max_steps)])
        procs.append((idx, subprocess.Popen(cmd)))
        if len(procs) >= args.max_parallel:
            _wait_one()
    while procs:
        _wait_one()

    df = pd.concat([pd.read_csv(p) for p in shard_paths], ignore_index=True)
    df = df.sort_values(["scenario", "tri_method", "seed"]).reset_index(drop=True)
    df.to_csv(out_dir / "metrics.csv", index=False)

    # Cross-check exact consistency with frozen triloop_main_clean_test30/metrics.csv
    ref_path = root / "results/triloop/triloop_main_clean_test30/metrics.csv"
    consistency: Dict[str, Any] = {}
    if ref_path.is_file() and args.max_steps is None:
        ref_df = pd.read_csv(ref_path)
        for m in ("baseline_causal", "uav_tridomain_coopt"):
            if m in set(df["tri_method"]):
                sub_new = df[df["tri_method"] == m].set_index(["scenario", "seed"])
                sub_ref = ref_df[(ref_df["tri_method"] == m) & (ref_df["scenario"].isin(args.scenarios))].set_index(["scenario", "seed"])
                common = sub_new.index.intersection(sub_ref.index)
                if len(common) > 0:
                    max_diff_score = float(np.max(np.abs(sub_new.loc[common, "formation_score"] - sub_ref.loc[common, "formation_score"])))
                    max_diff_rec = float(np.max(np.abs(sub_new.loc[common, "recovery_time"] - sub_ref.loc[common, "recovery_time"])))
                    consistency[m] = {
                        "matched_episodes": int(len(common)),
                        "max_abs_diff_score": max_diff_score,
                        "max_abs_diff_recovery_time": max_diff_rec,
                    }

    # 2. Export representative closed-loop traces (seed 0) for 3-platform dynamic interaction figure.
    if not args.skip_traces:
        trace_seed = 0 if 0 in seeds else seeds[0]
        ref_s0 = compute_source_reference_scores(root, cfg, [trace_seed], device=device)[trace_seed]
        all_traces: List[Dict[str, Any]] = []
        for sc in TRACE_SCENARIOS:
            for m in ("baseline_causal", "uav_tridomain_coopt"):
                _, tr = run_evolution_episode(
                    root=root, cfg=cfg, method_key=m, scenario=sc,
                    seed=trace_seed, source_ref_score=ref_s0, device=device, record_trace=True,
                )
                all_traces.extend(tr)
        pd.DataFrame(all_traces).to_csv(out_dir / "closed_loop_traces.csv", index=False)

    meta = runtime_metadata(root, device=resolve_device(args.device))
    meta["config"] = {
        "seeds": seeds,
        "scenarios": list(args.scenarios),
        "methods": list(args.methods),
        "max_steps": args.max_steps or cfg.max_steps,
        "codec": DEFAULT_EVIDENCE_CODEC,
        "wall_time_s": round(time.perf_counter() - started, 2),
        "consistency_vs_frozen_main": consistency,
    }
    write_json(out_dir / "metadata.json", meta)

    print("\n=== Evolution Supplement Summary ===")
    cols = [
        "formation_score", "capture_success_medium", "capture_success_strict",
        "recovery_time", "false_update_rate",
        "retained_source_performance", "direct_adapter_retention",
        "direct_adapter_forgetting", "adapter_drift_norm", "anchor_drift_norm",
    ]
    print(df.groupby("tri_method")[cols].mean().round(4))
    print("\nConsistency vs frozen main:", json.dumps(consistency, indent=2))
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
