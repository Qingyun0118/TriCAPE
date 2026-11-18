"""Independent, staged three-domain experiments; never dispatch through legacy."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import chi2

from .experiment import _capture_profiles, checkpoint_path
from .tri_config import CONFIGS, SCENARIOS, TriDomainConfig, capture_scenario_name, physical_change_times
from .tri_controller import EvidenceAwareController
from .tri_environment import TriDomainEnv


P0_CONFIGS = ("C0", "C1", "Oracle")


def recovery_events(errors, dt):
    """One loss interval, including its five-second confirmation, per event."""
    errors = np.asarray(errors, dtype=float)
    result = []
    index, hold = 0, int(round(5.0 / dt))
    while index < len(errors):
        if errors[index] <= 7.0:
            index += 1
            continue
        start = index
        recovered = next((j for j in range(start, len(errors) - hold + 1)
                          if np.all(errors[j:j + hold] < 3.5)), None)
        if recovered is None:
            result.append({"start": (start + 1) * dt,
                           "duration": (len(errors) - start) * dt, "censored": True})
            break
        end = recovered + hold - 1
        result.append({"start": (start + 1) * dt,
                       "duration": (end - start) * dt, "censored": False})
        index = end + 1
    return result


def adaptation_time(scores, change_times, dt):
    scores = np.asarray(scores, dtype=float)
    if not change_times:
        return None, False
    shift = int(round(change_times[0] / dt))
    if shift >= len(scores):
        return None, True
    before = scores[max(0, shift - int(round(30 / dt))):shift]
    if not len(before):
        return None, True
    threshold, hold = 0.9 * float(np.mean(before)), int(round(10 / dt))
    for end in range(shift + hold - 1, len(scores)):
        if float(np.mean(scores[end - hold + 1:end + 1])) >= threshold:
            return float((end + 1) * dt - change_times[0]), False
    return float(len(scores) * dt - change_times[0]), True


def compute_metrics(env, controller, trace, config_name, scenario, seed, elapsed):
    dt = env.cfg.dt
    delta = trace["target_estimate"] - trace["target_true"]
    errors = np.linalg.norm(delta, axis=1)
    nees = np.asarray([e @ np.linalg.solve(p[:2, :2], e)
                       for e, p in zip(delta, trace["target_cov"])])
    changes = physical_change_times(scenario, env.tri_config)
    first_events = {"S2": (45.,), "S5": (50.,), "S6": (45.,), "S7": (45.,)}
    adapt, adapt_censored = adaptation_time(env.score_history, first_events.get(scenario, changes), dt)
    # These masks are for evaluation only, never for controller inputs.
    times = trace["time"] - dt
    if scenario in {"S2", "S5", "S7"} or not changes:
        unchanged = np.ones(len(times), dtype=bool)
    else:
        unchanged = times < changes[0]
    events = recovery_events(errors, dt)
    metrics = {
        **env.summary(), **_capture_profiles(env, capture_scenario_name(scenario)),
        **controller.summary(),
        "config": config_name, "scenario": scenario, "seed": int(seed),
        "oracle": bool(CONFIGS[config_name].oracle), "method": "campe", "planner": "full_mpc",
        "backbone": "td3", "n_auv": 4, "steps": int(env.step_id),
        "mean_score": float(np.mean(env.score_history)),
        # The registered metric is mean Euclidean error, despite its RMSE name.
        "target_rmse": float(np.mean(errors)),
        "nees_mean": float(np.mean(nees)),
        "nees_in95": float(np.mean((nees >= chi2.ppf(.025, 2)) & (nees <= chi2.ppf(.975, 2)))),
        "loss_time": float(np.sum(errors > 7) * dt),
        "reacq_time": float(np.mean([e["duration"] for e in events])) if events else 0.0,
        "reacq_events": events, "reacq_censored_count": sum(e["censored"] for e in events),
        "current_err": float(np.mean(np.linalg.norm(trace["current_estimate"] - trace["current_true"], axis=1))),
        "aoi_mean": float(np.mean(trace["aoi"])),
        "adapt_time": adapt, "adapt_censored": adapt_censored,
        "false_update_rate": float(np.mean(trace["learning_active"][unchanged])) if np.any(unchanged) else None,
        "kappa_err_final": float(abs(trace["kappa_hat"][-1] - env.tri_config.kappa)),
        "kappa_err_mean": float(np.mean(np.abs(trace["kappa_hat"] - env.tri_config.kappa))),
        "mapping_learned": False, "health_learned": False,
        "energy": float(env.energy), "need_bytes": float(env.need_bytes),
        "evidence_bytes": float(env.evidence_bytes), "rf_bytes": float(env.radio.bytes_sent),
        "uav_energy": float(env.uav.energy) if CONFIGS[config_name].uav_mode != "none" else 0.,
        "camera_detections": int(env.camera_detections),
        "camera_true_detections": int(env.camera_true_detections),
        "joint_iterations": int(env.joint_iterations),
        "evidence_effective_count": int(getattr(env, "evidence_effective_count", 0)),
        "wall_time": float(elapsed), "device": str(controller.device),
        "budget_ok": all(r["control"] + r["need"] + r["evidence"] + r["learning"]
                         <= env.cfg.total_bandwidth * dt + 1e-8 for r in env.slot_usage),
    }
    return metrics


def run_tri_episode(root: Path, config: TriDomainConfig, config_name: str, scenario: str,
                    seed: int, device="cuda", retain_controller=False):
    """P0 episode. Raw truth is read solely in the post-step evaluation block."""
    if config_name not in P0_CONFIGS:
        raise ValueError("P1–P3 methods are unavailable until their preceding stage gates pass")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown three-domain scenario: {scenario}")
    flags = CONFIGS[config_name]
    env = TriDomainEnv(config, flags, scenario, seed=seed)
    obs, info = env.reset(), env.controller_info()
    controller = EvidenceAwareController(config.sim, "campe", checkpoint_path(Path(root), "td3", 4),
                                         seed=seed, device=str(device), tri_config=config)
    rows = {}
    started = time.perf_counter()
    while env.step_id < config.sim.max_steps:
        controller.set_evidence(env.effective_evidence, flags, obs)
        action = controller.act(obs, info)
        learning_active = controller.learning_active
        nxt, _, done, next_info = env.step(action, planner="full_mpc", drift=controller.drift_score,
                                          learning_active=learning_active)
        controller.feedback(obs, nxt, action, next_info)
        # Evaluation begins here. None of these values feed act/feedback/planning.
        evaluation = env.evaluation_state()
        evidence = env.effective_evidence
        prior = controller.evidence_residual_prior
        row = {
            "time": env.step_id * config.sim.dt,
            "target_true": env.target_pos.copy(), "target_estimate": env.cached_target.copy(),
            "target_velocity_true": env.target_vel.copy(), "target_velocity_estimate": env.cached_target_vel.copy(),
            "target_cov": env.target_cov.copy(), "target_cov_trace": np.trace(env.target_cov[:2, :2]),
            "auv_pos": env.auv_pos.copy(), "usv_pos": env.usv_pos.copy(), "uav_pos": env.uav.pos.copy(),
            "aoi": env.aoi.copy(), "per": env.per_ema.copy(),
            "trust": np.asarray(list(env.source_health.values())), "kappa_hat": env.kappa_hat,
            "current_estimate": env.current_estimate.copy(),
            "current_true": np.asarray(evaluation["current_true"]),
            "target_depth": evaluation["target_depth"],
            "evidence_current": np.zeros(2) if evidence is None else np.asarray(evidence["c_deep"]),
            "evidence_reliability": 0. if evidence is None else evidence["reliability"],
            "evidence_change_flag": 0. if evidence is None else evidence["change_flag"],
            "evidence_change_age": 0. if evidence is None else evidence["change_age"],
            "evidence_maneuver_prob": 0. if evidence is None else evidence["maneuver_prob"],
            "rate_multiplier": controller.evidence_rate_multiplier,
            "weight_multiplier": controller.evidence_weight_multiplier,
            "residual_prior": np.zeros(2) if prior is None else prior[0],
            "prior_beta": 0. if prior is None else prior[1],
            "update_weight": controller.update_weight, "model_drift_score": controller.model_drift_score,
            "learning_active": learning_active, "N_T": env.needs_T, "N_C": env.needs_C,
            "score_true": env.score_history[-1], "score_estimate": next_info["score"],
            "adapter": controller.adapter.copy(), "action": action.copy(),
        }
        for key, value in row.items():
            rows.setdefault(key, []).append(value)
        obs, info = nxt, next_info
        if done:
            break
    trace = {key: np.asarray(value) for key, value in rows.items()}
    metrics = compute_metrics(env, controller, trace, config_name, scenario, seed, time.perf_counter() - started)
    return metrics, trace, controller if retain_controller else None


def run_job(job):
    """Process worker with isolated, explicit CUDA setup and atomic artifacts."""
    from .runtime import resolve_device, write_json
    root, directory, config, config_name, scenario, seed, device = job
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    actual = resolve_device(device)
    directory = Path(directory)
    metrics_path, trace_path = directory / "metrics.json", directory / "trajectory.npz"
    if metrics_path.is_file() and trace_path.is_file():
        import json
        return json.loads(metrics_path.read_text())
    metrics, trace, _ = run_tri_episode(Path(root), config, config_name, scenario, seed, actual)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = trace_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **trace)
    temporary.replace(trace_path)
    write_json(metrics_path, metrics)
    return metrics
