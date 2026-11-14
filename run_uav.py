"""Run the original protocol with an independently recorded UAV sidecar."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from campe.config import SimConfig
from campe.environment import PursuitEnv
from campe.experiment import _capture_profiles, _domain_for, _initial_info, checkpoint_path
from campe.legacy_aerial import LegacyAerialConfig, LegacyAerialEnv
from campe.policy import AdaptiveController
from campe.runtime import create_run_directory, frozen_checkpoints, resolve_device, runtime_metadata, write_json


def _trace(env, observation, action):
    row = {
        "time_s": env.step_id * env.cfg.dt,
        "target_x": env.target_pos[0], "target_y": env.target_pos[1],
        "estimated_target_x": observation["target_pos"][0], "estimated_target_y": observation["target_pos"][1],
        "target_estimation_error": float(np.linalg.norm(observation["target_pos"] - env.target_pos)),
        "usv_x": env.usv_pos[0], "usv_y": env.usv_pos[1],
        "radius_error": env._geometry()["radius_error"], "aoi": float(np.mean(env.aoi)),
        "per": float(np.mean(env.per_ema)), "control_bytes": env.control_bytes,
        "learning_bytes": env.learning_bytes,
    }
    for index in range(env.cfg.n_auv):
        for axis, name in enumerate(("x", "y")):
            row[f"auv{index}_{name}"] = env.auv_pos[index, axis]
            row[f"auv{index}_velocity_{name}"] = env.auv_vel[index, axis]
            row[f"action{index}_{name}"] = action[index, axis]
    if isinstance(env, LegacyAerialEnv):
        row.update(env.aerial_trace_rows[-1])
        row["rf_bytes"] = env.radio.bytes_sent
        for prefix, measurement in (("camera", env.camera_observation), ("received", env.aerial_observation)):
            target = None if measurement is None else measurement["target"]
            row.update({f"{prefix}_valid": measurement is not None,
                        f"{prefix}_sampled_at": -1.0 if measurement is None else measurement["time"],
                        f"{prefix}_detected": target is not None,
                        f"{prefix}_target_x": 0.0 if target is None else target[0],
                        f"{prefix}_target_y": 0.0 if target is None else target[1],
                        f"{prefix}_confidence": 0.0 if measurement is None else measurement["confidence"],
                        f"{prefix}_surface_x": 0.0 if measurement is None else measurement["surface_current"][0],
                        f"{prefix}_surface_y": 0.0 if measurement is None else measurement["surface_current"][1]})
    return row


def run_case(root, config, aerial_config, scenario, seed, system, device):
    env = PursuitEnv(config, seed) if system == "legacy" else LegacyAerialEnv(config, aerial_config, seed)
    observation = env.reset()
    info = _initial_info(env)
    controller = AdaptiveController(config, "campe", checkpoint_path(root, "td3", config.n_auv), seed=seed, device=str(device))
    trace = [_trace(env, observation, np.zeros((config.n_auv, 2)))]
    started = time.perf_counter()
    while env.step_id < config.max_steps:
        domain = _domain_for(scenario, env.step_id, config.max_steps, 1.0)
        action = controller.act(observation, info)
        next_observation, _, done, next_info = env.step(action, domain, "full_mpc", controller.drift_score, controller.learning_active)
        controller.feedback(observation, next_observation, action, next_info)
        trace.append(_trace(env, next_observation, action))
        observation, info = next_observation, next_info
        if done:
            break
    metrics = {**env.summary(), **_capture_profiles(env, scenario), **controller.summary(),
               "system": system, "scenario": scenario, "seed": seed,
               "wall_time": time.perf_counter() - started}
    events = []
    if isinstance(env, LegacyAerialEnv):
        metrics.update(env.aerial_summary())
        events = env.message_queue.events
    columns = ["event", "time", "seq", "kind", "source", "receiver", "sampled_at", "sent_at", "arrived_at", "consumed_at", "bytes"]
    messages = pd.DataFrame(events) if events else pd.DataFrame(columns=columns)
    return metrics, pd.DataFrame(trace), messages


def _plot(trace, directory, n_auv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    axis.plot(trace.target_x, trace.target_y, "k--", label="Target")
    axis.plot(trace.usv_x, trace.usv_y, label="USV")
    for index in range(n_auv):
        axis.plot(trace[f"auv{index}_x"], trace[f"auv{index}_y"], label=f"AUV {index}")
    if "uav_x" in trace:
        axis.plot(trace.uav_x, trace.uav_y, ":", label="UAV ground track")
    axis.set(xlabel="x (m)", ylabel="y (m)", title="Original-protocol platform trajectories", aspect="equal")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.savefig(directory / "trajectory.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, constrained_layout=True)
    axes[0].plot(trace.time_s, trace.radius_error, label="Radial error")
    axes[0].plot(trace.time_s, trace.target_estimation_error, label="Target estimation error")
    axes[0].set(ylabel="Error (m)")
    axes[0].legend(fontsize=8)
    axes[1].plot(trace.time_s, trace.aoi)
    axes[1].set(xlabel="Time (s)", ylabel="Mean acoustic AoI (s)")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.savefig(directory / "errors_aoi.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--system", choices=("legacy", "legacy_uav", "both"), default="legacy_uav")
    parser.add_argument("--scenarios", choices=("source", "normal", "joint"), nargs="+", default=["source"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--air-fault", choices=("normal", "visual_occlusion", "rf_blackout"), default="normal")
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or (args.max_steps is not None and args.max_steps < 1):
        parser.error("seeds must be nonnegative and max-steps positive")
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    device = resolve_device(args.device)
    before = frozen_checkpoints(root, ("td3_4auv.pt",))
    config = SimConfig() if args.max_steps is None else replace(SimConfig(), max_steps=args.max_steps)
    aerial_config = replace(LegacyAerialConfig(), fault=args.air_fault)
    scenarios = list(dict.fromkeys("source" if name == "normal" else name for name in args.scenarios))
    seeds = list(dict.fromkeys(args.seeds))
    systems = ("legacy", "legacy_uav") if args.system == "both" else (args.system,)
    output = create_run_directory(root, "uav", args.output)
    metadata = json.loads(json.dumps({"runtime": runtime_metadata(root, device), "config": asdict(config),
                                      "aerial_config": asdict(aerial_config), "scenarios": scenarios,
                                      "seeds": seeds, "systems": systems}))
    metadata_path = output / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise RuntimeError("Source/runtime/configuration changed; select a new run directory")
    write_json(metadata_path, metadata)
    rows = []
    for scenario in scenarios:
        for seed in seeds:
            for system in systems:
                directory = output / "episodes" / f"{scenario}_seed{seed}_{system}"
                directory.mkdir(parents=True, exist_ok=True)
                required = [directory / name for name in ("metrics.json", "trace.csv", "messages.csv", "trajectory.png", "errors_aoi.png")]
                if all(path.exists() for path in required):
                    metrics = json.loads(required[0].read_text())
                else:
                    metrics, trace, messages = run_case(root, config, aerial_config, scenario, seed, system, device)
                    trace.to_csv(directory / "trace.csv", index=False)
                    messages.to_csv(directory / "messages.csv", index=False)
                    _plot(trace, directory, config.n_auv)
                    write_json(directory / "metrics.json", metrics)
                rows.append(metrics)
                pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
                print(f"[{scenario}/seed{seed}/{system}] {metrics['mission_outcome_medium']} radius={metrics['radius_error']:.3f} m", flush=True)
    if frozen_checkpoints(root, ("td3_4auv.pt",)) != before:
        raise RuntimeError("Frozen checkpoint hashes changed during the experiment")
    summary = pd.DataFrame(rows).groupby(["scenario", "system"], sort=False).agg(
        episodes=("seed", "size"), successes=("capture_success_medium", "sum"), radius_error_m=("radius_error", "mean")
    ).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    write_json(output / "run_report.json", {"status": "complete", "episodes": len(rows),
                                           "checkpoint_hashes_unchanged": True, "summary": summary.to_dict("records")})
    print(json.dumps({"status": "complete", "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
