"""Reproducible component, regression, baseline, and tri-domain validation.

Historical results are read directly from the bundled archive. New experiments
write only to the selected output directory and keep per-episode checkpoints so
an interrupted evaluation can resume under the same code and runtime.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib.metadata
import io
import json
import platform
from pathlib import Path
import sys
import tarfile
import time
import unittest
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import SimConfig
from .environment import PursuitEnv
from .experiment import _capture_profiles, _domain_for, _initial_info, checkpoint_path, run_episode
from .policy import AdaptiveController


OFFICIAL_ROWS = {
    "domain_shift": 80,
    "adaptation": 240,
    "safety_ablation": 330,
    "control_plane": 300,
    "robustness": 400,
    "sensitivity": 200,
}
ARCHIVE_KEYS = {
    "domain_shift": ["scenario", "method", "planner", "seed"],
    "adaptation": ["scenario", "method", "seed"],
    "safety_ablation": ["scenario", "ablation", "seed"],
    "control_plane": ["scenario", "planner", "seed"],
    "robustness": ["scenario", "method", "seed"],
    "sensitivity": ["sensitivity_parameter", "sensitivity_value", "scenario", "method", "planner", "backbone", "n_auv", "seed"],
}
MAIN_METRICS = (
    "formation_score", "final_performance", "radius_error", "max_angle_gap",
    "target_inside_fraction", "aoi", "per", "auv_energy", "usv_distance",
)
METHODS = ("source_only", "ctta", "campe")
ADAPTATION_SCENARIOS = ("gradual", "sudden", "joint", "recurrent")
CONTROL_SCENARIOS = (
    "mobile_shadow", "adversarial_mix", "relay_intercept", "blackout_chase", "direction_switch",
)
SYSTEM_SCENARIOS = ("normal", "joint", "visual_occlusion", "rf_blackout", "acoustic_blackout")
TIMING_METRICS = {"wall_time", "online_adaptation_time", "inference_time_ms", "inference_ms", "adaptation_ms"}


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable in this process. Run in the GPU-accessible "
                "host rlenv environment, or explicitly select --device cpu for debugging."
            )
        probe = torch.arange(8, device=device)
        if int((probe * probe).sum().item()) != 140:
            raise RuntimeError("CUDA tensor verification failed")
    return device


def runtime_metadata(root: Path, device: torch.device) -> dict[str, Any]:
    versions = {}
    for name in ("numpy", "pandas", "scipy", "matplotlib", "torch", "Pillow"):
        versions[name] = importlib.metadata.version(name)
    sources = sorted((root / "campe").glob("*.py")) + [root / "run_system_validation.py"]
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "versions": versions,
        "device": str(device),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "source_hashes": {str(path.relative_to(root)): sha256(path) for path in sources},
        "checkpoint_sha256": sha256(checkpoint_path(root, "td3", 4)),
        "archive_sha256": sha256(root / "CAMPE_V3_FINAL_ARTIFACTS.tar.gz"),
        "sim_config": asdict(SimConfig()),
        "torch_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _fingerprint(metadata: dict[str, Any], specification: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps({"runtime": metadata, "specification": specification}, default=_json_value))


def _resume_directory(directory: Path, fingerprint: dict[str, Any]) -> None:
    path = directory / "fingerprint.json"
    if path.exists() and json.loads(path.read_text()) != fingerprint:
        raise RuntimeError(
            f"Resume fingerprint differs for {directory}. Select a new --output directory "
            "to evaluate the changed code, configuration, checkpoint, or device."
        )
    directory.mkdir(parents=True, exist_ok=True)
    write_json(path, fingerprint)


def load_official_results(root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Check all six released tables, including key and seed completeness."""
    from validate_v2 import _validate_frame

    tables: dict[str, pd.DataFrame] = {}
    validations = []
    errors = []
    archive = root / "CAMPE_V3_FINAL_ARTIFACTS.tar.gz"
    with tarfile.open(archive, "r:gz") as bundle:
        for name, expected_rows in OFFICIAL_ROWS.items():
            member = f"results/{name}_raw.csv"
            try:
                stream = bundle.extractfile(member)
            except KeyError:
                stream = None
            if stream is None:
                errors.append(f"Missing bundled table {member}")
                continue
            frame = pd.read_csv(stream)
            tables[name] = frame
            result = _validate_frame(frame, member)
            table_errors = result["errors"]
            if len(frame) != expected_rows:
                table_errors.append(f"Expected {expected_rows} rows, found {len(frame)}")
            keys = ARCHIVE_KEYS[name]
            missing = [key for key in keys if key not in frame]
            if missing:
                table_errors.append(f"Missing protocol key columns {missing}")
            else:
                duplicates = int(frame.duplicated(keys).sum())
                if duplicates:
                    table_errors.append(f"Found {duplicates} duplicate experiment keys")
                expected_seeds = set(range(5 if name == "sensitivity" else 10))
                groups = [key for key in keys if key != "seed"]
                for key, group in frame.groupby(groups, dropna=False):
                    seeds = set(group["seed"].tolist())
                    if seeds != expected_seeds:
                        table_errors.append(f"Incomplete seeds for {key}: {sorted(seeds)}")
            for profile in ("loose", "medium", "strict"):
                columns = [f"outcome_{label}_{profile}" for label in ("success", "escape", "collision", "border", "timeout")]
                if all(column in frame for column in columns):
                    if not frame[columns].isin([0, 1]).all().all():
                        table_errors.append(f"Nonbinary {profile} outcome flags")
                    capture = f"capture_success_{profile}"
                    if capture in frame and not np.array_equal(frame[capture].to_numpy(), frame[columns[0]].to_numpy()):
                        table_errors.append(f"Capture and success flags disagree for {profile}")
            validations.append(result)
            errors.extend(f"{name}: {error}" for error in table_errors)
    report = {
        "status": "passed" if not errors else "failed",
        "archive_sha256": sha256(archive),
        "expected_rows": sum(OFFICIAL_ROWS.values()),
        "actual_rows": sum(len(frame) for frame in tables.values()),
        "files": validations,
        "errors": errors,
    }
    return tables, report


def capture_legacy_reference(root: Path, method: str, device: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Record the unmodified Joint/seed-0 legacy execution at every control tick."""
    cfg = SimConfig()
    env = PursuitEnv(cfg, seed=0)
    obs = env.reset()
    info = _initial_info(env)
    controller = AdaptiveController(cfg, method, checkpoint_path(root, "td3", 4), seed=0, device=device)
    state_names = ("auv_pos", "auv_vel", "target_pos", "target_vel", "usv_pos")
    arrays: dict[str, list[Any]] = {f"state_{name}": [getattr(env, name).copy()] for name in state_names}
    arrays.update({f"obs_{name}": [value.copy()] for name, value in obs.items()})
    arrays["actions"] = []
    while env.step_id < cfg.max_steps:
        domain = _domain_for("joint", env.step_id, cfg.max_steps, 1.0)
        action = controller.act(obs, info)
        next_obs, _, done, next_info = env.step(
            action, domain, planner="full_mpc", drift=controller.drift_score,
            learning_active=controller.learning_active,
        )
        controller.feedback(obs, next_obs, action, next_info)
        arrays["actions"].append(action.copy())
        for name in state_names:
            arrays[f"state_{name}"].append(getattr(env, name).copy())
        for name, value in next_obs.items():
            arrays[f"obs_{name}"].append(value.copy())
        for name, value in next_info.items():
            arrays.setdefault(f"info_{name}", []).append(value)
        obs, info = next_obs, next_info
        if done:
            break
    metrics = env.summary()
    metrics.update(_capture_profiles(env, "joint"))
    metrics.update(controller.summary())
    return {name: np.asarray(values) for name, values in arrays.items()}, metrics


def run_regression(root: Path, output: Path, device: torch.device) -> dict[str, Any]:
    reference = output / "reference_before"
    metadata_path = reference / "metadata.json"
    if not metadata_path.exists():
        report = {"status": "failed", "errors": [f"Missing reference runtime metadata: {metadata_path}"]}
        write_json(output / "regression_validation.json", report)
        return report
    reference_metadata = json.loads(metadata_path.read_text())
    actual_runtime = {
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "checkpoint_sha256": sha256(checkpoint_path(root, "td3", 4)),
    }
    runtime_errors = [
        f"Reference {name} differs: {reference_metadata.get(name)!r} != {value!r}"
        for name, value in actual_runtime.items() if reference_metadata.get(name) != value
    ]
    if runtime_errors:
        report = {"status": "failed", "errors": runtime_errors}
        write_json(output / "regression_validation.json", report)
        return report
    reports = []
    for method in METHODS:
        archive = reference / f"{method}.npz"
        metric_file = reference / f"{method}_metrics.json"
        if not archive.exists() or not metric_file.exists():
            reports.append({"method": method, "status": "failed", "errors": [f"Missing pre-change reference in {reference}"]})
            continue
        arrays, metrics = capture_legacy_reference(root, method, str(device))
        errors = []
        max_error = {}
        with np.load(archive, allow_pickle=False) as previous:
            if set(previous.files) != set(arrays):
                errors.append("Reference and current array keys differ")
            for name in previous.files:
                if name not in arrays:
                    continue
                expected, actual = previous[name], arrays[name]
                if expected.shape != actual.shape:
                    errors.append(f"{name}: shape {actual.shape} != {expected.shape}")
                    continue
                if not np.array_equal(expected, actual):
                    difference = float(np.max(np.abs(actual - expected)))
                    errors.append(f"{name}: differs, maximum absolute error {difference:.10g}")
                    max_error[name] = difference
        expected_metrics = json.loads(metric_file.read_text())
        for key, expected in expected_metrics.items():
            if key in TIMING_METRICS or key.endswith("_ms"):
                continue
            if key not in metrics:
                errors.append(f"Missing metric {key}")
            elif metrics[key] != expected:
                errors.append(f"{key}: {metrics[key]} != {expected}")
        np.savez_compressed(output / f"regression_{method}.npz", **arrays)
        write_json(output / f"regression_{method}_metrics.json", metrics)
        reports.append({"method": method, "status": "passed" if not errors else "failed", "errors": errors, "max_absolute_error": max_error})
        print(f"[regression] {method}: {reports[-1]['status']}", flush=True)
    report = {"status": "passed" if all(item["status"] == "passed" for item in reports) else "failed", "runtime": actual_runtime, "methods": reports}
    write_json(output / "regression_validation.json", report)
    return report


def _baseline_jobs() -> list[dict[str, Any]]:
    jobs = []
    for scenario in ADAPTATION_SCENARIOS:
        for method in METHODS:
            for seed in range(10):
                jobs.append({"family": "adaptation", "scenario": scenario, "method": method, "planner": "full_mpc", "seed": seed})
    for scenario in CONTROL_SCENARIOS:
        for planner in ("fim", "full_mpc"):
            for seed in range(10):
                jobs.append({"family": "control_plane", "scenario": scenario, "method": "campe", "planner": planner, "seed": seed})
    return jobs


def _job_name(job: dict[str, Any]) -> str:
    return f"{job['family']}_{job['scenario']}_{job['method']}_{job['planner']}_seed{job['seed']}"


def compare_baseline(rows: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    comparisons = []
    for row in rows.to_dict(orient="records"):
        historic = tables[row["family"]]
        match = historic[
            (historic.method == row["method"]) & (historic.scenario == row["scenario"])
            & (historic.planner == row["planner"]) & (historic.seed == row["seed"])
        ]
        if len(match) != 1:
            comparisons.append({"job": _job_name(row), "errors": [f"Found {len(match)} historical matches"]})
            continue
        expected = match.iloc[0]
        errors = []
        differences = {}
        for profile in ("loose", "medium", "strict"):
            name = f"mission_outcome_{profile}"
            if row[name] != expected[name]:
                errors.append(f"{name}: {row[name]} != {expected[name]}")
        for name in MAIN_METRICS:
            actual, reference = float(row[name]), float(expected[name])
            absolute = abs(actual - reference)
            relative = absolute / max(abs(reference), 1e-12)
            differences[name] = {"actual": actual, "reference": reference, "absolute_error": absolute, "relative_error": relative}
            if not np.isfinite(actual) or not np.isclose(actual, reference, rtol=0.01, atol=1e-4):
                errors.append(f"{name}: {actual:.10g} != {reference:.10g} within rtol=0.01, atol=0.0001")
        comparisons.append({"job": _job_name(row), "errors": errors, "differences": differences})
    failures = [item for item in comparisons if item["errors"]]
    return {
        "status": "passed" if len(rows) == 220 and not failures else "failed",
        "expected_episodes": 220,
        "completed_episodes": len(rows),
        "failed_episodes": len(failures),
        "rtol": 0.01,
        "atol": 1e-4,
        "comparisons": comparisons,
    }


def run_baseline(root: Path, output: Path, device: torch.device, metadata: dict[str, Any], tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Use the same matmul precision as the released official stage runner."""
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    baseline_metadata = dict(metadata, float32_matmul_precision="high")
    try:
        return _run_baseline(root, output, device, baseline_metadata, tables)
    finally:
        torch.set_float32_matmul_precision(previous_precision)


def _run_baseline(root: Path, output: Path, device: torch.device, metadata: dict[str, Any], tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    directory = output / "baseline"
    jobs = _baseline_jobs()
    baseline_runtime = dict(metadata)
    legacy_sources = {"campe/config.py", "campe/environment.py", "campe/policy.py", "campe/experiment.py"}
    baseline_runtime["source_hashes"] = {name: digest for name, digest in metadata["source_hashes"].items() if name in legacy_sources}
    _resume_directory(directory, _fingerprint(baseline_runtime, {"jobs": jobs, "rtol": 0.01, "atol": 1e-4}))
    rows = []
    for index, job in enumerate(jobs, start=1):
        path = directory / f"{_job_name(job)}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if any(row.get(key) != value for key, value in job.items()):
                raise RuntimeError(f"Saved episode key differs: {path}")
        else:
            started = time.perf_counter()
            row, _ = run_episode(root, SimConfig(), job["method"], job["scenario"], job["seed"], planner=job["planner"], device=str(device))
            row.update(job)
            row["validation_seconds"] = time.perf_counter() - started
            write_json(path, row)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "baseline_raw.csv", index=False)
        print(f"[baseline {index}/{len(jobs)}] {_job_name(job)}: {row['mission_outcome_medium']}", flush=True)
    frame = pd.DataFrame(rows)
    report = compare_baseline(frame, tables)
    report["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    report["aggregate"] = json.loads(frame.groupby(["family", "method", "planner"])[["capture_success_medium", *MAIN_METRICS]].mean().reset_index().to_json(orient="records"))
    write_json(output / "baseline_validation.json", report)
    return report


def _plot_integration(trace: pd.DataFrame, messages: pd.DataFrame, destination: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    trajectory, position_error, ages, latency = axes.flat
    for prefix, label in [("target", "Target"), ("usv", "USV"), ("uav", "UAV")]:
        if {f"{prefix}_x", f"{prefix}_y"}.issubset(trace.columns):
            trajectory.plot(trace[f"{prefix}_x"], trace[f"{prefix}_y"], label=label)
    for index in range(4):
        prefix = f"auv{index}"
        if {f"{prefix}_x", f"{prefix}_y"}.issubset(trace.columns):
            trajectory.plot(trace[f"{prefix}_x"], trace[f"{prefix}_y"], alpha=0.7, label=f"AUV {index + 1}")
    trajectory.set(xlabel="x (m)", ylabel="y (m)", title="Platform trajectories", aspect="equal")
    handles, _ = trajectory.get_legend_handles_labels()
    if handles:
        trajectory.legend(fontsize=7)
    clock = trace["time_s"] if "time_s" in trace else trace.index * 0.5
    for column, label in [("target_error", "Target estimate"), ("target_estimation_error", "Target estimate"), ("radius_error", "Radial error")]:
        if column in trace:
            position_error.plot(clock, trace[column], label=label)
    position_error.set(xlabel="Time (s)", ylabel="Error (m)", title="Estimation and formation")
    if position_error.lines:
        position_error.legend(fontsize=8)
    for column in ("aoi", "rf_aoi", "command_age", "target_aoi"):
        if column in trace:
            ages.plot(clock, trace[column], label=column)
    ages.set(xlabel="Time (s)", ylabel="Age (s)", title="Information and command ages")
    if ages.lines:
        ages.legend(fontsize=8)
    if {"arrived_at", "sent_at"}.issubset(messages.columns):
        delivered = messages[messages.arrived_at.notna() & messages.sent_at.notna()]
        if "event" in delivered:
            delivered = delivered[delivered.event.isin(["arrive", "consume"])]
        packet_keys = [column for column in ("source", "receiver", "kind", "seq") if column in delivered]
        if packet_keys:
            delivered = delivered.drop_duplicates(packet_keys)
        if len(delivered):
            transport_delay = (delivered.arrived_at - delivered.sent_at).to_numpy(dtype=float)
            latency.hist(transport_delay, bins=30, alpha=0.5, label="Link transport")
            if "consumed_at" in messages:
                consumed = messages[messages.consumed_at.notna() & messages.arrived_at.notna()]
                if "event" in consumed:
                    consumed = consumed[consumed.event == "consume"]
                if packet_keys:
                    consumed = consumed.drop_duplicates(packet_keys)
                if len(consumed):
                    latency.hist((consumed.consumed_at - consumed.arrived_at).to_numpy(dtype=float), bins=30, alpha=0.5, label="Arrival to consumption")
                    if "sampled_at" in consumed:
                        latency.hist((consumed.consumed_at - consumed.sampled_at).to_numpy(dtype=float), bins=30, alpha=0.4, label="Sample to consumption")
            if {"executed_at", "sampled_at"}.issubset(messages.columns):
                executed = messages[(messages.event == "execute") & messages.executed_at.notna()]
                if len(executed):
                    latency.hist((executed.executed_at - executed.sampled_at).to_numpy(dtype=float), bins=30, alpha=0.4, label="Command sample to execution")
            latency.legend(fontsize=7)
    latency.set(xlabel="Delay or information age (s)", ylabel="Messages", title="Transport and consumption timing")
    figure.suptitle(title)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _plot_sensing(trace: pd.DataFrame, destination: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    positions, detection, surface, errors = axes.flat
    positions.plot(trace.target_x, trace.target_y, label="True target")
    positions.plot(trace.estimated_target_x, trace.estimated_target_y, label="USV estimate", alpha=0.8)
    exposures = trace[trace.camera_valid.astype(bool)].drop_duplicates("camera_sampled_at")
    observed = exposures[exposures.camera_detected.astype(bool)]
    if len(observed):
        positions.scatter(observed.camera_target_x, observed.camera_target_y, s=12, label="UAV detections", color="tab:green")
        true_x = np.interp(observed.camera_sampled_at, trace.time_s, trace.target_x)
        true_y = np.interp(observed.camera_sampled_at, trace.time_s, trace.target_y)
        errors.scatter(observed.camera_sampled_at, observed.camera_target_x - true_x, s=9, label="x error")
        errors.scatter(observed.camera_sampled_at, observed.camera_target_y - true_y, s=9, label="y error")
        sigma = np.sqrt(observed.camera_cov_xx.to_numpy(dtype=float))
        errors.plot(observed.camera_sampled_at, 1.96 * sigma, color="gray", linestyle="--", linewidth=0.8, label="x 95% noise interval")
        errors.plot(observed.camera_sampled_at, -1.96 * sigma, color="gray", linestyle="--", linewidth=0.8)
        errors.legend(fontsize=8)
    positions.set(xlabel="x (m)", ylabel="y (m)", title="Target observations and estimates", aspect="equal")
    positions.legend(fontsize=8)
    detection.step(exposures.camera_sampled_at, exposures.camera_detected.astype(int), where="post", label="Detected")
    detection.plot(exposures.camera_sampled_at, exposures.camera_confidence, label="Confidence", alpha=0.7)
    detection.set(xlabel="Exposure time (s)", ylabel="Detection / confidence", ylim=(-0.05, 1.05), title="UAV visual availability")
    detection.legend(fontsize=8)
    received = trace[trace.surface_valid.astype(bool)].drop_duplicates("surface_sampled_at")
    surface.plot(received.surface_sampled_at, received.surface_current_x, label="Surface current x")
    surface.plot(received.surface_sampled_at, received.surface_current_y, label="Surface current y")
    surface.set(xlabel="Measurement time (s)", ylabel="Measured current (m/s)", title="Surface sensing received by USV")
    surface.legend(fontsize=8)
    errors.set(xlabel="Exposure time (s)", ylabel="Camera position error (m)", title="Detection errors at measurement time")
    figure.suptitle(title)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def run_integration(root: Path, output: Path, device: torch.device, metadata: dict[str, Any]) -> dict[str, Any]:
    from .tridomain import TriDomainConfig, run_system_episode

    directory = output / "integration"
    config = TriDomainConfig()
    jobs = [(scenario, enabled, seed) for scenario in SYSTEM_SCENARIOS for enabled in (False, True) for seed in range(3)]
    _resume_directory(directory, _fingerprint(metadata, {"config": asdict(config), "jobs": jobs}))
    rows = []
    failures = []
    for index, (scenario, enabled, seed) in enumerate(jobs, start=1):
        name = f"{scenario}_{'with_uav' if enabled else 'without_uav'}_seed{seed}"
        metrics_path = directory / f"{name}_metrics.json"
        trace_path = directory / f"{name}_trace.csv"
        messages_path = directory / f"{name}_messages.csv"
        if metrics_path.exists() and trace_path.exists() and messages_path.exists():
            metrics = json.loads(metrics_path.read_text())
            trace, messages = pd.read_csv(trace_path), pd.read_csv(messages_path)
        else:
            metrics, trace, messages = run_system_episode(root, SimConfig(), config, scenario, seed, device=str(device), with_uav=enabled)
            trace.to_csv(trace_path, index=False)
            messages.to_csv(messages_path, index=False)
            write_json(metrics_path, metrics)
        row = dict(metrics, system_scenario=scenario, with_uav=enabled, seed=seed)
        errors = validate_system_episode(trace, messages, row)
        if errors:
            failures.append({"episode": name, "errors": errors})
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "integration_raw.csv", index=False)
        if not (directory / f"{name}.png").exists():
            _plot_integration(trace, messages, directory / f"{name}.png", name)
        if enabled and seed == 0 and not (directory / f"{name}_sensing.png").exists():
            _plot_sensing(trace, directory / f"{name}_sensing.png", name)
        print(f"[integration {index}/{len(jobs)}] {name}: {'failed' if errors else 'passed'}", flush=True)
    report = {"status": "passed" if not failures and len(rows) == 30 else "failed", "expected_episodes": 30, "completed_episodes": len(rows), "failures": failures}
    write_json(output / "integration_validation.json", report)
    return report


def validate_system_episode(trace: pd.DataFrame, messages: pd.DataFrame, metrics: dict[str, Any]) -> list[str]:
    """Integration invariants shared by fresh and resumed episodes."""
    from validate_v2 import _validate_frame

    errors = []
    errors.extend(_validate_frame(pd.DataFrame([metrics]), "system_episode")["errors"])
    required_trace = {"time_s", "target_x", "target_y", "usv_x", "usv_y", "aoi", "radius_error"}
    missing_trace = sorted(required_trace.difference(trace.columns))
    if missing_trace:
        errors.append(f"Missing trace columns {missing_trace}")
    required_messages = {"event", "time", "seq", "kind", "source", "receiver", "sampled_at", "sent_at", "arrived_at", "consumed_at", "bytes"}
    missing_messages = sorted(required_messages.difference(messages.columns))
    if missing_messages:
        errors.append(f"Missing message event columns {missing_messages}")
    if len(messages) == 0:
        errors.append("Episode recorded no communication events")
    if len(trace) != 301:
        errors.append(f"Expected initial state plus 300 transitions, found {len(trace)} rows")
    numeric = trace.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        errors.append("Trace contains nonfinite numeric state")
    if "time_s" in trace and not np.allclose(trace.time_s.to_numpy(), np.arange(len(trace)) * 0.5):
        errors.append("Trace time convention differs from the 0.5 s control clock")
    for column in ("uav_z",):
        if column in trace and metrics.get("with_uav", False) and not trace[column].between(10 - 1e-9, 80 + 1e-9).all():
            errors.append("UAV altitude violates configured default bounds")
    for column, limit in (("uav_speed", 8.0), ("uav_acceleration", 3.0)):
        if column in trace and (trace[column] > limit + 1e-8).any():
            errors.append(f"{column} exceeds {limit}")
    if {"sampled_at", "sent_at", "arrived_at"}.issubset(messages.columns):
        sent = messages[messages.sent_at.notna()]
        if (sent.sampled_at > sent.sent_at + 1e-9).any():
            errors.append("A message was sent before its measurement existed")
        arrived = messages[messages.arrived_at.notna()]
        if (arrived.sent_at > arrived.arrived_at + 1e-9).any():
            errors.append("A message arrived before transmission")
        if "consumed_at" in messages:
            consumed = messages[messages.consumed_at.notna() & messages.arrived_at.notna()]
            if (consumed.consumed_at < consumed.arrived_at - 1e-9).any():
                errors.append("A receiver consumed a message before arrival")
    for key in ("state_finite", "motion_constraints_ok", "bandwidth_ok", "causality_ok", "watchdog_ok"):
        if key not in metrics:
            errors.append(f"Missing episode invariant {key}")
        elif not metrics[key]:
            errors.append(f"Episode reported {key}=False")
    if not missing_messages:
        consumed = messages[messages.event == "consume"]
        consumed_at = {
            f"{row.source}/{row.receiver}/{row.kind}/{row.seq}": float(row.consumed_at)
            for row in consumed.itertuples()
        }
        executed = messages[messages.event == "execute"]
        if len(executed) == 0:
            errors.append("No acoustic command reached physical execution")
        elif "executed_at" not in executed:
            errors.append("Command execution events lack executed_at")
        else:
            execution_times = executed.executed_at.to_numpy(dtype=float)
            if not np.isfinite(execution_times).all() or not np.allclose(execution_times / 0.5, np.round(execution_times / 0.5), atol=1e-9):
                errors.append("A command executed outside the 0.5 s control boundary")
            for row in executed.itertuples():
                identity = f"{row.source}/{row.receiver}/{row.kind}/{row.seq}"
                accepted_at = consumed_at.get(identity)
                if accepted_at is None or row.executed_at < accepted_at - 1e-9:
                    errors.append(f"Command executed before cache acceptance: {identity}")
                    break
                evidence = getattr(row, "evidence", [])
                if isinstance(evidence, str):
                    try:
                        evidence = ast.literal_eval(evidence)
                    except (ValueError, SyntaxError):
                        errors.append(f"Invalid evidence log for {identity}")
                        break
                if not isinstance(evidence, (list, tuple)):
                    evidence = []
                if any(item not in consumed_at or consumed_at[item] > row.sampled_at + 1e-9 for item in evidence):
                    errors.append(f"Command references evidence unavailable at its decision time: {identity}")
                    break
        scenario = metrics.get("system_scenario", metrics.get("scenario_fault", "normal"))
        enabled = bool(metrics.get("with_uav", metrics.get("uav_enabled", False)))
        radio_kinds = {"uav_waypoint", "aerial_observation"}
        acoustic_kinds = {"acoustic_command", "acoustic_state"}
        if scenario == "acoustic_blackout" or (scenario == "rf_blackout" and enabled):
            kinds = acoustic_kinds if scenario == "acoustic_blackout" else radio_kinds
            # The simulator applies the fault at sampling/transmission request.
            # Previously launched packets may still arrive after the boundary.
            affected = messages[messages.kind.isin(kinds) & messages.sampled_at.between(30.0, 60.0, inclusive="left")]
            if not (affected.event == "send").any() or not (affected.event == "drop").any():
                errors.append(f"{scenario} recorded no transmission/drop activity during the fault")
            if affected.event.isin(["arrive", "consume"]).any():
                errors.append(f"{scenario} delivered a packet sampled during the fault")
            recovered = consumed[consumed.kind.isin(kinds) & (consumed.sampled_at >= 60.0)]
            if len(recovered) == 0:
                errors.append(f"{scenario} never recovered reception after 60 s")
        if scenario == "visual_occlusion" and enabled:
            camera_columns = {"camera_sampled_at", "camera_valid", "camera_detected"}
            if not camera_columns.issubset(trace.columns):
                errors.append("Visual fault trace lacks exposure timestamps and validity flags")
            else:
                exposures = trace[trace.camera_valid.astype(bool)].drop_duplicates("camera_sampled_at")
                affected = exposures[exposures.camera_sampled_at.between(30.0, 60.0, inclusive="left")]
                if len(affected) == 0 or affected.camera_detected.astype(bool).any():
                    errors.append("Visual occlusion did not produce the required missed detections")
                after = exposures[exposures.camera_sampled_at >= 60.0]
                received = consumed[(consumed.kind == "aerial_observation") & (consumed.sampled_at >= 60.0)]
                if len(after) == 0 or len(received) == 0:
                    errors.append("Visual observation sampling/reception did not recover after 60 s")
    return errors


def run_components(root: Path, output: Path) -> dict[str, Any]:
    stream = io.StringIO()
    test_root = root / "tests"
    suite = unittest.defaultTestLoader.discover(str(test_root), pattern="test_system*.py", top_level_dir=str(test_root))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    log = stream.getvalue()
    (output / "component_tests.log").write_text(log, encoding="utf-8")
    print(log, end="", flush=True)
    report = {
        "status": "passed" if result.wasSuccessful() and result.testsRun > 0 else "failed",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
    }
    write_json(output / "component_validation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the UAV-USV-AUV numerical simulation and reproduce the core CAMPE protocol.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", choices=("components", "regression", "baseline", "integration", "all"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "results" / "system_validation"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    metadata = runtime_metadata(root, device)
    write_json(output / "runtime_metadata.json", metadata)
    reports: dict[str, Any] = {}
    started = time.perf_counter()
    tables, archive_report = load_official_results(root)
    reports["archive"] = archive_report
    write_json(output / "archive_validation.json", archive_report)
    print(f"[archive] {archive_report['actual_rows']}/1550 records: {archive_report['status']}", flush=True)
    suites = ("components", "regression", "baseline", "integration") if args.suite == "all" else (args.suite,)
    for name in suites:
        try:
            if name == "components":
                report = run_components(root, output)
            elif name == "regression":
                report = run_regression(root, output, device)
            elif name == "baseline":
                if archive_report["status"] != "passed":
                    raise RuntimeError("Historical archive integrity validation failed")
                report = run_baseline(root, output, device, metadata, tables)
            else:
                report = run_integration(root, output, device, metadata)
        except Exception as error:
            report = {"status": "failed", "exception": type(error).__name__, "error": str(error)}
            write_json(output / f"{name}_validation.json", report)
            print(f"[{name}] {type(error).__name__}: {error}", flush=True)
        reports[name] = report
        write_json(output / "validation_summary.json", {"status": "running", "suites": reports})
    status = "passed" if all(report["status"] == "passed" for report in reports.values()) else "failed"
    summary = {"status": status, "seconds": time.perf_counter() - started, "device": str(device), "suites": reports}
    write_json(output / "validation_summary.json", summary)
    print(json.dumps({"status": status, "seconds": summary["seconds"], "output": str(output)}, indent=2), flush=True)
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
