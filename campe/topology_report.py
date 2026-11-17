"""Causal episode diagnostics and seed-level reports for topology experiments.

This module only consumes recorded traces. It never supplies simulator state to
the routing or sensing policies. Acoustic nodes are 0 (USV), 1..4 (AUVs).
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


REFERENCE_WINDOW = 20.0
SERVICE_TIMEOUT = 2.0
RECOVERY_HOLD = 10.0


def _decoded(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _number(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _truth(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value) if value is not None and not pd.isna(value) else False


def _node(value: Any) -> int | None:
    if isinstance(value, str):
        name = value.lower().replace("_", "").replace(" ", "")
        if name == "usv":
            return 0
        if name == "uav":
            return 5
        if name.startswith("auv") and name[3:].isdigit():
            return int(name[3:]) + 1  # trace coordinates use auv0..auv3
        if name.startswith("node"):
            value = name[4:]
    number = _number(value)
    return int(number) if math.isfinite(number) and number.is_integer() else None


def _edge_set(value: Any) -> frozenset[tuple[int, int]]:
    value = _decoded(value)
    if isinstance(value, dict):
        value = value.get("edges", [])
    if not isinstance(value, (list, tuple, np.ndarray)):
        return frozenset()
    if len(value) == 10 and all(isinstance(item, (bool, np.bool_, int, np.integer))
                                and item in (0, 1) for item in value):
        return frozenset(edge for edge, enabled in zip(combinations(range(5), 2), value) if enabled)
    edges = set()
    for edge in value:
        if isinstance(edge, dict):
            pair = (edge.get("source", edge.get("u")),
                    edge.get("destination", edge.get("target", edge.get("v"))))
        elif isinstance(edge, (list, tuple, np.ndarray)) and len(edge) >= 2:
            pair = edge[:2]
        else:
            continue
        a, b = (_node(part) for part in pair)
        if a is not None and b is not None and a != b and 0 <= a <= 4 and 0 <= b <= 4:
            edges.add(tuple(sorted((a, b))))
    return frozenset(edges)


def _path(value: Any) -> list[int]:
    value = _decoded(value)
    if not isinstance(value, (list, tuple, np.ndarray)):
        return []
    result = [_node(part) for part in value]
    return [] if any(part is None for part in result) else result


def _path_edges(path: list[int]) -> frozenset[tuple[int, int]]:
    return frozenset(tuple(sorted(pair)) for pair in zip(path[:-1], path[1:]))


def _online(value: Any) -> set[int]:
    value = _decoded(value)
    if isinstance(value, dict):
        return {int(node) for key, enabled in value.items()
                if enabled and (node := _node(key)) is not None and 0 <= node <= 4} | {0}
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 4:
            return {0} | {i + 1 for i, enabled in enumerate(value) if bool(enabled)}
        if len(value) >= 5:
            return {i for i, enabled in enumerate(value[:5]) if bool(enabled)}
    return set(range(5))


def _reachable(edges: frozenset[tuple[int, int]], online: set[int]) -> set[int]:
    reached = {0} if 0 in online else set()
    while True:
        expanded = reached | {b for a, b in edges if a in reached and b in online}
        expanded |= {a for a, b in edges if b in reached and a in online}
        if expanded == reached:
            return reached
        reached = expanded


def _mean(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None


def _switch_counts(frame: pd.DataFrame, column: str) -> tuple[int | None, int | None]:
    if column not in frame:
        return None, None
    graphs = [_edge_set(value) for value in frame[column]]
    first = next((index for index, graph in enumerate(graphs) if graph), len(graphs))
    graphs = graphs[first:]  # initial construction is not a reconfiguration
    edits = [len(previous ^ current) for previous, current in zip(graphs, graphs[1:])]
    return sum(value > 0 for value in edits), sum(edits)


def _event_time(event: pd.Series) -> float:
    for key in ("consumed_at", "time", "arrived_at"):
        value = _number(event.get(key))
        if math.isfinite(value):
            return value
    return math.nan


def _new_path_delivery(
    trace: pd.DataFrame, events: pd.DataFrame, start: float,
    old_edges: frozenset[tuple[int, int]], old_version: float,
) -> tuple[float | None, list[int] | None]:
    """Require observed installation, a newer version, and a genuinely new edge."""
    if not old_edges or events.empty or "event" not in events:
        return None, None
    installations: dict[float, list[tuple[float, frozenset]]] = {}
    selections: dict[float, float] = {}
    for _, row in trace.iterrows():
        version = _number(row.get("topology_version"))
        if not math.isfinite(version):
            continue
        at = float(row.time_s)
        selected = _edge_set(row.get("selected_edges"))
        installed = _edge_set(row.get("installed_edges"))
        if selected - old_edges:
            selections[version] = min(at, selections.get(version, math.inf))
        if installed - old_edges:
            installations.setdefault(version, []).append((at, installed))
    for _, event in events.iterrows():
        name = str(event.get("event", "")).lower()
        version, at = _number(event.get("version")), _number(event.get("time"))
        edges = _edge_set(event.get("edges", event.get("path")))
        if not math.isfinite(version) or not math.isfinite(at):
            continue
        if name in {"select", "selection", "topology_select", "topology_selected"}:
            selections[version] = min(at, selections.get(version, math.inf))
        if name in {"install", "installed", "topology_install", "topology_installed"}:
            if edges:
                installations.setdefault(version, []).append((at, edges))
            # An installation event also proves that this version was selected.
            selections[version] = min(at, selections.get(version, math.inf))
    candidates = []
    for _, event in events.iterrows():
        if str(event.get("event", "")).lower() not in {
            "consume", "deliver", "delivered", "receive", "received", "delivery",
        }:
            continue
        kind = event.get("kind")
        if isinstance(kind, str) and (kind.startswith("_") or kind == "adaptation"):
            continue
        at = _event_time(event)
        version = _number(event.get("version"))
        path = _path(event.get("path"))
        edges = _path_edges(path)
        if (not math.isfinite(at) or at < start or not math.isfinite(version)
                or version <= old_version or len(path) < 2 or not edges - old_edges):
            continue
        if event.get("end_to_end") is False:
            continue
        destination = _node(event.get("destination", event.get("receiver")))
        if destination is not None and path[-1] != destination:
            continue  # a per-hop arrival is not end-to-end service
        arrival = _number(event.get("arrived_at"))
        sample = _number(event.get("sampled_at"))
        if ((math.isfinite(arrival) and arrival > at + 1e-9)
                or (math.isfinite(sample) and sample > at + 1e-9)):
            continue
        if selections.get(version, math.inf) > at + 1e-9:
            continue
        if not any(when <= at + 1e-9 and edges <= graph
                   for when, graph in installations.get(version, [])):
            continue
        candidates.append((at, path))
    return min(candidates, key=lambda item: item[0]) if candidates else (None, None)


def analyze_episode(
    trace: pd.DataFrame, events: pd.DataFrame,
    fault_start: float = 45.0, fault_end: float | None = None,
) -> dict:
    """Analyze observable failure, installed-path service, and sustained recovery.

    Reference means use [fault_start-20, fault_start). Recovery requires score >=
    90% of that mean and online AoI <= 120% of its mean + 0.5 s for 10 s.
    Missing event times are None; censor follow-up is reported separately.
    """
    if trace.empty or "time_s" not in trace:
        raise ValueError("episode trace must contain time_s and at least one row")
    frame = trace.copy()
    frame["time_s"] = pd.to_numeric(frame.time_s, errors="raise")
    frame = frame.sort_values("time_s").drop_duplicates("time_s", keep="last").reset_index(drop=True)
    times = frame.time_s.to_numpy(dtype=float)
    if not np.isfinite(times).all() or times[0] < 0:
        raise ValueError("trace times must be finite and nonnegative")
    start = float(fault_start)
    if not math.isfinite(start) or start < 0 or (fault_end is not None and fault_end <= start):
        raise ValueError("fault interval must satisfy 0 <= start < end")
    duration = float(times[-1] - times[0])
    result: dict[str, Any] = {"duration_s": duration, "trace_end_s": float(times[-1]),
                              "fault_start_s": start, "fault_end_s": fault_end,
                              "reference_window_s": REFERENCE_WINDOW,
                              "recovery_hold_s": RECOVERY_HOLD,
                              "service_timeout_s": SERVICE_TIMEOUT}
    mean_columns = ("score", "radius_error", "max_gap", "connectivity_ratio", "coverage_ratio",
                    "aoi_mean", "aoi_online_mean", "aoi_p95", "aoi_max", "per", "timely_ratio")
    for column in mean_columns:
        result[column if column.endswith("mean") else f"{column}_mean"] = _mean(frame, column)
    result["stable_fraction"] = _mean(frame, "stable")
    for source, label in (("selected_edges", ""), ("installed_edges", "installed_")):
        switches, edits = _switch_counts(frame, source)
        result[f"{label}switching_count"] = switches
        result[f"{label}edge_edits"] = edits
        result[f"{label}switching_frequency_hz"] = switches / duration if switches is not None and duration > 0 else None
    for column in ("tx_attempts", "tx_losses", "capacity_rejects", "bytes_sent", "source_updates", "delivered_updates"):
        values = pd.to_numeric(frame[column], errors="coerce").dropna() if column in frame else []
        result[column] = float(values.iloc[-1]) if len(values) else None
    attempts = result["tx_attempts"]
    updates = result["source_updates"]
    result["per_empirical"] = result["tx_losses"] / attempts if attempts and result["tx_losses"] is not None else None
    result["delivery_ratio"] = result["delivered_updates"] / updates if updates and result["delivered_updates"] is not None else None
    post = frame.loc[frame.time_s >= start]
    active = frame.loc[frame.fault_active.map(_truth)] if "fault_active" in frame else post
    observed = not active.empty and not post.empty
    result["fault_observed"] = observed
    for column in ("connectivity_ratio", "coverage_ratio", "timely_ratio"):
        result[column] = result[f"{column}_mean"]
    result["recovery_followup_s"] = max(0.0, float(times[-1]) - start) if observed else None
    for column in mean_columns:
        label = column if column.endswith("mean") else f"{column}_mean"
        result[f"post_fault_{label}"] = _mean(post, column) if observed else None
        result[f"during_fault_{label}"] = _mean(active, column) if observed else None
    for key in ("t_old_fail", "old_fail_delay_s", "old_fail_censored", "old_fail_reason",
                "t_new_ready", "new_ready_delay_s", "new_ready_censored", "new_ready_path",
                "t_recover", "t_recover_first", "t_recover_confirmed", "recovery_delay_s",
                "recovery_first_delay_s", "recovery_confirmation_delay_s", "recovery_censored",
                "recovery_event", "recovery_first_phase", "recovery_confirmation_phase",
                "recovery_under_fault", "performance_maintained"):
        result[key] = None
    result["old_fail_status"] = result["new_ready_status"] = result["recovery_status"] = "no_fault"
    baseline = frame.loc[(frame.time_s >= start - REFERENCE_WINDOW) & (frame.time_s < start)]
    score_mean = _mean(baseline, "score")
    aoi_mean = _mean(baseline, "aoi_online_mean")
    result["prefault_score_mean"] = score_mean
    result["prefault_online_aoi_mean"] = aoi_mean
    result["recovery_score_threshold"] = 0.9 * score_mean if score_mean is not None else None
    result["recovery_aoi_threshold_s"] = 1.2 * aoi_mean + 0.5 if aoi_mean is not None else None
    if not observed:
        return result
    if fault_end is None and "fault_active" in frame:
        after_onset = frame.loc[frame.time_s > float(active.time_s.iloc[-1])]
        if not after_onset.empty:
            fault_end = float(after_onset.time_s.iloc[0])
            result["fault_end_s"] = fault_end
    before = frame.loc[frame.time_s < start]
    old = before.iloc[-1] if not before.empty else frame.iloc[0]
    old_edges = _edge_set(old.get("installed_edges"))
    old_version = _number(old.get("topology_version"), -1.0)
    served = _reachable(old_edges, _online(old.get("online_mask"))) - {0}
    for _, row in post.iterrows():
        online = _online(row.get("online_mask"))
        physical = _edge_set(row.get("physical_edges"))
        structural = bool(served and "physical_edges" in frame
                          and not served <= _reachable(old_edges & physical, online))
        service = any(node in online and _number(row.get(f"node{node}_aoi")) >= SERVICE_TIMEOUT
                      for node in served)
        for node in served & online:
            column = f"command{node - 1}_sampled_at"
            if column in frame:
                sample = _number(row.get(column), -math.inf)
                service |= float(row.time_s) - sample >= SERVICE_TIMEOUT
        if structural or service:
            result.update(t_old_fail=float(row.time_s), old_fail_delay_s=float(row.time_s) - start,
                          old_fail_reason="structural" if structural else "service_timeout")
            break
    result["old_fail_censored"] = result["t_old_fail"] is None
    result["old_fail_status"] = "censored" if result["old_fail_censored"] else "observed"
    if not old_edges:
        result["old_fail_status"] = "no_reference_graph"
    ready, route = _new_path_delivery(frame, events, start, old_edges, old_version)
    result.update(t_new_ready=ready, new_ready_delay_s=None if ready is None else ready - start,
                  new_ready_path=route, new_ready_censored=ready is None,
                  new_ready_status=("no_reference_graph" if not old_edges
                                    else "censored" if ready is None else "observed"))
    result.update(recovery_censored=True, recovery_event=False, recovery_status="censored",
                  recovery_under_fault=False, performance_maintained=False)
    if score_mean is None or aoi_mean is None:
        result["recovery_status"] = "insufficient_reference"
        return result
    if "score" not in frame or "aoi_online_mean" not in frame:
        result["recovery_status"] = "missing_performance"
        return result
    expected_step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    run_start: float | None = None
    previous: float | None = None
    first_post = float(post.time_s.iloc[0])
    for _, row in post.iterrows():
        now = float(row.time_s)
        valid = (_number(row.score, -math.inf) >= result["recovery_score_threshold"]
                 and _number(row.aoi_online_mean, math.inf) <= result["recovery_aoi_threshold_s"])
        if previous is not None and now - previous > 1.5 * expected_step + 1e-9:
            run_start = None  # an unobserved gap cannot prove continuous recovery
        if not valid:
            run_start = None
        elif run_start is None:
            run_start = now
        if run_start is not None and now - run_start >= RECOVERY_HOLD - 1e-9:
            phase = lambda value: "during_fault" if fault_end is None or value < fault_end else "after_fault"
            maintained = math.isclose(run_start, first_post, abs_tol=1e-9)
            result.update(t_recover=run_start, t_recover_first=run_start, t_recover_confirmed=now,
                          recovery_delay_s=run_start - start, recovery_first_delay_s=run_start - start,
                          recovery_confirmation_delay_s=now - start, recovery_censored=False,
                          recovery_event=True, recovery_status="maintained" if maintained else "recovered",
                          recovery_first_phase=phase(run_start), recovery_confirmation_phase=phase(now),
                          recovery_under_fault=phase(now) == "during_fault", performance_maintained=maintained)
            break
        previous = now
    return result


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save_figure(figure, directory: Path, name: str) -> list[str]:
    outputs = []
    for extension in ("png", "pdf"):
        path = directory / f"{name}.{extension}"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        outputs.append(str(path))
    return outputs


def plot_episode(trace: pd.DataFrame, events: pd.DataFrame, metrics: dict, directory) -> dict:
    """Write aligned six-panel diagnostics and four coordinate-based graph views."""
    del events  # event evidence has already been reduced by analyze_episode
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    frame = trace.sort_values("time_s").reset_index(drop=True)
    plt = _pyplot()
    figure, axes = plt.subplots(6, 1, figsize=(11, 14), sharex=True, constrained_layout=True)
    panels = (("Task score", ("score",)),
              ("Radial error (m)", ("radius_error",)),
              ("Reachability / service", ("connectivity_ratio", "coverage_ratio", "timely_ratio")),
              ("AoI (s)", ("aoi_online_mean", "aoi_mean", "aoi_p95", "aoi_max")),
              ("Packet loss rate", ("per",)),
              ("Topology changes", ("switching_count", "edge_edits")))
    event_labels = {"t_old_fail": "Old graph failure", "t_new_ready": "New path delivered",
                    "t_recover_first": "Recovery starts", "t_recover_confirmed": "Recovery confirmed"}
    for axis, (label, columns) in zip(axes, panels):
        for column in columns:
            if column in frame:
                axis.plot(frame.time_s, pd.to_numeric(frame[column], errors="coerce"), label=column, linewidth=1.3)
        axis.set_ylabel(label)
        axis.grid(alpha=0.22)
        if axis.lines:
            axis.legend(loc="upper right", fontsize=8, ncol=2)
        if metrics.get("fault_observed"):
            end = metrics.get("fault_end_s")
            axis.axvline(metrics["fault_start_s"], color="#555555", linestyle="-.", alpha=.8,
                         label="Fault injected" if axis is axes[0] else None)
            if end is not None:
                axis.axvline(end, color="#777777", linestyle="-.", alpha=.7,
                             label="Fault removed" if axis is axes[0] else None)
            axis.axvspan(metrics["fault_start_s"], float(frame.time_s.max()) if end is None else end,
                         color="#e67e22", alpha=0.09)
        for key, color in (("t_old_fail", "#c0392b"), ("t_new_ready", "#2980b9"),
                           ("t_recover_first", "#27ae60"), ("t_recover_confirmed", "#16733e")):
            if metrics.get(key) is not None:
                axis.axvline(metrics[key], color=color, linestyle=":" if "confirmed" in key else "--", alpha=0.8,
                             label=event_labels[key] if axis is axes[0] else None)
    axes[0].legend(loc="lower right", fontsize=8, ncol=3)
    if "max_gap" in frame:
        gap_axis = axes[1].twinx()
        gap_axis.plot(frame.time_s, frame.max_gap, color="#b5651d", linewidth=1.1, label="max_gap")
        gap_axis.set_ylabel("Maximum angular gap (rad)", color="#b5651d")
    threshold = metrics.get("recovery_score_threshold")
    if threshold is not None:
        axes[0].axhline(threshold, color="gray", linestyle=":", linewidth=1)
    axes[-1].set_xlabel("Simulation time (s)")
    axes[0].set_title("Failure, topology installation and sustained performance recovery")
    paths = _save_figure(figure, output, "episode_timeline")
    plt.close(figure)
    start = metrics.get("fault_start_s", 45.0)
    prefault = frame.loc[frame.time_s < start]
    initial = prefault.iloc[-1] if not prefault.empty else frame.iloc[0]
    old_edges = _edge_set(initial.get("installed_edges"))
    snapshot_times = (float(initial.time_s), metrics.get("t_old_fail"),
                      metrics.get("t_new_ready"), metrics.get("t_recover_confirmed"))
    labels = ("Before fault", "Old graph failure", "Alternative path delivered", "Recovery confirmed")
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5), constrained_layout=True)
    all_coordinates = []
    for column in ("usv_x", "auv0_x", "auv1_x", "auv2_x", "auv3_x", "uav_x"):
        if column in frame and column[:-1] + "y" in frame:
            all_coordinates.extend(zip(frame[column], frame[column[:-1] + "y"]))
    for axis, at, label in zip(axes, snapshot_times, labels):
        if at is None:
            at = float(frame.time_s.iloc[-1])
            label += "\nnot observed; final state"
        following = frame.loc[frame.time_s >= at - 1e-9]
        row = following.iloc[0] if not following.empty else frame.iloc[-1]
        positions = {}
        for node, prefix in [(0, "usv"), *[(i + 1, f"auv{i}") for i in range(4)], (5, "uav")]:
            x, y = _number(row.get(f"{prefix}_x")), _number(row.get(f"{prefix}_y"))
            if math.isfinite(x) and math.isfinite(y):
                positions[node] = (x, y)
        physical = _edge_set(row.get("physical_edges"))
        selected = _edge_set(row.get("selected_edges"))
        installed = _edge_set(row.get("installed_edges"))
        for edges, color, style, width in ((physical, "#bbbbbb", "--", 0.8),
                                           (selected, "#6aa3cc", ":", 1.2),
                                           (installed & old_edges & physical, "#333333", "-", 1.7),
                                           ((installed - old_edges) & physical, "#219653", "-", 2.4),
                                           (old_edges - physical, "#c0392b", "--", 1.6)):
            for a, b in edges:
                if a in positions and b in positions:
                    axis.plot(*zip(positions[a], positions[b]), color=color, linestyle=style, linewidth=width, zorder=1)
        if 0 in positions and 5 in positions:
            axis.plot(*zip(positions[0], positions[5]), color="#9b59b6", linestyle=":", linewidth=1, zorder=1)
        online = _online(row.get("online_mask"))
        for node, (x, y) in positions.items():
            color = "#f39c12" if node == 0 else "#9b59b6" if node == 5 else "#2980b9"
            marker = "D" if node == 5 else "o" if node in online else "x"
            axis.scatter(x, y, color=color if node in online or node == 5 else "#c0392b", marker=marker, s=65, zorder=3)
            axis.annotate("USV" if node == 0 else "UAV" if node == 5 else f"AUV{node}", (x, y), xytext=(4, 5), textcoords="offset points", fontsize=8)
        timing = f"t={float(row.time_s):.2f} s"
        if not math.isclose(float(row.time_s), at, abs_tol=1e-9):
            timing = f"event {at:.2f} s; snapshot {float(row.time_s):.2f} s"
        axis.set_title(f"{label}\n{timing}", fontsize=10)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x (m)")
        axis.grid(alpha=0.15)
        if all_coordinates:
            coordinates = np.asarray(all_coordinates, dtype=float)
            coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
            if len(coordinates):
                lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
                margin = max(5.0, float((upper - lower).max()) * 0.08)
                axis.set_xlim(lower[0] - margin, upper[0] + margin)
                axis.set_ylim(lower[1] - margin, upper[1] + margin)
    axes[0].set_ylabel("y (m)")
    figure.suptitle("Gray: available; blue dotted: selected; black: installed old; green: installed new; red: failed old")
    paths += _save_figure(figure, output, "topology_snapshots")
    plt.close(figure)
    return {"files": paths}


def _estimate(values) -> tuple[float | None, float | None, float | None, int]:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    count = len(data)
    if count == 0:
        return None, None, None, 0
    mean = float(data.mean())
    if count < 2:
        return mean, None, None, count
    margin = float(student_t.ppf(0.975, count - 1) * data.std(ddof=1) / math.sqrt(count))
    return mean, mean - margin, mean + margin, count


def _survival(records: pd.DataFrame) -> pd.DataFrame:
    """Kaplan-Meier curves; model replicas receive equal weight within each seed."""
    rows = []
    if records.empty:
        return pd.DataFrame(columns=["time_s", "survival", "at_risk", "events", "censored"])
    for seed, group in records.groupby("test_seed", dropna=False):
        weight = 1.0 / len(group)
        for _, row in group.iterrows():
            event = _truth(row.get("recovery_event", False)) and pd.notna(row.get("recovery_confirmation_delay_s"))
            at = row.get("recovery_confirmation_delay_s") if event else row.get("recovery_followup_s")
            if pd.notna(at) and float(at) >= 0:
                rows.append((float(at), event, weight, seed))
    if not rows:
        return pd.DataFrame(columns=["time_s", "survival", "at_risk", "events", "censored"])
    survival, risk = 1.0, sum(row[2] for row in rows)
    curve = [{"time_s": 0.0, "survival": 1.0, "at_risk": risk, "events": 0.0, "censored": 0.0}]
    for at in sorted({row[0] for row in rows}):
        events = sum(weight for time, event, weight, _ in rows if time == at and event)
        censored = sum(weight for time, event, weight, _ in rows if time == at and not event)
        if risk > 0:
            survival *= 1.0 - events / risk
        curve.append({"time_s": at, "survival": survival, "at_risk": risk,
                      "events": events, "censored": censored})
        risk -= events + censored
    return pd.DataFrame(curve)


def summarize_runs(rows: pd.DataFrame, outputdir) -> dict:
    """Export seed-paired summaries, model variability and censored recovery curves.

    Test seeds, rather than timesteps or training-seed replicas, are the units of
    the mean confidence interval. Learned replicas are first averaged per test
    seed; their per-model results and dispersion remain separately available.
    """
    output = Path(outputdir)
    output.mkdir(parents=True, exist_ok=True)
    if rows.empty:
        raise ValueError("summarize_runs requires completed episode rows")
    frame = rows.copy()
    if "test_seed" not in frame or "method" not in frame:
        raise ValueError("episode rows require method and test_seed")
    if "experiment_role" not in frame:
        family = frame.get("fault_family", pd.Series("", index=frame.index))
        frame["experiment_role"] = np.where(family.eq("staircase"), "staircase", "main")
    else:
        frame["experiment_role"] = frame.experiment_role.fillna("main")
    if "training_seed" in frame:
        seeds = pd.to_numeric(frame.training_seed, errors="coerce")
        frame["training_seed"] = seeds.where(seeds >= 0)  # -1 denotes an untrained baseline
    labels = [key for key in ("experiment_role", "method", "uav_mode", "fault_family", "level") if key in frame]
    metrics = [key for key in ("score_mean", "post_fault_score_mean", "during_fault_score_mean", "radius_error_mean",
               "connectivity_ratio_mean", "coverage_ratio_mean", "aoi_mean", "aoi_online_mean",
               "aoi_p95_mean", "aoi_max_mean", "per_mean", "per_empirical", "timely_ratio_mean",
               "during_fault_connectivity_ratio_mean", "during_fault_coverage_ratio_mean",
               "during_fault_aoi_online_mean", "during_fault_per_mean", "during_fault_timely_ratio_mean",
               "switching_frequency_hz", "edge_edits", "delivery_ratio", "stable_fraction",
               "recovery_event", "recovery_under_fault") if key in frame]
    for key in metrics:
        if key in {"recovery_event", "recovery_under_fault"}:
            frame[key] = frame[key].map(lambda value: float(_truth(value)) if pd.notna(value) else math.nan)
        else:
            frame[key] = pd.to_numeric(frame[key], errors="coerce")
    seed_means = frame.groupby(labels + ["test_seed"], dropna=False)[metrics].mean().reset_index()
    summaries = []
    curves = []
    for group_key, group in frame.groupby(labels, dropna=False):
        group_key = group_key if isinstance(group_key, tuple) else (group_key,)
        identity = dict(zip(labels, group_key))
        mask = np.ones(len(seed_means), dtype=bool)
        for key, value in identity.items():
            mask &= seed_means[key].isna() if pd.isna(value) else seed_means[key].eq(value)
        paired_units = seed_means.loc[mask]
        summary = {**identity, "episodes": len(group), "test_seeds": group.test_seed.nunique(),
                   "training_seeds": group.training_seed.nunique() if "training_seed" in group else 0}
        for metric in metrics:
            mean, lower, upper, count = _estimate(paired_units[metric])
            summary.update({f"{metric}_mean": mean, f"{metric}_ci95_low": lower,
                            f"{metric}_ci95_high": upper, f"{metric}_n": count})
        if "recovery_censored" in group:
            summary["recovery_censored_episodes"] = int(group.recovery_censored.map(_truth).sum())
        if "recovery_status" in group:
            summary["no_fault_episodes"] = int(group.recovery_status.eq("no_fault").sum())
        if "training_seed" in group and group.training_seed.notna().any():
            model_means = group.groupby("training_seed")[metrics].mean()
            counts = group.loc[group.training_seed.notna()].groupby("training_seed").test_seed.nunique()
            summary["model_test_seed_counts"] = json.dumps({str(seed): int(count) for seed, count in counts.items()})
            summary["observed_model_test_grid_complete"] = bool((counts == group.test_seed.nunique()).all())
            for metric in metrics:
                values = model_means[metric].dropna()
                summary[f"{metric}_training_seed_sd"] = float(values.std(ddof=1)) if len(values) >= 2 else None
        if "learn" in str(identity.get("method", "")).lower():
            summary["three_models_evaluated"] = (summary["training_seeds"] == 3
                                                 and summary.get("observed_model_test_grid_complete", False))
        summaries.append(summary)
        recovery = group.loc[group.get("fault_observed", pd.Series(True, index=group.index)).map(_truth)]
        curve = _survival(recovery)
        reached = curve.loc[curve.survival.le(0.5)] if not curve.empty else curve
        summary["recovery_km_median_s"] = float(reached.time_s.iloc[0]) if not reached.empty else None
        for key, value in identity.items():
            curve[key] = value
        curves.append(curve)
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(output / "summary.csv", index=False)
    seed_means.to_csv(output / "seed_level_metrics.csv", index=False)
    if "training_seed" in frame:
        model_groups = frame.loc[frame.training_seed.notna()].groupby(labels + ["training_seed"], dropna=False)
        model_frame = model_groups[metrics].mean().reset_index()
        counts = model_groups.test_seed.nunique().reset_index(name="evaluated_test_seeds")
        model_frame = model_frame.merge(counts, on=labels + ["training_seed"])
    else:
        model_frame = pd.DataFrame()
    model_frame.to_csv(output / "training_seed_summary.csv", index=False)
    survival_frame = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    survival_frame.to_csv(output / "recovery_survival.csv", index=False)
    pairing = [key for key in labels if key != "method"]
    differences = []
    groups = seed_means.groupby(pairing, dropna=False) if pairing else [((), seed_means)]
    for group_key, group in groups:
        group_key = group_key if isinstance(group_key, tuple) else (group_key,)
        identity = dict(zip(pairing, group_key))
        methods = sorted(group.method.unique())
        for index, method in enumerate(methods):
            for reference in methods[:index]:
                a = group.loc[group.method.eq(method)].set_index("test_seed")
                b = group.loc[group.method.eq(reference)].set_index("test_seed")
                common = a.index.intersection(b.index)
                for metric in metrics:
                    difference = a.loc[common, metric] - b.loc[common, metric]
                    mean, lower, upper, count = _estimate(difference)
                    differences.append({**identity, "method": method, "reference": reference,
                                        "metric": metric, "paired_mean_difference": mean,
                                        "ci95_low": lower, "ci95_high": upper, "paired_test_seeds": count})
    pd.DataFrame(differences).to_csv(output / "paired_differences.csv", index=False)
    uav_pairing = [key for key in labels if key != "uav_mode"]
    uav_differences = []
    if "uav_mode" in seed_means:
        for group_key, group in seed_means.groupby(uav_pairing, dropna=False):
            group_key = group_key if isinstance(group_key, tuple) else (group_key,)
            identity = dict(zip(uav_pairing, group_key))
            active = group.loc[group.uav_mode.eq("active")].set_index("test_seed")
            follow = group.loc[group.uav_mode.eq("follow")].set_index("test_seed")
            common = active.index.intersection(follow.index)
            for metric in metrics:
                difference = active.loc[common, metric] - follow.loc[common, metric]
                mean, lower, upper, count = _estimate(difference)
                uav_differences.append({**identity, "uav_mode": "active", "reference": "follow",
                                        "metric": metric, "paired_mean_difference": mean,
                                        "ci95_low": lower, "ci95_high": upper,
                                        "paired_test_seeds": count})
    pd.DataFrame(uav_differences, columns=uav_pairing + ["uav_mode", "reference", "metric",
                 "paired_mean_difference", "ci95_low", "ci95_high", "paired_test_seeds"]).to_csv(
                     output / "uav_paired_differences.csv", index=False)
    _summary_plots(summary_frame, survival_frame, labels, output)
    main_episodes = int(frame.experiment_role.eq("main").sum())
    auxiliary_episodes = len(frame) - main_episodes
    lines = ["# 通信拓扑重构实验报告", "", f"已记录 {len(frame)} 个回合，{frame.test_seed.nunique()} 个测试种子。主矩阵 {main_episodes} 个回合；辅助实验 {auxiliary_episodes} 个回合，其中阶梯故障 {int(frame.experiment_role.eq('staircase').sum())} 个回合。主矩阵与辅助实验分别分组统计。", "",
             "各均值及95%置信区间以测试种子为统计单位。相同测试种子上的多个训练模型先取均值，未将时间步或模型副本当作独立测试样本；配对差异仅使用双方共有的测试种子。单个测试种子不提供置信区间。", "",
             "UAV主动飞行贡献单列于uav_paired_differences.csv：同一实验角色、拓扑方法、故障类型和强度内，先在每个测试种子及飞行模式中对学习模型取均值，再按相同测试种子计算active减follow及95%配对置信区间。该差值与不同拓扑方法之间的差值分开，避免把模型副本当成独立飞行消融样本。正值表示active的该项数值更高，AoI、PER等成本指标应按越低越好解释。", "",
             "恢复阈值采用故障前20秒参考窗：任务分数不低于参考均值的90%，在线节点平均AoI不超过参考均值的120%加0.5秒，并持续10秒。首次满足时间与10秒确认时间分列；确认发生在故障持续期间还是故障结束后也分别记录。始终保持阈值的回合标记为maintained。", "",
             "新拓扑就绪要求故障后新版本已安装，并实际完成使用至少一条旧图之外的边的端到端传递。旧路径恢复不记作新拓扑恢复。切换次数只统计边集合变化，重新发布相同边集合、版本增长和普通重传不计为拓扑切换。", "",
             "未恢复回合保留右删失标记与随访时间，不记为零秒，也不删除后仅对成功回合计算恢复均值。recovery_survival.csv给出确认恢复时间的Kaplan–Meier曲线；同一测试种子的模型副本合计权重为1，该曲线不提供伪独立模型副本置信区间。", "",
             "training_seed_summary.csv逐个列出已评估训练种子的结果；summary.csv同时保留跨训练种子标准差。报告只描述传入的已完成回合，不推断未评估模型或未完成实验已通过。", "", "## 分组结果", ""]
    for row in summaries:
        name = " / ".join(f"{key}={row.get(key)}" for key in labels)
        models = f"；模型测试覆盖 {row['model_test_seed_counts']}" if row.get("model_test_seed_counts") else ""
        estimates = []
        for metric, label in (("score_mean", "任务分数"), ("connectivity_ratio_mean", "在线连通率"),
                              ("aoi_online_mean", "在线AoI(s)")):
            value = row.get(f"{metric}_mean")
            if value is not None:
                lower, upper = row.get(f"{metric}_ci95_low"), row.get(f"{metric}_ci95_high")
                interval = f" [95%CI {lower:.3f}, {upper:.3f}]" if lower is not None and upper is not None else " [区间不可估计]"
                estimates.append(f"{label} {value:.3f}{interval}")
        evidence = "；" + "；".join(estimates) if estimates else ""
        lines.append(f"- {name}：{row['episodes']} 回合，{row['test_seeds']} 个测试种子，{row['training_seeds']} 个训练种子；右删失 {row.get('recovery_censored_episodes', 0)} 回合{models}{evidence}。")
    lines += ["", "文件：summary.csv为分组均值与区间；seed_level_metrics.csv为测试种子聚合；paired_differences.csv为拓扑方法间配对差异；uav_paired_differences.csv为active减follow的飞行模式配对差异；training_seed_summary.csv为各训练模型结果；recovery_survival.csv为保留删失的恢复分布。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    return {"episodes": len(frame), "main_episodes": main_episodes, "auxiliary_episodes": auxiliary_episodes,
            "test_seeds": int(frame.test_seed.nunique()),
            "report": str(output / "report_zh.md"), "summary": str(output / "summary.csv")}


def _summary_plots(summary: pd.DataFrame, survival: pd.DataFrame, labels: list[str], output: Path) -> None:
    plt = _pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(15, max(4, len(summary) * 0.22)), sharey=True, constrained_layout=True)
    names = [" / ".join(str(row[key]) for key in labels) for _, row in summary.iterrows()]
    for axis, metric, title in zip(axes, ("score_mean", "connectivity_ratio_mean", "aoi_online_mean"),
                                   ("Task score", "Online connectivity", "Online AoI (s)")):
        column = f"{metric}_mean"
        if column not in summary:
            axis.set_visible(False)
            continue
        for index, row in summary.iterrows():
            value = _number(row.get(column))
            if not math.isfinite(value):
                continue
            lower, upper = _number(row.get(f"{metric}_ci95_low")), _number(row.get(f"{metric}_ci95_high"))
            error = [[max(0, value - lower)], [max(0, upper - value)]] if math.isfinite(lower) and math.isfinite(upper) else None
            axis.errorbar(value, index, xerr=error, fmt="o", capsize=3, color="#2874a6")
        axis.set_yticks(np.arange(len(names)), names, fontsize=7)
        if axis is not axes[0]:
            axis.tick_params(labelleft=False)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.2)
    _save_figure(figure, output, "summary_metrics")
    plt.close(figure)
    if not survival.empty:
        facets = [key for key in labels if key != "method"]
        groups = list(survival.groupby(facets, dropna=False)) if facets else [((), survival)]
        columns = min(4, len(groups))
        rows = math.ceil(len(groups) / columns)
        figure, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 3.4 * rows),
                                    squeeze=False, sharex=True, sharey=True, constrained_layout=True)
        methods = sorted(survival.method.unique())
        colors = dict(zip(methods, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
        for axis, (identity, data) in zip(axes.flat, groups):
            identity = identity if isinstance(identity, tuple) else (identity,)
            for method, group in data.groupby("method"):
                axis.step(group.time_s, group.survival, where="post", label=method, color=colors[method])
                censored = group.loc[group.censored.gt(0)]
                axis.plot(censored.time_s, censored.survival, "+", markersize=6, color=colors[method])
            axis.set(title=" / ".join(map(str, identity)), ylim=(-0.02, 1.02))
            axis.grid(alpha=0.2)
            axis.legend(fontsize=7)
        for axis in list(axes.flat)[len(groups):]:
            axis.set_visible(False)
        figure.supxlabel("Time since fault onset (s); + denotes right censoring")
        figure.supylabel("Probability recovery is not yet confirmed")
        _save_figure(figure, output, "recovery_survival")
        plt.close(figure)
