"""Formal 30-test-seed (0-29) evaluation of Tri-Domain Communication-Mobility-Perception Co-Optimization (Experiment 6).

Evaluates 8 configurations across all 5 original control-plane stress scenarios:
  - mobile_shadow, relay_intercept, adversarial_mix, blackout_chase, direction_switch
And produces full OOD-10 comparison by reusing saved test30_v4_20261120/metrics.csv for clean-link episodes.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

from campe.config import SimConfig
from campe.oracle_diagnosis import OOD_DIAG_SCENARIOS, paired_t_summary
from campe.tridomain_loop import run_triloop_episode

ROOT = Path(__file__).resolve().parent
TEST30_CSV = ROOT / "results/triloop/test30_v4_20261120/metrics.csv"
OUT_DIR = ROOT / "results/triloop/control_plane_test30_20261120"

CONTROL_PLANE_SCENARIOS = (
    "mobile_shadow",
    "relay_intercept",
    "adversarial_mix",
    "blackout_chase",
    "direction_switch",
)

CP_LABELS = (
    "baseline_fixed",
    "baseline_fim",
    "baseline_mpc",
    "uav_active_state",
    "uav_full_follow",
    "uav_full_track",
    "uav_full_closed_loop",
    "uav_tridomain_coopt",
)


def _run_job_batch(jobs):
    cfg = SimConfig()
    out = []
    for label, method_key, planner, sc, seed in jobs:
        r = run_triloop_episode(
            ROOT,
            cfg,
            method_key=method_key,
            scenario=sc,
            seed=seed,
            planner=planner,
            device="cuda",
        )
        r["label"] = label
        out.append(r)
    return out


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = list(range(30))
    saved_df = pd.read_csv(TEST30_CSV)

    reused_rows = []
    existing_csv = OUT_DIR / "metrics.csv"
    if existing_csv.exists():
        # Fast incremental path: reuse all non-coopt rows already computed in OUT_DIR/metrics.csv
        prev_df = pd.read_csv(existing_csv)
        for _, row in prev_df[prev_df["label"] != "uav_tridomain_coopt"].iterrows():
            reused_rows.append(row.to_dict())
        clean_ood = {"strong_current", "random_target", "deceptive_target", "sensor_anomaly", "severe_thruster", "recurrent_shift"}
        for _, row in saved_df[(saved_df["tri_method"] == "uav_full_closed_loop") & (saved_df["scenario"].isin(clean_ood))].iterrows():
            d = row.to_dict()
            d["tri_method"] = "uav_tridomain_coopt"
            d["label"] = "uav_tridomain_coopt"
            reused_rows.append(d)
        jobs = []
        for sc in CONTROL_PLANE_SCENARIOS + ("long_burst_loss",):
            for seed in seeds:
                jobs.append(("uav_tridomain_coopt", "uav_tridomain_coopt", "full_mpc", sc, seed))
    else:
        # 1. Reuse existing 30-seed episodes from test30_v4_20261120
        keep_methods = {"baseline", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop"}
        for _, row in saved_df[saved_df["tri_method"].isin(keep_methods)].iterrows():
            d = row.to_dict()
            d["label"] = "baseline_mpc" if d["tri_method"] == "baseline" else d["tri_method"]
            reused_rows.append(d)

        # Also reuse clean-link OOD scenarios for uav_tridomain_coopt where link_stress is identically 0
        clean_ood = {"strong_current", "random_target", "deceptive_target", "sensor_anomaly", "severe_thruster", "recurrent_shift"}
        for _, row in saved_df[(saved_df["tri_method"] == "uav_full_closed_loop") & (saved_df["scenario"].isin(clean_ood))].iterrows():
            d = row.to_dict()
            d["tri_method"] = "uav_tridomain_coopt"
            d["label"] = "uav_tridomain_coopt"
            reused_rows.append(d)

        # 2. Build jobs for missing episodes
        jobs = []
        # (a) baseline_fixed and baseline_fim across all 5 control_plane scenarios
        for sc in CONTROL_PLANE_SCENARIOS:
            for label, pl in [("baseline_fixed", "fixed"), ("baseline_fim", "fim_mobility")]:
                for seed in seeds:
                    jobs.append((label, "baseline", pl, sc, seed))

        # (b) 5 existing methods on the 2 new control_plane scenarios (mobile_shadow, relay_intercept)
        for sc in ("mobile_shadow", "relay_intercept"):
            for label, m in [
                ("baseline_mpc", "baseline"),
                ("uav_active_state", "uav_active_state"),
                ("uav_full_follow", "uav_full_follow"),
                ("uav_full_track", "uav_full_track"),
                ("uav_full_closed_loop", "uav_full_closed_loop"),
            ]:
                for seed in seeds:
                    jobs.append((label, m, "full_mpc", sc, seed))

        # (c) uav_tridomain_coopt on all 5 control_plane scenarios + long_burst_loss
        for sc in CONTROL_PLANE_SCENARIOS + ("long_burst_loss",):
            for seed in seeds:
                jobs.append(("uav_tridomain_coopt", "uav_tridomain_coopt", "full_mpc", sc, seed))

    print(f"Total new episodes to run: {len(jobs)} (reused {len(reused_rows)} episodes from test30_v4_20261120)", flush=True)

    # Split jobs across 2 parallel workers
    batches = [jobs[i::12] for i in range(12)]
    new_rows = []
    done_count = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        for batch_res in ex.map(_run_job_batch, batches):
            new_rows.extend(batch_res)
            done_count += len(batch_res)
            print(f"[progress] {done_count}/{len(jobs)} episodes finished ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.concat([pd.DataFrame(reused_rows), pd.DataFrame(new_rows)], ignore_index=True)
    df.to_csv(OUT_DIR / "metrics.csv", index=False)

    # Summarize Control-Plane 5
    cp_df = df[df["scenario"].isin(CONTROL_PLANE_SCENARIOS)].copy()
    metrics = [
        "formation_score",
        "capture_success_medium",
        "capture_success_strict",
        "radius_error",
        "aoi",
        "per",
        "usv_distance",
        "full_mpc_fallback_rate",
        "uav_energy",
        "auv_energy",
        "uav_detection_rate",
    ]
    main_cp = cp_df.groupby("label")[metrics].mean().loc[list(CP_LABELS)].reset_index()
    main_cp.to_csv(OUT_DIR / "main_table_control_plane.csv", index=False)

    # Per-scenario table for Control-Plane 5
    per_sc = cp_df.groupby(["scenario", "label"])[metrics].mean().reset_index()
    per_sc.to_csv(OUT_DIR / "per_scenario_control_plane.csv", index=False)

    # Paired tests on Control-Plane 5 & OOD-10
    ood_df = df[df["scenario"].isin(OOD_DIAG_SCENARIOS) & df["label"].isin(
        ["baseline_mpc", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop", "uav_tridomain_coopt"]
    )].copy()

    paired_rows = []
    for scope_name, sub_df, refs in [
        ("control_plane_5", cp_df, ("baseline_fixed", "baseline_fim", "baseline_mpc", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop")),
        ("ood_10", ood_df, ("baseline_mpc", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop")),
    ]:
        for ref in refs:
            for m in metrics:
                a = sub_df[sub_df["label"] == "uav_tridomain_coopt"].groupby("seed")[m].mean().sort_index()
                b = sub_df[sub_df["label"] == ref].groupby("seed")[m].mean().sort_index()
                res = paired_t_summary((a - b).to_numpy())
                paired_rows.append({
                    "scope": scope_name,
                    "comparison": f"uav_tridomain_coopt - {ref}",
                    "metric": m,
                    "coopt_mean": float(a.mean()),
                    "ref_mean": float(b.mean()),
                    "delta_mean": res["mean"],
                    "delta_ci_low": res["ci_low"],
                    "delta_ci_high": res["ci_high"],
                    "p_value": res["p_value"],
                    "n_seeds": 30,
                })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT_DIR / "paired_differences.csv", index=False)

    print("\n=== CONTROL PLANE 5 SCENARIOS (30 FORMAL TEST SEEDS 0-29) ===", flush=True)
    print(main_cp.to_string(index=False), flush=True)

    print("\n=== KEY PAIRED TESTS ON CONTROL PLANE 5 (n=30) ===", flush=True)
    cp_p = paired_df[(paired_df["scope"] == "control_plane_5") & (paired_df["metric"].isin(["formation_score", "capture_success_medium", "capture_success_strict", "radius_error", "aoi", "per", "uav_energy", "auv_energy"]))]
    print(cp_p[["comparison", "metric", "delta_mean", "delta_ci_low", "delta_ci_high", "p_value"]].to_string(index=False), flush=True)

    print("\n=== OOD-10 SUMMARY (30 FORMAL TEST SEEDS 0-29) ===", flush=True)
    ood_main = ood_df.groupby("label")[metrics].mean().loc[
        ["baseline_mpc", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop", "uav_tridomain_coopt"]
    ]
    print(ood_main.to_string(), flush=True)

    summary = {
        "wall_seconds": time.perf_counter() - t0,
        "n_seeds": 30,
        "seeds": seeds,
        "all_slot_budgets_ok": bool(df["slot_budget_ok"].all()),
        "max_usv_distance": float(df["usv_distance"].max()),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved all results to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
