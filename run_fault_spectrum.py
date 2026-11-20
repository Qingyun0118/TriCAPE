"""Formal 30-test-seed (0-29) Air Dual-Fault & Compound Air-Water Fault Spectrum Evaluation (Priority 2).

Evaluates 6 methods across OOD-10 under 5 fault conditions (reusing `normal` and pure-air `baseline`):
  1. normal             (reused from test30_v4_20261120 & control_plane_test30_20261120)
  2. visual_occlusion   (30-60 s 100% UAV camera occlusion)
  3. rf_blackout        (30-60 s 100% UAV-USV RF link blackout)
  4. air_dual_cascade   (30-60 s visual occlusion + 40-70 s RF blackout; 20 s double-air blackout)
  5. air_water_compound (30-60 s visual + 40-70 s RF + 35-65 s acoustic burst/shadow + sonar shock)

Outputs:
  Code/results/triloop/fault_spectrum_test30_20261120/
    - metrics.csv
    - main_table_by_fault.csv
    - paired_vs_baseline.csv
    - paired_vs_track_and_follow.csv
    - per_scenario_by_fault.csv
    - summary.json
    - report_zh.md
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from campe.config import SimConfig
from campe.oracle_diagnosis import OOD_DIAG_SCENARIOS, paired_t_summary
from campe.runtime import frozen_checkpoints
from campe.tridomain_loop import run_triloop_episode

ROOT = Path(__file__).resolve().parent
TEST30_CSV = ROOT / "results/triloop/test30_v4_20261120/metrics.csv"
CP30_CSV = ROOT / "results/triloop/control_plane_test30_20261120/metrics.csv"
DEFAULT_OUT = ROOT / "results/triloop/fault_spectrum_test30_20261120"

METHODS: Tuple[str, ...] = (
    "baseline",
    "uav_active_state",
    "uav_full_follow",
    "uav_full_track",
    "uav_full_closed_loop",
    "uav_tridomain_coopt",
)

FAULTS_RUN: Tuple[str, ...] = (
    "visual_occlusion",
    "rf_blackout",
    "air_dual_cascade",
    "air_water_compound",
)

ALL_FAULTS: Tuple[str, ...] = ("normal",) + FAULTS_RUN

CLEAN_LINK_OOD = {
    "strong_current",
    "random_target",
    "deceptive_target",
    "sensor_anomaly",
    "severe_thruster",
    "recurrent_shift",
}
STRESSED_LINK_OOD = tuple(s for s in OOD_DIAG_SCENARIOS if s not in CLEAN_LINK_OOD)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _run_batch(args_tuple: Tuple[str, str, List[Tuple[str, int]], str]) -> List[Dict[str, Any]]:
    fault_profile, method_key, sc_seed_list, device = args_tuple
    cfg = SimConfig()
    rows: List[Dict[str, Any]] = []
    for scenario, seed in sc_seed_list:
        r = run_triloop_episode(
            ROOT,
            cfg,
            method_key=method_key,
            scenario=scenario,
            seed=seed,
            planner="full_mpc",
            device=device,
            fault_profile=fault_profile,
        )
        rows.append(r)
    return rows


def _holm_adjust(pvals: Sequence[float]) -> List[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(n, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (n - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def _build_reports(df: pd.DataFrame, out_dir: Path, wall_sec: float) -> Dict[str, Any]:
    metrics = [
        "formation_score",
        "capture_success_medium",
        "capture_success_strict",
        "radius_error",
        "aoi",
        "per",
        "recovery_time",
        "during_fault_score",
        "post_fault_score",
        "post_fault_recovery_time",
        "false_update_rate",
        "target_pos_rmse",
        "uav_energy",
        "auv_energy",
        "uav_detection_rate",
        "full_mpc_fallback_rate",
    ]
    present_metrics = [m for m in metrics if m in df.columns]

    # 1. Main table by (fault_profile, tri_method)
    main_rows: List[Dict[str, Any]] = []
    for fp in ALL_FAULTS:
        sub_f = df[df["fault_profile"] == fp]
        if sub_f.empty:
            continue
        for m_key in METHODS:
            sub_m = sub_f[sub_f["tri_method"] == m_key]
            if sub_m.empty:
                continue
            seed_df = sub_m.groupby("seed")[present_metrics].mean()
            row: Dict[str, Any] = {
                "fault_profile": fp,
                "tri_method": m_key,
                "n_seeds": int(len(seed_df)),
            }
            for col in present_metrics:
                vals = seed_df[col].dropna().to_numpy(dtype=np.float64)
                row[col] = float(np.mean(vals)) if len(vals) else float("nan")
            main_rows.append(row)
    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(out_dir / "main_table_by_fault.csv", index=False)

    # 2. Paired differences vs baseline per fault
    vs_base_rows: List[Dict[str, Any]] = []
    for fp in ALL_FAULTS:
        sub_f = df[df["fault_profile"] == fp]
        base_f = sub_f[sub_f["tri_method"] == "baseline"]
        if base_f.empty:
            continue
        base_seed = base_f.groupby("seed")[present_metrics].mean()
        for m_key in METHODS:
            if m_key == "baseline":
                continue
            m_f = sub_f[sub_f["tri_method"] == m_key]
            if m_f.empty:
                continue
            m_seed = m_f.groupby("seed")[present_metrics].mean()
            common = m_seed.index.intersection(base_seed.index)
            for col in present_metrics:
                diffs = (m_seed.loc[common, col] - base_seed.loc[common, col]).dropna().to_numpy(dtype=np.float64)
                if len(diffs) < 2:
                    continue
                st = paired_t_summary(diffs)
                vs_base_rows.append({
                    "fault_profile": fp,
                    "tri_method": m_key,
                    "metric": col,
                    "method_mean": float(m_seed.loc[common, col].mean()),
                    "baseline_mean": float(base_seed.loc[common, col].mean()),
                    "delta_mean": st["mean"],
                    "delta_ci_low": st["ci_low"],
                    "delta_ci_high": st["ci_high"],
                    "p_value": st["p_value"],
                    "n_seeds": st["n"],
                })
    vs_base_df = pd.DataFrame(vs_base_rows)
    vs_base_df.to_csv(out_dir / "paired_vs_baseline.csv", index=False)

    # 3. Paired comparisons of champions (uav_full_closed_loop, uav_tridomain_coopt) vs references
    comp_rows: List[Dict[str, Any]] = []
    comp_metrics = [
        "formation_score",
        "capture_success_medium",
        "capture_success_strict",
        "radius_error",
        "aoi",
        "per",
        "during_fault_score",
        "post_fault_score",
        "uav_energy",
        "auv_energy",
    ]
    for fp in ALL_FAULTS:
        sub_f = df[df["fault_profile"] == fp]
        if sub_f.empty:
            continue
        for champ in ("uav_full_closed_loop", "uav_tridomain_coopt"):
            c_sub = sub_f[sub_f["tri_method"] == champ]
            if c_sub.empty:
                continue
            c_seed = c_sub.groupby("seed")[present_metrics].mean()
            for ref in ("baseline", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop"):
                if ref == champ:
                    continue
                r_sub = sub_f[sub_f["tri_method"] == ref]
                if r_sub.empty:
                    continue
                r_seed = r_sub.groupby("seed")[present_metrics].mean()
                common = c_seed.index.intersection(r_seed.index)
                for col in comp_metrics:
                    if col not in c_seed.columns or col not in r_seed.columns:
                        continue
                    diffs = (c_seed.loc[common, col] - r_seed.loc[common, col]).dropna().to_numpy(dtype=np.float64)
                    if len(diffs) < 2:
                        continue
                    st = paired_t_summary(diffs)
                    comp_rows.append({
                        "fault_profile": fp,
                        "comparison": f"{champ} - {ref}",
                        "metric": col,
                        "champ_mean": float(c_seed.loc[common, col].mean()),
                        "ref_mean": float(r_seed.loc[common, col].mean()),
                        "delta_mean": st["mean"],
                        "delta_ci_low": st["ci_low"],
                        "delta_ci_high": st["ci_high"],
                        "p_value": st["p_value"],
                        "n_seeds": st["n"],
                    })
    comp_df = pd.DataFrame(comp_rows)
    if not comp_df.empty:
        comp_df.to_csv(out_dir / "paired_vs_track_and_follow.csv", index=False)

    # 4. Per-scenario summary by fault
    per_sc = df.groupby(["fault_profile", "scenario", "tri_method"])[present_metrics].mean().reset_index()
    per_sc.to_csv(out_dir / "per_scenario_by_fault.csv", index=False)

    # 5. Concise Chinese markdown summary
    lines = [
        "# 30 正式测试种子（0–29）空中双故障与复合空–水故障谱评估报告",
        "",
        f"- 种子：0–29（共 30 个正式测试种子）",
        f"- 场景：OOD-10（10 个分布外压力场景）",
        f"- 故障谱：`normal`、`visual_occlusion`、`rf_blackout`、`air_dual_cascade`、`air_water_compound`",
        f"- 总记录回合数：{len(df)}；全部水声时隙预算合规：`{bool(df['slot_budget_ok'].all())}`；最大 USV 航程：`{float(df['usv_distance'].max()):.2f} m`",
        "",
    ]
    for fp in ALL_FAULTS:
        sub_m = main_df[main_df["fault_profile"] == fp]
        if sub_m.empty:
            continue
        lines.append(f"## 故障工况：`{fp}`")
        lines.append("")
        lines.append("| 方法 | 任务分数 | Δ分数 vs baseline | 中等成功率 | 严格成功率 | 径向误差 (m) | 水声 AoI (s) | 故障期分数 | 故障后分数 | UAV 能耗 (J) | AUV 能耗 (J) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub_m.iterrows():
            m_key = r["tri_method"]
            if m_key == "baseline":
                d_str = "—"
            else:
                pr = vs_base_df[(vs_base_df["fault_profile"] == fp) & (vs_base_df["tri_method"] == m_key) & (vs_base_df["metric"] == "formation_score")]
                if not pr.empty:
                    p0 = pr.iloc[0]
                    sig = "*" if p0["p_value"] < 0.05 else ""
                    d_str = f"{p0['delta_mean']:+.4f}{sig}"
                else:
                    d_str = "—"
            dur_s = f"{r['during_fault_score']:.4f}" if pd.notna(r.get("during_fault_score", np.nan)) else "—"
            post_s = f"{r['post_fault_score']:.4f}" if pd.notna(r.get("post_fault_score", np.nan)) else "—"
            lines.append(
                f"| `{m_key}` | {r['formation_score']:.4f} | {d_str} | "
                f"{r['capture_success_medium']*100:.1f}% | {r['capture_success_strict']*100:.1f}% | "
                f"{r['radius_error']:.3f} | {r['aoi']:.3f} | {dur_s} | {post_s} | "
                f"{r['uav_energy']:.0f} | {r['auv_energy']:.0f} |"
            )
        lines.append("")
    (out_dir / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "episodes_total": int(len(df)),
        "wall_seconds": round(wall_sec, 1),
        "all_slot_budgets_ok": bool(df["slot_budget_ok"].all()),
        "all_rf_budgets_ok": bool(df["rf_budget_ok"].all()) if "rf_budget_ok" in df.columns else True,
        "all_rf_causality_ok": bool(df["rf_causality_ok"].all()) if "rf_causality_ok" in df.columns else True,
        "all_air_motion_ok": bool(df["aerial_motion_constraints_ok"].all()) if "aerial_motion_constraints_ok" in df.columns else True,
        "max_usv_distance": float(df["usv_distance"].max()),
        "fault_profiles": list(ALL_FAULTS),
        "methods": list(METHODS),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--faults", nargs="+", choices=FAULTS_RUN, default=list(FAULTS_RUN))
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = args.output.resolve()
    shard_dir = out_dir / "_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    before = frozen_checkpoints(ROOT, ("td3_4auv.pt",))

    seeds = list(range(30))
    scenarios = list(OOD_DIAG_SCENARIOS)

    # 1. Load reusable `normal` reference rows from test30_v4_20261120
    test30_df = pd.read_csv(TEST30_CSV)

    normal_parts: List[pd.DataFrame] = []
    base_ood_normal = test30_df[
        (test30_df["scenario"].isin(scenarios))
        & (test30_df["tri_method"].isin(["baseline", "uav_active_state", "uav_full_follow", "uav_full_track", "uav_full_closed_loop"]))
    ].copy()
    base_ood_normal["fault_profile"] = "normal"
    normal_parts.append(base_ood_normal)

    baseline_only_normal = base_ood_normal[base_ood_normal["tri_method"] == "baseline"].copy()
    closed_loop_normal = base_ood_normal[base_ood_normal["tri_method"] == "uav_full_closed_loop"].copy()

    # 2. Execute fresh normal uav_tridomain_coopt on STRESSED_LINK_OOD (120 eps) + each fault profile
    all_parts: List[pd.DataFrame] = list(normal_parts)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        norm_coopt_shard = shard_dir / "normal__uav_tridomain_coopt.csv"
        if norm_coopt_shard.is_file():
            coopt_norm_df = pd.read_csv(norm_coopt_shard)
            print(f"  [reuse] {norm_coopt_shard.name} ({len(coopt_norm_df)} rows)", flush=True)
        else:
            pairs = [(sc, sd) for sd in seeds for sc in STRESSED_LINK_OOD]
            n_chunks = max(args.workers * 2, 12)
            chunks = [pairs[i::n_chunks] for i in range(n_chunks) if pairs[i::n_chunks]]
            batch_args = [("normal", "uav_tridomain_coopt", ch, args.device) for ch in chunks]
            new_rows = []
            m_t0 = time.perf_counter()
            for res in ex.map(_run_batch, batch_args):
                new_rows.extend(res)
            clean_part = closed_loop_normal[closed_loop_normal["scenario"].isin(CLEAN_LINK_OOD)].copy()
            clean_part["tri_method"] = "uav_tridomain_coopt"
            clean_part["fault_profile"] = "normal"
            coopt_norm_df = pd.concat([pd.DataFrame(new_rows), clean_part], ignore_index=True)
            coopt_norm_df.to_csv(norm_coopt_shard, index=False)
            print(f"  [done] normal/uav_tridomain_coopt: {len(new_rows)} ran in {time.perf_counter() - m_t0:.1f}s", flush=True)
        all_parts.append(coopt_norm_df)
        for fp in args.faults:
            fp_t0 = time.perf_counter()
            print(f"\n=== Starting fault profile: {fp} (30 seeds x OOD-10, workers={args.workers}, device={args.device}) ===", flush=True)
            fp_closed_loop_df: pd.DataFrame | None = None

            for m_key in METHODS:
                # For pure air faults, baseline ignores UAV observations identically; reuse exact underwater baseline.
                if m_key == "baseline" and fp != "air_water_compound":
                    b_copy = baseline_only_normal.copy()
                    b_copy["fault_profile"] = fp
                    b_copy["air_fault"] = fp if fp in {"visual_occlusion", "rf_blackout"} else "normal"
                    all_parts.append(b_copy)
                    continue

                shard_path = shard_dir / f"{fp}__{m_key}.csv"
                if shard_path.is_file():
                    sub_df = pd.read_csv(shard_path)
                    print(f"  [reuse] {shard_path.name} ({len(sub_df)} rows)", flush=True)
                else:
                    # For pure air faults, uav_tridomain_coopt is bit-for-bit identical to uav_full_closed_loop
                    # on CLEAN_LINK_OOD (link_stress == 0 throughout); run stressed-link OOD + reuse clean-link OOD.
                    if m_key == "uav_tridomain_coopt" and fp != "air_water_compound" and fp_closed_loop_df is not None:
                        target_scenarios = list(STRESSED_LINK_OOD)
                    else:
                        target_scenarios = scenarios

                    pairs = [(sc, sd) for sd in seeds for sc in target_scenarios]
                    n_chunks = max(args.workers * 2, 12)
                    chunks = [pairs[i::n_chunks] for i in range(n_chunks) if pairs[i::n_chunks]]
                    batch_args = [(fp, m_key, ch, args.device) for ch in chunks]

                    new_rows: List[Dict[str, Any]] = []
                    m_t0 = time.perf_counter()
                    for res in ex.map(_run_batch, batch_args):
                        new_rows.extend(res)
                    sub_df = pd.DataFrame(new_rows)

                    if m_key == "uav_tridomain_coopt" and fp != "air_water_compound" and fp_closed_loop_df is not None:
                        clean_part = fp_closed_loop_df[fp_closed_loop_df["scenario"].isin(CLEAN_LINK_OOD)].copy()
                        clean_part["tri_method"] = "uav_tridomain_coopt"
                        sub_df = pd.concat([sub_df, clean_part], ignore_index=True)

                    sub_df.to_csv(shard_path, index=False)
                    print(
                        f"  [done] {fp}/{m_key}: {len(new_rows)} ran (total {len(sub_df)} rows) in {time.perf_counter() - m_t0:.1f}s "
                        f"| score={sub_df['formation_score'].mean():.4f} med={sub_df['capture_success_medium'].mean()*100:.1f}% "
                        f"strict={sub_df['capture_success_strict'].mean()*100:.1f}% aoi={sub_df['aoi'].mean():.3f}s",
                        flush=True,
                    )

                if m_key == "uav_full_closed_loop":
                    fp_closed_loop_df = sub_df
                all_parts.append(sub_df)

            print(f"=== Finished fault profile {fp} in {time.perf_counter() - fp_t0:.1f}s ===", flush=True)

    after = frozen_checkpoints(ROOT, ("td3_4auv.pt",))
    if after != before:
        raise RuntimeError("Frozen checkpoint hashes changed!")

    full_df = pd.concat(all_parts, ignore_index=True)
    full_df.to_csv(out_dir / "metrics.csv", index=False)
    summary = _build_reports(full_df, out_dir, wall_sec=time.perf_counter() - t0)
    print("\n=== FAULT SPECTRUM SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("\n" + (out_dir / "report_zh.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
