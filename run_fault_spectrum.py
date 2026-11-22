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
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from campe.config import SimConfig
from campe.experiment_guard import (
    build_shard_metadata,
    shard_metadata_matches,
    verify_freeze_manifest,
    write_shard_metadata,
)
from campe.oracle_diagnosis import OOD_DIAG_SCENARIOS, paired_seed_means, paired_t_summary
from campe.runtime import frozen_checkpoints, resolve_device
from campe.tridomain_loop import CAUSAL_BASELINE, run_triloop_episode

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/triloop/fault_spectrum_clean"

METHODS: Tuple[str, ...] = (
    "baseline",
    "baseline_causal",
    "uav_active_state",
    "uav_full_follow",
    "uav_full_track",
    "uav_full_closed_loop",
    "uav_tridomain_coopt",
)

ALL_FAULTS: Tuple[str, ...] = (
    "normal",
    "visual_occlusion",
    "rf_blackout",
    "air_dual_cascade",
    "air_water_compound",
)


def _parse_seeds(raw: Sequence[str]) -> List[int]:
    seeds: List[int] = []
    for token in raw:
        token = token.strip()
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid seed range: {token}")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(token))
    return list(dict.fromkeys(seeds))


def _shard_valid(
    path: Path,
    fault_profile: str,
    method_key: str,
    scenarios: Sequence[str],
    seeds: Sequence[int],
    expected_meta: Dict[str, Any],
) -> bool:
    if not path.is_file() or not shard_metadata_matches(path, expected_meta):
        return False
    try:
        sdf = pd.read_csv(path, usecols=["fault_profile", "tri_method", "scenario", "seed", "device"])
    except Exception:
        return False
    if set(sdf["device"].astype(str).unique()) != {str(expected_meta["device"])}:
        return False
    expected = {(fault_profile, method_key, str(sc), int(sd)) for sc in scenarios for sd in seeds}
    if len(sdf) != len(expected):
        return False
    actual = {
        (str(r.fault_profile), str(r.tri_method), str(r.scenario), int(r.seed))
        for r in sdf[["fault_profile", "tri_method", "scenario", "seed"]].itertuples(index=False)
    }
    return actual == expected


def _worker_init(precision: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(precision)


def _run_batch(args_tuple: Tuple[str, str, List[Tuple[str, int]], str, int | None]) -> List[Dict[str, Any]]:
    fault_profile, method_key, sc_seed_list, device_name, max_steps = args_tuple
    device = resolve_device(device_name)
    cfg = SimConfig() if max_steps is None else SimConfig(max_steps=max_steps)
    rows: List[Dict[str, Any]] = []
    for scenario, seed in sc_seed_list:
        r = run_triloop_episode(
            ROOT,
            cfg,
            method_key=method_key,
            scenario=scenario,
            seed=seed,
            planner="full_mpc",
            device=str(device),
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
        base_f = sub_f[sub_f["tri_method"] == CAUSAL_BASELINE]
        if base_f.empty:
            continue
        for m_key in METHODS:
            if m_key == CAUSAL_BASELINE:
                continue
            m_f = sub_f[sub_f["tri_method"] == m_key]
            if m_f.empty:
                continue
            m_seed, base_seed = paired_seed_means(m_f, base_f, present_metrics, ("scenario",))
            for col in present_metrics:
                diffs = (m_seed[col] - base_seed[col]).dropna().to_numpy(dtype=np.float64)
                if len(diffs) < 2:
                    continue
                st = paired_t_summary(diffs)
                vs_base_rows.append({
                    "fault_profile": fp,
                    "tri_method": m_key,
                    "reference_method": CAUSAL_BASELINE,
                    "metric": col,
                    "method_mean": float(m_seed[col].mean()),
                    "baseline_mean": float(base_seed[col].mean()),
                    "delta_mean": st["mean"],
                    "delta_ci_low": st["ci_low"],
                    "delta_ci_high": st["ci_high"],
                    "p_value": st["p_value"],
                    "n_seeds": st["n"],
                })
    vs_base_df = pd.DataFrame(vs_base_rows, columns=[
        "fault_profile", "tri_method", "reference_method", "metric", "method_mean", "baseline_mean",
        "delta_mean", "delta_ci_low", "delta_ci_high", "p_value", "n_seeds",
    ])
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
            for ref in (CAUSAL_BASELINE, "baseline", "uav_active_state", "uav_full_follow",
                        "uav_full_track", "uav_full_closed_loop"):
                if ref == champ:
                    continue
                r_sub = sub_f[sub_f["tri_method"] == ref]
                if r_sub.empty:
                    continue
                c_seed, r_seed = paired_seed_means(c_sub, r_sub, present_metrics, ("scenario",))
                for col in comp_metrics:
                    if col not in c_seed.columns or col not in r_seed.columns:
                        continue
                    diffs = (c_seed[col] - r_seed[col]).dropna().to_numpy(dtype=np.float64)
                    if len(diffs) < 2:
                        continue
                    st = paired_t_summary(diffs)
                    comp_rows.append({
                        "fault_profile": fp,
                        "comparison": f"{champ} - {ref}",
                        "metric": col,
                        "champ_mean": float(c_seed[col].mean()),
                        "ref_mean": float(r_seed[col].mean()),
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

    # 5. Concise Chinese markdown summary (dynamic seed split label)
    seeds_used = sorted(int(s) for s in df["seed"].unique())
    uses_reserved_test = any(0 <= s <= 29 for s in seeds_used)
    seed_title = f"{len(seeds_used)} 正式测试种子（{seeds_used[0]}–{seeds_used[-1]}）" if uses_reserved_test else f"{len(seeds_used)} 开发种子（{seeds_used[0]}–{seeds_used[-1]}）"
    lines = [
        f"# {seed_title}空中双故障与复合空–水故障谱评估报告",
        "",
        f"- 种子：{seeds_used[0]}–{seeds_used[-1]}（共 {len(seeds_used)} 个配对种子；{'包含保留测试种子' if uses_reserved_test else '开发集验证'}）",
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
        lines.append("| 方法 | 任务分数 | Δ分数 vs baseline_causal | 中等成功率 | 严格成功率 | 径向误差 (m) | 水声 AoI (s) | 故障期分数 | 故障后分数 | UAV 能耗 (J) | AUV 能耗 (J) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub_m.iterrows():
            m_key = r["tri_method"]
            if m_key == CAUSAL_BASELINE:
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
    parser.add_argument("--seeds", nargs="+", default=["1000-1009"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--faults", nargs="+", choices=ALL_FAULTS, default=list(ALL_FAULTS))
    parser.add_argument("--allow-test-seeds", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path)
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    if any(s < 0 for s in seeds):
        parser.error("seeds must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    cfg = SimConfig() if args.max_steps is None else SimConfig(max_steps=args.max_steps)
    uses_reserved = any(0 <= s <= 29 for s in seeds)
    if uses_reserved and not args.allow_test_seeds:
        raise RuntimeError("Seeds 0-29 are reserved; pass --allow-test-seeds --freeze-manifest <path> after freeze.")
    if uses_reserved:
        if args.freeze_manifest is None:
            raise RuntimeError("Reserved test seeds require a valid --freeze-manifest.")
        verify_freeze_manifest(
            ROOT,
            args.freeze_manifest.resolve(),
            expected_device=args.device,
            expected_precision=args.precision,
            config=cfg,
        )

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    t0 = time.perf_counter()
    out_dir = args.output.resolve()
    shard_dir = out_dir / "_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    before = frozen_checkpoints(ROOT, ("td3_4auv.pt",))

    scenarios = list(OOD_DIAG_SCENARIOS)
    all_parts: List[pd.DataFrame] = []
    expected_keys: set[tuple[str, str, str, int]] = set()
    mp_ctx = multiprocessing.get_context("spawn")

    # Run EVERY (fault_profile, method_key, scenario, seed) freshly on the exact same device.
    # Zero cross-method copying and zero cross-device mixing.
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(args.precision,),
    ) as ex:
        for fp in args.faults:
            fp_t0 = time.perf_counter()
            print(f"\n=== Starting fault profile: {fp} ({len(seeds)} seeds x OOD-10, workers={args.workers}, device={args.device}) ===", flush=True)
            for m_key in METHODS:
                expected_keys |= {(fp, m_key, sc, sd) for sc in scenarios for sd in seeds}
                shard_meta = build_shard_metadata(
                    ROOT,
                    device_name=args.device,
                    precision=args.precision,
                    config=cfg,
                    scope={
                        "fault_profile": fp,
                        "method": m_key,
                        "scenarios": scenarios,
                        "seeds": seeds,
                        "max_steps": args.max_steps,
                    },
                )
                shard_path = shard_dir / f"{fp}__{m_key}.csv"
                if _shard_valid(shard_path, fp, m_key, scenarios, seeds, shard_meta):
                    sub_df = pd.read_csv(shard_path)
                    print(f"  [reuse verified] {shard_path.name} ({len(sub_df)} rows)", flush=True)
                else:
                    pairs = [(sc, sd) for sd in seeds for sc in scenarios]
                    n_chunks = max(args.workers * 2, 12)
                    chunks = [pairs[i::n_chunks] for i in range(n_chunks) if pairs[i::n_chunks]]
                    batch_args = [(fp, m_key, ch, args.device, args.max_steps) for ch in chunks]

                    new_rows: List[Dict[str, Any]] = []
                    m_t0 = time.perf_counter()
                    for res in ex.map(_run_batch, batch_args):
                        new_rows.extend(res)
                    sub_df = pd.DataFrame(new_rows)
                    sub_df.to_csv(shard_path, index=False)
                    write_shard_metadata(shard_path, shard_meta)
                    print(
                        f"  [done] {fp}/{m_key}: {len(sub_df)} eps in {time.perf_counter() - m_t0:.1f}s "
                        f"| score={sub_df['formation_score'].mean():.4f} med={sub_df['capture_success_medium'].mean()*100:.1f}% "
                        f"strict={sub_df['capture_success_strict'].mean()*100:.1f}% aoi={sub_df['aoi'].mean():.3f}s",
                        flush=True,
                    )
                all_parts.append(sub_df)
            print(f"=== Finished fault profile {fp} in {time.perf_counter() - fp_t0:.1f}s ===", flush=True)

    after = frozen_checkpoints(ROOT, ("td3_4auv.pt",))
    if after != before:
        raise RuntimeError("Frozen checkpoint hashes changed!")

    full_df = pd.concat(all_parts, ignore_index=True)
    actual_keys = {
        (str(r.fault_profile), str(r.tri_method), str(r.scenario), int(r.seed))
        for r in full_df[["fault_profile", "tri_method", "scenario", "seed"]].itertuples(index=False)
    }
    if len(full_df) != len(expected_keys) or actual_keys != expected_keys:
        raise RuntimeError(f"Key mismatch on merge: rows={len(full_df)}, unique={len(actual_keys)}, expected={len(expected_keys)}")
    if set(full_df["device"].astype(str).unique()) != {args.device}:
        raise RuntimeError(f"Device mismatch in fault spectrum matrix: got {full_df['device'].unique().tolist()}, expected [{args.device!r}]")
    full_df.to_csv(out_dir / "metrics.csv", index=False)
    summary = _build_reports(full_df, out_dir, wall_sec=time.perf_counter() - t0)
    print("\n=== FAULT SPECTRUM SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("\n" + (out_dir / "report_zh.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
