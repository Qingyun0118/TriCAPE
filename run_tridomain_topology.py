"""Formal 30-test-seed (0-29) Evaluation of Priority 3: Unified Tri-Domain Closed-Loop + Dynamic Multi-Hop Topology.

Evaluates 6 methods across the exact 19-condition topology fault matrix from Experiments 2/3
(none + 6 fault families x 3 severity levels: random_loss, burst_loss, single_link,
multi_link, node_failure, snr_drop) over all 30 formal test seeds (0-29):
  - Evaluates fixed, heuristic, learning and the three tri-domain variants
    under the same runtime and complete fault matrix.
  - Plus a non-stationary OOD + multi-hop fault compound stress suite (`joint`, `strong_current`, `deceptive_target`
    paired with `single_link` L2, `burst_loss` L2, `snr_drop` L2, `multi_link` L1) across 30 formal test seeds!

Outputs:
  Code/results/triloop/topology_unified_test30_20261120/
    - metrics_main19.csv
    - main_table_overall.csv
    - table_by_fault_family.csv
    - paired_differences.csv
    - metrics_nonstationary.csv
    - nonstationary_summary.csv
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
    write_freeze_manifest,
    write_shard_metadata,
)
from campe.oracle_diagnosis import paired_seed_means, paired_t_summary
from campe.runtime import frozen_checkpoints, resolve_device, runtime_metadata, sha256
from campe.topology_network import FaultSpec
from campe.tridomain_topology import run_tridomain_topology_episode

ROOT = Path(__file__).resolve().parent
PPO_CKPTS: Tuple[Path, ...] = (
    ROOT / "results/topology/full_study_20261114/training/seed0/best.pt",
    ROOT / "results/topology/full_study_20261114/training/seed1/best.pt",
)
DEFAULT_OUT = ROOT / "results/triloop/topology_unified_clean"

FAMILIES: Tuple[str, ...] = (
    "random_loss",
    "burst_loss",
    "single_link",
    "multi_link",
    "node_failure",
    "snr_drop",
)

MAIN_CONDITIONS: List[Tuple[str, int]] = [("none", 1)] + [
    (fam, lvl) for fam in FAMILIES for lvl in (1, 2, 3)
]

ALL_METHODS: Tuple[str, ...] = (
    "fixed_base",
    "heuristic_base",
    "learning_base",
    "hyst_topo_only",
    "fixed_triloop",
    "tridomain_topo_unified",
)

NONSTAT_METHODS = ("fixed_base", "learning_base", "hyst_topo_only", "fixed_triloop", "tridomain_topo_unified")

NONSTAT_STRESS: List[Tuple[str, str, int]] = [
    ("joint", "single_link", 2),
    ("strong_current", "snr_drop", 2),
    ("deceptive_target", "burst_loss", 2),
    ("joint", "multi_link", 1),
]


def _worker_init(precision: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(precision)


def _run_main_batch(args_tuple: Tuple[str, List[Tuple[str, int, int]], str, int | None]) -> List[Dict[str, Any]]:
    method_key, jobs, device_name, max_steps = args_tuple
    jobs_with_scenario = [("source", family, level, seed) for family, level, seed in jobs]
    return _run_nonstat_batch((method_key, jobs_with_scenario, device_name, max_steps))


def _run_nonstat_batch(args_tuple: Tuple[str, List[Tuple[str, str, int, int]], str, int | None]) -> List[Dict[str, Any]]:
    method_key, jobs, device_name, max_steps = args_tuple
    device = resolve_device(device_name)
    cfg = SimConfig() if max_steps is None else SimConfig(max_steps=max_steps)
    rows: List[Dict[str, Any]] = []
    for scenario, family, level, seed in jobs:
        fault = FaultSpec(family=family, level=level, start=45.0, duration=150.0)
        if method_key == "learning_base":
            sub_rows = [
                run_tridomain_topology_episode(
                    ROOT, cfg, method_key, fault, seed,
                    scenario=scenario, device=str(device), learning_checkpoint=ckpt, record=True,
                )
                for ckpt in PPO_CKPTS
            ]
            row = dict(sub_rows[0])
            for key, value in sub_rows[0].items():
                if isinstance(value, bool):
                    row[key] = all(bool(item[key]) for item in sub_rows)
                elif isinstance(value, (int, float, np.number)) and key not in {"seed", "level"}:
                    values = [float(item[key]) for item in sub_rows if pd.notna(item[key])]
                    row[key] = float(np.mean(values)) if values else float("nan")
        else:
            row = run_tridomain_topology_episode(
                ROOT, cfg, method_key, fault, seed, scenario=scenario, device=str(device), record=True,
            )
        row["device"] = str(device)
        rows.append(row)
    return rows


def _build_reports(
    main_df: pd.DataFrame,
    nonstat_df: pd.DataFrame,
    out_dir: Path,
    wall_sec: float,
) -> Dict[str, Any]:
    metrics = [
        "formation_score",
        "capture_success_medium",
        "during_fault_score_mean",
        "connectivity_ratio_mean",
        "aoi_online_mean",
        "switches_per_minute",
        "delivery_ratio",
        "radius_error",
        "uav_energy",
    ]
    present = [m for m in metrics if m in main_df.columns]

    # 1. Overall 19-condition seed-level means
    overall_rows = []
    for m_key in ALL_METHODS:
        sub = main_df[main_df["topo_method"] == m_key]
        if sub.empty:
            continue
        seed_df = sub.groupby("seed")[present].mean()
        row: Dict[str, Any] = {"topo_method": m_key, "n_seeds": int(len(seed_df))}
        for c in present:
            row[c] = float(seed_df[c].mean())
        overall_rows.append(row)
    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(out_dir / "main_table_overall.csv", index=False)

    # 2. Per-fault-family summary (averaged over levels 1..3 and seeds 0..29)
    fam_rows = []
    for fam in ("none",) + FAMILIES:
        sub_f = main_df[main_df["fault_family"] == fam]
        for m_key in ALL_METHODS:
            sub_m = sub_f[sub_f["topo_method"] == m_key]
            if sub_m.empty:
                continue
            seed_df = sub_m.groupby("seed")[present].mean()
            row = {"fault_family": fam, "topo_method": m_key, "n_seeds": int(len(seed_df))}
            for c in present:
                row[c] = float(seed_df[c].mean())
            fam_rows.append(row)
    fam_df = pd.DataFrame(fam_rows)
    fam_df.to_csv(out_dir / "table_by_fault_family.csv", index=False)

    # 3. Paired statistical tests across 30 seeds (overall + soft faults + hard faults)
    soft_fams = {"random_loss", "burst_loss", "snr_drop"}
    hard_fams = {"single_link", "multi_link"}
    scopes = [
        ("all_19", main_df),
        ("soft_faults_9", main_df[main_df["fault_family"].isin(soft_fams)]),
        ("hard_link_faults_6", main_df[main_df["fault_family"].isin(hard_fams)]),
        ("single_link_3", main_df[main_df["fault_family"] == "single_link"]),
        ("multi_link_3", main_df[main_df["fault_family"] == "multi_link"]),
        ("snr_drop_3", main_df[main_df["fault_family"] == "snr_drop"]),
        ("random_loss_3", main_df[main_df["fault_family"] == "random_loss"]),
        ("burst_loss_3", main_df[main_df["fault_family"] == "burst_loss"]),
    ]
    paired_rows = []
    test_metrics = [
        "formation_score",
        "capture_success_medium",
        "during_fault_score_mean",
        "connectivity_ratio_mean",
        "aoi_online_mean",
        "switches_per_minute",
        "delivery_ratio",
    ]
    for scope_name, sdf in scopes:
        for champ in ("tridomain_topo_unified", "hyst_topo_only"):
            c_sub = sdf[sdf["topo_method"] == champ]
            if c_sub.empty:
                continue
            for ref in ("fixed_base", "heuristic_base", "learning_base", "hyst_topo_only", "fixed_triloop"):
                if ref == champ:
                    continue
                r_sub = sdf[sdf["topo_method"] == ref]
                if r_sub.empty:
                    continue
                c_seed, r_seed = paired_seed_means(c_sub, r_sub, test_metrics, ("fault_family", "level"))
                for m in test_metrics:
                    diffs = (c_seed[m] - r_seed[m]).dropna().to_numpy(dtype=np.float64)
                    if len(diffs) < 2:
                        continue
                    st = paired_t_summary(diffs)
                    paired_rows.append({
                        "scope": scope_name,
                        "comparison": f"{champ} - {ref}",
                        "metric": m,
                        "champ_mean": float(c_seed[m].mean()),
                        "ref_mean": float(r_seed[m].mean()),
                        "delta_mean": st["mean"],
                        "delta_ci_low": st["ci_low"],
                        "delta_ci_high": st["ci_high"],
                        "p_value": st["p_value"],
                        "n_seeds": st["n"],
                    })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_differences.csv", index=False)

    # 4. Non-stationary compound summary
    nonstat_sum = pd.DataFrame()
    if not nonstat_df.empty:
        ns_metrics = [m for m in present if m in nonstat_df.columns]
        ns_rows = []
        for m_key in ("fixed_base", "learning_base", "hyst_topo_only", "fixed_triloop", "tridomain_topo_unified"):
            sub = nonstat_df[nonstat_df["topo_method"] == m_key]
            if sub.empty:
                continue
            seed_df = sub.groupby("seed")[ns_metrics].mean()
            r = {"topo_method": m_key, "n_seeds": int(len(seed_df))}
            for c in ns_metrics:
                r[c] = float(seed_df[c].mean())
            ns_rows.append(r)
        nonstat_sum = pd.DataFrame(ns_rows)
        nonstat_sum.to_csv(out_dir / "nonstationary_summary.csv", index=False)

    # 5. Concise Chinese markdown report (dynamic seed split label)
    seeds_used = sorted(int(s) for s in main_df["seed"].unique())
    uses_reserved_test = any(0 <= s <= 29 for s in seeds_used)
    seed_label = f"{len(seeds_used)} 正式测试种子 {seeds_used[0]}–{seeds_used[-1]}" if uses_reserved_test else f"{len(seeds_used)} 开发种子 {seeds_used[0]}–{seeds_used[-1]}"
    lines = [
        f"# 第三优先：三域因果闭环 × 动态多跳水声拓扑联合评估（{seed_label}）",
        "",
        f"- 原 19 工况矩阵（`none` + 6 类故障 × 3 档强度）× {seed_label}，总计 {len(main_df)} 条方法-回合记录",
        f"- 全部新增回合水声预算合规：`{bool(main_df['acoustic_budget_ok'].all())}`；RF 预算合规：`{bool(main_df['rf_budget_ok'].all())}`；RF 因果合规：`{bool(main_df['rf_causality_ok'].all())}`；空中运动约束合规：`{bool(main_df['aerial_motion_constraints_ok'].all())}`；最大 USV 航程：`{float(main_df['usv_distance'].max()):.2f} m`",
        "",
        f"## 1. 全 19 工况总体表现（{seed_label}，Active UAV 协议对齐）",
        "",
        "| 方法 | 任务分数↑ | 中等成功率↑ | 故障期分数↑ | 在线连通率↑ | 在线 AoI↓ (s) | 切换频率↓ (次/分) | 投递率↑ | UAV 能耗 (J) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in overall_df.iterrows():
        lines.append(
            f"| `{r['topo_method']}` | {r['formation_score']:.4f} | {r['capture_success_medium']*100:.1f}% | "
            f"{r['during_fault_score_mean']:.4f} | {r['connectivity_ratio_mean']*100:.2f}% | "
            f"{r['aoi_online_mean']:.3f} | {r['switches_per_minute']:.2f} | {r['delivery_ratio']*100:.2f}% | "
            f"{r['uav_energy']:.0f} |"
        )
    lines.append("")
    lines.append(f"## 2. 分故障族任务分数（{seed_label}）")
    lines.append("")
    piv_sc = fam_df.pivot(index="fault_family", columns="topo_method", values="formation_score").reindex(
        index=("none",) + FAMILIES, columns=list(ALL_METHODS)
    )
    lines.append("| 故障族 | " + " | ".join(f"`{m}`" for m in ALL_METHODS) + " |")
    lines.append("|---|" + "---:|" * len(ALL_METHODS))
    for fam, r in piv_sc.iterrows():
        lines.append(f"| `{fam}` | " + " | ".join(f"{r[m]:.4f}" for m in ALL_METHODS) + " |")
    lines.append("")

    if not nonstat_sum.empty:
        lines.append(f"## 3. 非平稳环境漂移 × 多跳水声故障复合压力测试（{seed_label}）")
        lines.append("")
        lines.append("| 方法 | 任务分数↑ | 中等成功率↑ | 故障期分数↑ | 在线连通率↑ | 在线 AoI↓ (s) | 切换频率↓ (次/分) | 投递率↑ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in nonstat_sum.iterrows():
            lines.append(
                f"| `{r['topo_method']}` | {r['formation_score']:.4f} | {r['capture_success_medium']*100:.1f}% | "
                f"{r['during_fault_score_mean']:.4f} | {r['connectivity_ratio_mean']*100:.2f}% | "
                f"{r['aoi_online_mean']:.3f} | {r['switches_per_minute']:.2f} | {r['delivery_ratio']*100:.2f}% |"
            )
        lines.append("")

    (out_dir / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "wall_seconds": round(wall_sec, 1),
        "main19_rows": int(len(main_df)),
        "nonstat_rows": int(len(nonstat_df)),
        "all_acoustic_budget_ok": bool(main_df["acoustic_budget_ok"].all() and nonstat_df["acoustic_budget_ok"].all()),
        "all_rf_budget_ok": bool(main_df["rf_budget_ok"].all() and nonstat_df["rf_budget_ok"].all()),
        "all_rf_causality_ok": bool(main_df["rf_causality_ok"].all() and nonstat_df["rf_causality_ok"].all()),
        "all_air_motion_ok": bool(
            main_df["aerial_motion_constraints_ok"].all() and nonstat_df["aerial_motion_constraints_ok"].all()
        ),
        "max_usv_distance": float(max(main_df["usv_distance"].max(), nonstat_df["usv_distance"].max())),
        "overall": overall_df.to_dict("records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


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


MAIN_KEY_COLUMNS = ("topo_method", "fault_family", "level", "seed")
NONSTAT_KEY_COLUMNS = ("topo_method", "scenario", "fault_family", "level", "seed")


def _matrix_matches(df, columns, expected_keys, device):
    actual = set(df[list(columns)].itertuples(index=False, name=None))
    return len(df) == len(expected_keys) and actual == expected_keys and set(df["device"]) == {device}


def _shard_valid(path, columns, expected_keys, expected_meta):
    if not path.is_file() or not shard_metadata_matches(path, expected_meta):
        return False
    try:
        df = pd.read_csv(path, usecols=[*columns, "device"])
    except (ValueError, OSError):
        return False
    return _matrix_matches(df, columns, expected_keys, expected_meta["device"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", default=["1000-1009"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--allow-test-seeds", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--write-freeze-manifest", type=Path)
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    if any(s < 0 for s in seeds):
        parser.error("seeds must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    cfg = SimConfig() if args.max_steps is None else SimConfig(max_steps=args.max_steps)
    if args.write_freeze_manifest is not None:
        write_freeze_manifest(
            ROOT, args.write_freeze_manifest, device_name=args.device, precision=args.precision,
            config=cfg, extra_checkpoints=PPO_CKPTS,
        )
        print(f"Wrote freeze manifest to {args.write_freeze_manifest.resolve()}", flush=True)
        return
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
            extra_checkpoints=PPO_CKPTS,
        )

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    t0 = time.perf_counter()
    out_dir = args.output.resolve()
    shard_dir = out_dir / "_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    before = frozen_checkpoints(ROOT, ("td3_4auv.pt",))
    ppo_before = {path: sha256(path) for path in PPO_CKPTS}
    metadata = runtime_metadata(ROOT, resolve_device(args.device))
    execution = {key: metadata[key] for key in ("python", "executable", "platform", "versions", "cuda", "gpu")}

    main_parts: List[pd.DataFrame] = []
    main_keys: set[tuple] = set()
    nonstat_keys: set[tuple] = set()
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(args.precision,),
    ) as ex:
        # Part 1: Main 19-condition topology benchmark
        for m_key in ALL_METHODS:
            jobs = [(fam, lvl, sd) for (fam, lvl) in MAIN_CONDITIONS for sd in seeds]
            expected_keys = {(m_key, fam, lvl, sd) for fam, lvl, sd in jobs}
            main_keys.update(expected_keys)
            shard_meta = build_shard_metadata(
                ROOT,
                device_name=args.device,
                precision=args.precision,
                config=cfg,
                extra_checkpoints=PPO_CKPTS,
                scope={"suite": "main19", "method": m_key, "jobs": jobs, "runtime": execution},
            )
            shard_path = shard_dir / f"main19__{m_key}.csv"
            if _shard_valid(shard_path, MAIN_KEY_COLUMNS, expected_keys, shard_meta):
                sub_df = pd.read_csv(shard_path)
                print(f"  [reuse verified] {shard_path.name} ({len(sub_df)} rows)", flush=True)
            else:
                n_chunks = max(args.workers * 3, 18)
                chunks = [jobs[i::n_chunks] for i in range(n_chunks) if jobs[i::n_chunks]]
                batch_args = [(m_key, ch, args.device, args.max_steps) for ch in chunks]
                rows: List[Dict[str, Any]] = []
                mt0 = time.perf_counter()
                for res in ex.map(_run_main_batch, batch_args):
                    rows.extend(res)
                sub_df = pd.DataFrame(rows)
                sub_df.to_csv(shard_path, index=False)
                write_shard_metadata(shard_path, shard_meta)
                print(
                    f"  [done] main19/{m_key}: {len(sub_df)} eps in {time.perf_counter() - mt0:.1f}s "
                    f"| score={sub_df['formation_score'].mean():.4f} med={sub_df['capture_success_medium'].mean()*100:.1f}% "
                    f"aoi={sub_df['aoi_online_mean'].mean():.3f}s sw={sub_df['switches_per_minute'].mean():.2f}/min",
                    flush=True,
                )
            main_parts.append(sub_df)

        # Part 2: Non-stationary OOD + multi-hop fault compound stress suite
        ns_parts: List[pd.DataFrame] = []
        for m_key in NONSTAT_METHODS:
            jobs = [(sc, fam, lvl, sd) for (sc, fam, lvl) in NONSTAT_STRESS for sd in seeds]
            expected_keys = {(m_key, sc, fam, lvl, sd) for sc, fam, lvl, sd in jobs}
            nonstat_keys.update(expected_keys)
            shard_meta = build_shard_metadata(
                ROOT,
                device_name=args.device,
                precision=args.precision,
                config=cfg,
                extra_checkpoints=PPO_CKPTS,
                scope={"suite": "nonstat", "method": m_key, "jobs": jobs, "runtime": execution},
            )
            shard_path = shard_dir / f"nonstat__{m_key}.csv"
            if _shard_valid(shard_path, NONSTAT_KEY_COLUMNS, expected_keys, shard_meta):
                sub_df = pd.read_csv(shard_path)
                print(f"  [reuse verified] {shard_path.name} ({len(sub_df)} rows)", flush=True)
            else:
                n_chunks = max(args.workers * 2, 12)
                chunks = [jobs[i::n_chunks] for i in range(n_chunks) if jobs[i::n_chunks]]
                batch_args = [(m_key, ch, args.device, args.max_steps) for ch in chunks]
                rows = []
                mt0 = time.perf_counter()
                for res in ex.map(_run_nonstat_batch, batch_args):
                    rows.extend(res)
                sub_df = pd.DataFrame(rows)
                sub_df.to_csv(shard_path, index=False)
                write_shard_metadata(shard_path, shard_meta)
                print(
                    f"  [done] nonstat/{m_key}: {len(sub_df)} eps in {time.perf_counter() - mt0:.1f}s "
                    f"| score={sub_df['formation_score'].mean():.4f} med={sub_df['capture_success_medium'].mean()*100:.1f}% "
                    f"aoi={sub_df['aoi_online_mean'].mean():.3f}s sw={sub_df['switches_per_minute'].mean():.2f}/min",
                    flush=True,
                )
            ns_parts.append(sub_df)

    after = frozen_checkpoints(ROOT, ("td3_4auv.pt",))
    if after != before or {path: sha256(path) for path in PPO_CKPTS} != ppo_before:
        raise RuntimeError("Frozen checkpoint hashes changed!")

    main_df = pd.concat(main_parts, ignore_index=True)
    nonstat_df = pd.concat(ns_parts, ignore_index=True)
    if not _matrix_matches(main_df, MAIN_KEY_COLUMNS, main_keys, args.device):
        raise RuntimeError("Incomplete, duplicate, or mismatched main19 rows")
    if not _matrix_matches(nonstat_df, NONSTAT_KEY_COLUMNS, nonstat_keys, args.device):
        raise RuntimeError("Incomplete, duplicate, or mismatched nonstationary rows")
    main_df.to_csv(out_dir / "metrics_main19.csv", index=False)
    nonstat_df.to_csv(out_dir / "metrics_nonstationary.csv", index=False)

    summary = _build_reports(main_df, nonstat_df, out_dir, wall_sec=time.perf_counter() - t0)
    print("\n" + (out_dir / "report_zh.md").read_text(encoding="utf-8"), flush=True)
    print("Saved all Priority 3 results to", out_dir, flush=True)


if __name__ == "__main__":
    main()
