"""Formal evaluation of Tri-Domain Communication-Mobility-Perception Co-Optimization (Experiment 6).

Runs EVERY (label, scenario, seed) freshly on a uniform device using spawn workers
with verified shard metadata and strict freeze-manifest enforcement.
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

import pandas as pd
import torch

from campe.config import SimConfig
from campe.experiment_guard import (
    build_shard_metadata,
    shard_metadata_matches,
    verify_freeze_manifest,
    write_shard_metadata,
)
from campe.oracle_diagnosis import OOD_DIAG_SCENARIOS, paired_t_summary
from campe.runtime import frozen_checkpoints, resolve_device
from campe.tridomain_loop import run_triloop_episode

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/triloop/control_plane_clean"

CONTROL_PLANE_SCENARIOS: Tuple[str, ...] = (
    "mobile_shadow",
    "relay_intercept",
    "adversarial_mix",
    "blackout_chase",
    "direction_switch",
)

CP_CONFIGS: Tuple[Tuple[str, str, str], ...] = (
    ("baseline_fixed", "baseline", "fixed"),
    ("baseline_fim", "baseline", "fim_mobility"),
    ("baseline_mpc", "baseline", "full_mpc"),
    ("baseline_causal", "baseline_causal", "full_mpc"),
    ("uav_active_state", "uav_active_state", "full_mpc"),
    ("uav_full_follow", "uav_full_follow", "full_mpc"),
    ("uav_full_track", "uav_full_track", "full_mpc"),
    ("uav_full_closed_loop", "uav_full_closed_loop", "full_mpc"),
    ("uav_tridomain_coopt", "uav_tridomain_coopt", "full_mpc"),
)
CP_LABELS: Tuple[str, ...] = tuple(item[0] for item in CP_CONFIGS)
OOD_LABELS: Tuple[str, ...] = (
    "baseline_mpc",
    "baseline_causal",
    "uav_active_state",
    "uav_full_follow",
    "uav_full_track",
    "uav_full_closed_loop",
    "uav_tridomain_coopt",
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


def _worker_init(precision: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(precision)


def _run_job_batch(args_tuple: Tuple[List[Tuple[str, str, str, str, int]], str, int | None]) -> List[Dict[str, Any]]:
    jobs, device_name, max_steps = args_tuple
    device = resolve_device(device_name)
    cfg = SimConfig() if max_steps is None else SimConfig(max_steps=max_steps)
    out: List[Dict[str, Any]] = []
    for label, method_key, planner, sc, seed in jobs:
        r = run_triloop_episode(
            ROOT,
            cfg,
            method_key=method_key,
            scenario=sc,
            seed=seed,
            planner=planner,
            device=str(device),
        )
        r["label"] = label
        out.append(r)
    return out


def _shard_valid(path: Path, expected_keys: set[tuple[str, str, int]], expected_meta: Dict[str, Any]) -> bool:
    if not path.is_file() or not shard_metadata_matches(path, expected_meta):
        return False
    try:
        df = pd.read_csv(path, usecols=["label", "scenario", "seed", "device"])
    except Exception:
        return False
    if set(df["device"].astype(str).unique()) != {str(expected_meta["device"])}:
        return False
    if len(df) != len(expected_keys):
        return False
    actual = {(str(r.label), str(r.scenario), int(r.seed)) for r in df[["label", "scenario", "seed"]].itertuples(index=False)}
    return actual == expected_keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", default=["1000-1009"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-ood10", action="store_true", help="Also evaluate all OOD-10 scenarios freshly")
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

    config_map = {lbl: (m, pl) for lbl, m, pl in CP_CONFIGS}
    all_parts: List[pd.DataFrame] = []
    expected_total: set[tuple[str, str, int]] = set()
    mp_ctx = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(args.precision,),
    ) as ex:
        for label in CP_LABELS:
            method_key, planner = config_map[label]
            sc_list = list(CONTROL_PLANE_SCENARIOS)
            if args.include_ood10 and label in OOD_LABELS:
                for sc in OOD_DIAG_SCENARIOS:
                    if sc not in sc_list:
                        sc_list.append(sc)
            expected_keys = {(label, sc, sd) for sc in sc_list for sd in seeds}
            expected_total |= expected_keys
            shard_meta = build_shard_metadata(
                ROOT,
                device_name=args.device,
                precision=args.precision,
                config=cfg,
                scope={
                    "label": label,
                    "method": method_key,
                    "planner": planner,
                    "scenarios": sc_list,
                    "seeds": seeds,
                    "max_steps": args.max_steps,
                },
            )
            shard_path = shard_dir / f"{label}.csv"
            if _shard_valid(shard_path, expected_keys, shard_meta):
                sub_df = pd.read_csv(shard_path)
                print(f"  [reuse verified] {shard_path.name} ({len(sub_df)} rows)", flush=True)
            else:
                jobs = [(label, method_key, planner, sc, sd) for sc in sc_list for sd in seeds]
                n_chunks = max(args.workers * 2, 8)
                chunks = [jobs[i::n_chunks] for i in range(n_chunks) if jobs[i::n_chunks]]
                new_rows: List[Dict[str, Any]] = []
                mt0 = time.perf_counter()
                for res in ex.map(_run_job_batch, [(ch, args.device, args.max_steps) for ch in chunks]):
                    new_rows.extend(res)
                sub_df = pd.DataFrame(new_rows)
                sub_df.to_csv(shard_path, index=False)
                write_shard_metadata(shard_path, shard_meta)
                print(f"  [done] {label}: {len(sub_df)} eps in {time.perf_counter() - mt0:.1f}s", flush=True)
            all_parts.append(sub_df)

    after = frozen_checkpoints(ROOT, ("td3_4auv.pt",))
    if after != before:
        raise RuntimeError("Frozen checkpoint hashes changed!")

    df = pd.concat(all_parts, ignore_index=True)
    actual_total = {(str(r.label), str(r.scenario), int(r.seed)) for r in df[["label", "scenario", "seed"]].itertuples(index=False)}
    if len(df) != len(expected_total) or actual_total != expected_total:
        raise RuntimeError(f"Key mismatch on merge: rows={len(df)}, unique={len(actual_total)}, expected={len(expected_total)}")
    if set(df["device"].astype(str).unique()) != {args.device}:
        raise RuntimeError(f"Device mismatch: got {df['device'].unique().tolist()}, expected [{args.device!r}]")
    df.to_csv(out_dir / "metrics.csv", index=False)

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
    cp_df = df[df["scenario"].isin(CONTROL_PLANE_SCENARIOS)].copy()
    main_cp = cp_df.groupby("label")[metrics].mean().loc[list(CP_LABELS)].reset_index()
    main_cp.to_csv(out_dir / "main_table_control_plane.csv", index=False)
    per_sc = cp_df.groupby(["scenario", "label"])[metrics].mean().reset_index()
    per_sc.to_csv(out_dir / "per_scenario_control_plane.csv", index=False)

    scopes = [
        ("control_plane_5", cp_df, tuple(l for l in CP_LABELS if l != "uav_tridomain_coopt")),
    ]
    if args.include_ood10:
        ood_df = df[df["scenario"].isin(OOD_DIAG_SCENARIOS) & df["label"].isin(OOD_LABELS)].copy()
        scopes.append(("ood_10", ood_df, tuple(l for l in OOD_LABELS if l != "uav_tridomain_coopt")))

    paired_rows: List[Dict[str, Any]] = []
    for scope_name, sub_df, refs in scopes:
        for ref in refs:
            for m in metrics:
                a = sub_df[sub_df["label"] == "uav_tridomain_coopt"].groupby("seed")[m].mean().sort_index()
                b = sub_df[sub_df["label"] == ref].groupby("seed")[m].mean().sort_index()
                common = a.index.intersection(b.index)
                res = paired_t_summary((a.loc[common] - b.loc[common]).to_numpy())
                paired_rows.append({
                    "scope": scope_name,
                    "comparison": f"uav_tridomain_coopt - {ref}",
                    "metric": m,
                    "coopt_mean": float(a.loc[common].mean()),
                    "ref_mean": float(b.loc[common].mean()),
                    "delta_mean": res["mean"],
                    "delta_ci_low": res["ci_low"],
                    "delta_ci_high": res["ci_high"],
                    "p_value": res["p_value"],
                    "n_seeds": res["n"],
                })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_differences.csv", index=False)

    summary = {
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "device": args.device,
        "precision": args.precision,
        "devices_present": sorted(str(v) for v in df["device"].unique()),
        "all_slot_budgets_ok": bool(df["slot_budget_ok"].all()),
        "max_usv_distance": float(df["usv_distance"].max()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CONTROL PLANE 5 SCENARIOS ===", flush=True)
    print(main_cp.to_string(index=False), flush=True)
    print("\nSaved all results to", out_dir, flush=True)


if __name__ == "__main__":
    main()
