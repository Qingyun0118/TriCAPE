"""Step-2 causal tri-domain closed-loop experiment runner (development seeds)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Sequence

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
from campe.legacy_aerial import LegacyAerialConfig
from campe.oracle_diagnosis import ALL_DIAG_SCENARIOS
from campe.runtime import (
    create_run_directory,
    frozen_checkpoints,
    resolve_device,
    runtime_metadata,
    write_json,
)
from campe.tridomain_loop import (
    TRI_METHOD_ORDER,
    build_triloop_report,
    run_triloop_episode,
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


def _partition(items: Sequence[int], count: int) -> List[List[int]]:
    count = max(1, min(count, len(items)))
    return [list(items[index::count]) for index in range(count)]


def _run_worker(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    device = resolve_device(args.device)
    cfg = SimConfig() if args.max_steps is None else replace(SimConfig(), max_steps=args.max_steps)
    aerial_cfg = replace(LegacyAerialConfig(), fault=args.air_fault)
    seeds = _parse_seeds(args.seeds)
    scenarios = list(dict.fromkeys(args.scenarios))
    methods = list(dict.fromkeys(args.methods))
    shard_out = Path(args.worker_output).resolve()
    shard_out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(seeds) * len(scenarios) * len(methods)
    done = 0
    started = time.perf_counter()
    for seed in seeds:
        for scenario in scenarios:
            for method_key in methods:
                row = run_triloop_episode(
                    root=root,
                    cfg=cfg,
                    method_key=method_key,
                    scenario=scenario,
                    seed=seed,
                    device=str(device),
                    aerial_config=aerial_cfg,
                )
                rows.append(row)
                done += 1
                if done % 20 == 0 or done == total:
                    elapsed = time.perf_counter() - started
                    print(
                        f"[worker] {done}/{total} episodes ({elapsed:.1f}s, {elapsed / done:.2f}s/ep) "
                        f"last={scenario}/{method_key}/seed{seed} score={row['formation_score']:.3f}",
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(shard_out, index=False)


def _expected_keys(
    seeds: Sequence[int], scenarios: Sequence[str], methods: Sequence[str]
) -> set[tuple[int, str, str]]:
    return {(int(s), str(sc), str(m)) for s in seeds for sc in scenarios for m in methods}


def _shard_matches(
    shard_csv: Path,
    seeds: Sequence[int],
    scenarios: Sequence[str],
    methods: Sequence[str],
    expected_meta: dict,
) -> bool:
    if not shard_csv.is_file() or not shard_metadata_matches(shard_csv, expected_meta):
        return False
    try:
        sdf = pd.read_csv(shard_csv, usecols=["seed", "scenario", "tri_method", "device"])
    except Exception:
        return False
    if set(sdf["device"].astype(str).unique()) != {str(expected_meta["device"])}:
        return False
    expected = _expected_keys(seeds, scenarios, methods)
    if len(sdf) != len(expected):
        return False
    actual = {(int(r.seed), str(r.scenario), str(r.tri_method)) for r in sdf[["seed", "scenario", "tri_method"]].itertuples(index=False)}
    return actual == expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", default=["1000-1009"])
    parser.add_argument("--scenarios", nargs="+", choices=ALL_DIAG_SCENARIOS, default=list(ALL_DIAG_SCENARIOS))
    parser.add_argument("--methods", nargs="+", choices=TRI_METHOD_ORDER, default=list(TRI_METHOD_ORDER))
    parser.add_argument("--air-fault", choices=("normal", "visual_occlusion", "rf_blackout"), default="normal")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--oracle-ref", type=Path, default=Path("results/oracle_diagnosis/dev20_20261119/paired_differences.csv"))
    parser.add_argument("--allow-test-seeds", action="store_true", help="Explicitly allow formal evaluation on reserved test seeds 0-29")
    parser.add_argument("--freeze-manifest", type=Path, help="Frozen source/checkpoint hash manifest required when running reserved test seeds 0-29")
    parser.add_argument("--write-freeze-manifest", type=Path, help="Write current source & checkpoint hash manifest and exit")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.report_only and args.worker_output is not None:
        parser.error("--report-only cannot be combined with --worker-output")

    root = args.root.resolve()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    cfg = SimConfig() if args.max_steps is None else replace(SimConfig(), max_steps=args.max_steps)
    aerial_cfg = replace(LegacyAerialConfig(), fault=args.air_fault)
    scenarios = list(dict.fromkeys(args.scenarios))
    methods = list(dict.fromkeys(args.methods))
    protocol = {"aerial_config": asdict(aerial_cfg), "scenarios": sorted(scenarios), "methods": sorted(methods)}
    if args.write_freeze_manifest is not None:
        resolve_device(args.device)
        write_freeze_manifest(
            root,
            args.write_freeze_manifest,
            device_name=args.device,
            precision=args.precision,
            config=cfg,
            protocol=protocol,
        )
        print(f"Wrote freeze manifest to {args.write_freeze_manifest.resolve()}", flush=True)
        return

    seeds = _parse_seeds(args.seeds)
    if any(s < 0 for s in seeds):
        parser.error("seeds must be nonnegative")
    uses_reserved_test = any(0 <= s <= 29 for s in seeds)
    if uses_reserved_test and not args.allow_test_seeds:
        raise RuntimeError(
            "Seeds 0-29 are reserved test seeds and are forbidden before method freeze. "
            "Use development seeds (e.g., 1000-1019) or pass --allow-test-seeds --freeze-manifest <path> after freezing."
        )
    if uses_reserved_test and not args.report_only:
        if args.freeze_manifest is None:
            raise RuntimeError(
                "Formal evaluation on reserved test seeds 0-29 requires --freeze-manifest <path>."
            )
        verify_freeze_manifest(
            root,
            args.freeze_manifest.resolve(),
            expected_device=args.device,
            expected_precision=args.precision,
            config=cfg,
            protocol=protocol,
        )

    if args.worker_output is not None:
        _run_worker(args)
        return

    output = create_run_directory(root, "triloop", args.output)
    oracle_ref = args.oracle_ref if args.oracle_ref.is_absolute() else root / args.oracle_ref

    if args.report_only:
        metrics_path = output / "metrics.csv"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing {metrics_path}")
        df = pd.read_csv(metrics_path)
        summary = build_triloop_report(df, output, oracle_reference_csv=oracle_ref)
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    device = resolve_device(args.device)
    before = frozen_checkpoints(root, ("td3_4auv.pt",))

    metadata = json.loads(json.dumps({
        "runtime": runtime_metadata(root, device),
        "config": asdict(cfg),
        "aerial_config": asdict(aerial_cfg),
        "seeds": seeds,
        "scenarios": scenarios,
        "methods": methods,
        "precision": args.precision,
    }))
    metadata_path = output / "metadata.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
            raise RuntimeError("Existing metadata mismatch; choose a new --output directory")
    else:
        write_json(metadata_path, metadata)

    shard_dir = output / "_shards"
    log_dir = output / "logs"
    shard_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    started = time.perf_counter()
    shard_groups = _partition(seeds, max(1, args.shards))
    shard_csvs = [shard_dir / f"shard_{i:02d}.csv" for i in range(len(shard_groups))]
    shard_metas = [
        build_shard_metadata(
            root,
            device_name=args.device,
            precision=args.precision,
            config=cfg,
            scope={
                "seeds": shard_seeds,
                "scenarios": scenarios,
                "methods": methods,
                "air_fault": args.air_fault,
                "max_steps": cfg.max_steps,
            },
        )
        for shard_seeds in shard_groups
    ]

    if len(shard_groups) == 1 or args.max_parallel <= 1:
        for i, (shard_seeds, shard_csv, shard_meta) in enumerate(zip(shard_groups, shard_csvs, shard_metas)):
            if _shard_matches(shard_csv, shard_seeds, scenarios, methods, shard_meta):
                print(f"[shard {i}] reusing verified {shard_csv.name}", flush=True)
                continue
            worker_args = argparse.Namespace(
                root=root,
                seeds=[str(s) for s in shard_seeds],
                scenarios=scenarios,
                methods=methods,
                air_fault=args.air_fault,
                device=args.device,
                precision=args.precision,
                max_steps=args.max_steps,
                worker_output=shard_csv,
            )
            _run_worker(worker_args)
            write_shard_metadata(shard_csv, shard_meta)
    else:
        child_env = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            child_env.setdefault(name, "1")
        pending = [
            (i, shard_seeds, shard_csv, shard_meta)
            for i, (shard_seeds, shard_csv, shard_meta) in enumerate(zip(shard_groups, shard_csvs, shard_metas))
            if not _shard_matches(shard_csv, shard_seeds, scenarios, methods, shard_meta)
        ]
        active = {}
        try:
            while pending or active:
                while pending and len(active) < args.max_parallel:
                    i, shard_seeds, shard_csv, shard_meta = pending.pop(0)
                    log_file = (log_dir / f"shard_{i:02d}.log").open("w", encoding="utf-8")
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--root", str(root),
                        "--device", args.device,
                        "--precision", args.precision,
                        "--air-fault", args.air_fault,
                        "--seeds", *[str(s) for s in shard_seeds],
                        "--scenarios", *scenarios,
                        "--methods", *methods,
                        "--worker-output", str(shard_csv),
                    ]
                    if args.allow_test_seeds:
                        cmd.append("--allow-test-seeds")
                    if args.freeze_manifest is not None:
                        cmd.extend(["--freeze-manifest", str(args.freeze_manifest.resolve())])
                    if args.max_steps is not None:
                        cmd.extend(["--max-steps", str(args.max_steps)])
                    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, env=child_env)
                    active[i] = (proc, log_file, shard_seeds, shard_csv, shard_meta)
                    print(f"[shard:start] {i} seeds={shard_seeds}", flush=True)
                finished = []
                for i, (proc, log_file, shard_seeds, shard_csv, shard_meta) in active.items():
                    code = proc.poll()
                    if code is None:
                        continue
                    log_file.close()
                    if code != 0:
                        raise RuntimeError(f"Shard {i} failed (exit {code}); inspect {log_dir / f'shard_{i:02d}.log'}")
                    write_shard_metadata(shard_csv, shard_meta)
                    finished.append(i)
                    print(f"[shard:done] {i} seeds={shard_seeds}", flush=True)
                for i in finished:
                    active.pop(i)
                if active and not finished:
                    time.sleep(1.0)
        finally:
            for proc, log_file, *_ in active.values():
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                if not log_file.closed:
                    log_file.close()

    df = pd.concat([pd.read_csv(p) for p in shard_csvs], ignore_index=True)
    expected = _expected_keys(seeds, scenarios, methods)
    if len(df) != len(expected):
        raise RuntimeError(f"Row count mismatch: got {len(df)}, expected {len(expected)}")
    actual_keys = {(int(r.seed), str(r.scenario), str(r.tri_method)) for r in df[["seed", "scenario", "tri_method"]].itertuples(index=False)}
    if actual_keys != expected:
        missing = len(expected - actual_keys)
        extra = len(actual_keys - expected)
        raise RuntimeError(f"Shard merge key mismatch: missing={missing}, extra={extra}, duplicates={len(df) - len(actual_keys)}")
    if set(df["device"].astype(str).unique()) != {args.device}:
        raise RuntimeError(f"Device mismatch on merge: got {df['device'].unique().tolist()}, expected [{args.device!r}]")
    df.to_csv(output / "metrics.csv", index=False)

    after = frozen_checkpoints(root, ("td3_4auv.pt",))
    if after != before:
        raise RuntimeError("Frozen checkpoint hashes changed during run!")

    summary = build_triloop_report(df, output, oracle_reference_csv=oracle_ref)
    summary["wall_seconds_total"] = round(time.perf_counter() - started, 2)
    summary["checkpoint_hashes_unchanged"] = True
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
