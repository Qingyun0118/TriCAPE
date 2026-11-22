"""Step-1 per-channel Oracle headroom diagnosis runner (development seeds)."""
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
    write_shard_metadata,
)
from campe.oracle_diagnosis import (
    ALL_DIAG_SCENARIOS,
    CHANNEL_ORDER,
    build_diagnosis_report,
    run_oracle_episode,
)
from campe.runtime import (
    create_run_directory,
    frozen_checkpoints,
    resolve_device,
    runtime_metadata,
    write_json,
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
    seeds = _parse_seeds(args.seeds)
    scenarios = list(dict.fromkeys(args.scenarios))
    channels = list(dict.fromkeys(args.channels))
    shard_out = Path(args.worker_output).resolve()
    shard_out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(seeds) * len(scenarios) * len(channels)
    done = 0
    started = time.perf_counter()
    for seed in seeds:
        for scenario in scenarios:
            for channel in channels:
                row = run_oracle_episode(
                    root=root,
                    cfg=cfg,
                    channel=channel,
                    scenario=scenario,
                    seed=seed,
                    device=str(device),
                )
                rows.append(row)
                done += 1
                if done % 20 == 0 or done == total:
                    elapsed = time.perf_counter() - started
                    print(
                        f"[worker] {done}/{total} episodes ({elapsed:.1f}s, {elapsed / done:.2f}s/ep) "
                        f"last={scenario}/{channel}/seed{seed} score={row['formation_score']:.3f}",
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(shard_out, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", default=["1000-1019"])
    parser.add_argument("--scenarios", nargs="+", choices=ALL_DIAG_SCENARIOS, default=list(ALL_DIAG_SCENARIOS))
    parser.add_argument("--channels", nargs="+", choices=CHANNEL_ORDER, default=list(CHANNEL_ORDER))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.report_only and args.worker_output is not None:
        parser.error("--report-only cannot be combined with --worker-output")

    seeds = _parse_seeds(args.seeds)
    if any(0 <= s <= 29 for s in seeds):
        raise RuntimeError(
            "Seeds 0-29 are reserved test seeds and are forbidden during Step-1 Oracle diagnosis. "
            "Use development seeds (e.g., 1000-1019)."
        )
    if any(s < 0 for s in seeds):
        parser.error("seeds must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")

    if args.worker_output is not None:
        _run_worker(args)
        return

    root = args.root.resolve()
    output = create_run_directory(root, "oracle_diagnosis", args.output)

    if args.report_only:
        metrics_path = output / "metrics.csv"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing {metrics_path}")
        df = pd.read_csv(metrics_path)
        summary = build_diagnosis_report(df, output)
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    device = resolve_device(args.device)
    before = frozen_checkpoints(root, ("td3_4auv.pt",))
    cfg = SimConfig() if args.max_steps is None else replace(SimConfig(), max_steps=args.max_steps)
    scenarios = list(dict.fromkeys(args.scenarios))
    channels = list(dict.fromkeys(args.channels))

    metadata = json.loads(json.dumps({
        "runtime": runtime_metadata(root, device),
        "config": asdict(cfg),
        "seeds": seeds,
        "scenarios": scenarios,
        "channels": channels,
        "precision": args.precision,
    }))
    metadata_path = output / "metadata.json"
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != metadata:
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
            scope={
                "seeds": shard_seeds,
                "scenarios": scenarios,
                "channels": channels,
                "max_steps": cfg.max_steps,
            },
        )
        for shard_seeds in shard_groups
    ]

    def _oracle_shard_valid(csv_p: Path, s_seeds: Sequence[int], s_meta: dict) -> bool:
        if not csv_p.is_file() or not shard_metadata_matches(csv_p, s_meta):
            return False
        try:
            sdf = pd.read_csv(csv_p, usecols=["seed", "scenario", "channel"])
        except Exception:
            return False
        expected_k = {(int(s), str(sc), str(ch)) for s in s_seeds for sc in scenarios for ch in channels}
        actual_k = {(int(r.seed), str(r.scenario), str(r.channel)) for r in sdf.itertuples(index=False)}
        return len(sdf) == len(expected_k) and actual_k == expected_k

    if len(shard_groups) == 1 or args.max_parallel <= 1:
        for i, (shard_seeds, shard_csv, shard_meta) in enumerate(zip(shard_groups, shard_csvs, shard_metas)):
            if _oracle_shard_valid(shard_csv, shard_seeds, shard_meta):
                print(f"[shard {i}] reusing verified {shard_csv.name}", flush=True)
                continue
            worker_args = argparse.Namespace(
                root=root,
                seeds=[str(s) for s in shard_seeds],
                scenarios=scenarios,
                channels=channels,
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
            if not _oracle_shard_valid(shard_csv, shard_seeds, shard_meta)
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
                        "--seeds", *[str(s) for s in shard_seeds],
                        "--scenarios", *scenarios,
                        "--channels", *channels,
                        "--worker-output", str(shard_csv),
                    ]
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
    expected_rows = len(seeds) * len(scenarios) * len(channels)
    if len(df) != expected_rows:
        raise RuntimeError(f"Row count mismatch: got {len(df)}, expected {expected_rows}")
    df.to_csv(output / "metrics.csv", index=False)

    after = frozen_checkpoints(root, ("td3_4auv.pt",))
    if after != before:
        raise RuntimeError("Frozen checkpoint hashes changed during diagnosis!")

    summary = build_diagnosis_report(df, output)
    summary["wall_seconds_total"] = round(time.perf_counter() - started, 2)
    summary["checkpoint_hashes_unchanged"] = True
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
