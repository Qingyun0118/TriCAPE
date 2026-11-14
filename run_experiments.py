"""Run original-paper experiments in deterministic seed shards."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
import torch

from campe.experiment import aggregate
from campe.runtime import create_run_directory, frozen_checkpoints, resolve_device, runtime_metadata, write_json
from run_stage import RUNNERS


STAGES = tuple(RUNNERS)
GROUPS = {
    "domain_shift": ["scenario", "method"], "adaptation": ["scenario", "method"],
    "safety_ablation": ["ablation"], "control_plane": ["planner"],
    "robustness": ["scenario", "method"], "sensitivity": ["sensitivity_parameter", "sensitivity_value"],
}


def _partition(seeds, count):
    count = max(1, min(count, len(seeds)))
    return [seeds[index::count] for index in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=list(STAGES))
    parser.add_argument("--shards-per-stage", type=int, default=4)
    parser.add_argument("--max-parallel", type=int, default=8)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    if min(args.shards_per_stage, args.max_parallel) < 1 or args.seed_offset < 0:
        parser.error("parallelism must be positive and seed-offset nonnegative")
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    before = frozen_checkpoints(root)
    output = create_run_directory(root, "experiments", args.output)
    if any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}; choose a new --output")
    shard_base, log_dir = output / "_shards", output / "logs"
    shard_base.mkdir()
    log_dir.mkdir()
    main_count, sensitivity_count = (3, 2) if args.mode == "quick" else (10, 5)
    main_seeds = list(range(args.seed_offset, args.seed_offset + main_count))
    sensitivity_seeds = list(range(args.seed_offset, args.seed_offset + sensitivity_count))
    jobs = []
    for stage in dict.fromkeys(args.stages):
        seeds = sensitivity_seeds if stage == "sensitivity" else main_seeds
        for index, shard_seeds in enumerate(_partition(seeds, args.shards_per_stage)):
            jobs.append({"stage": stage, "index": index, "seeds": shard_seeds,
                         "output": shard_base / f"{stage}_{index}"})
    pending, active = jobs.copy(), {}
    started = time.time()
    child_env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        child_env.setdefault(name, "1")
    try:
        while pending or active:
            while pending and len(active) < args.max_parallel:
                job = pending.pop(0)
                log = (log_dir / f"{job['stage']}_shard{job['index']}.log").open("w", encoding="utf-8")
                command = [sys.executable, str(root / "run_stage.py"), "--root", str(root),
                           "--output", str(job["output"]), "--stage", job["stage"],
                           "--seeds", *map(str, job["seeds"]), "--device", args.device]
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True, env=child_env)
                active[(job["stage"], job["index"])] = (process, log, job)
                print(f"[shard:start] {job['stage']}/{job['index']} seeds={job['seeds']}", flush=True)
            finished = []
            for key, (process, log, job) in active.items():
                code = process.poll()
                if code is None:
                    continue
                log.close()
                if code != 0:
                    raise RuntimeError(f"Shard {key} failed; see {log_dir}")
                timing = json.loads((job["output"] / "results" / f"{job['stage']}_timing.json").read_text())
                job["seconds"], job["rows"] = timing["seconds"], timing["rows"]
                finished.append(key)
                print(f"[shard:done] {key[0]}/{key[1]} rows={job['rows']}", flush=True)
            for key in finished:
                active.pop(key)
            if active and not finished:
                time.sleep(1.0)
    finally:
        for process, log, _ in active.values():
            if process.poll() is None:
                process.terminate()
                process.wait()
            if not log.closed:
                log.close()
    seconds, compute_seconds = {}, {}
    for stage in dict.fromkeys(args.stages):
        stage_jobs = [job for job in jobs if job["stage"] == stage]
        raw = pd.concat([pd.read_csv(job["output"] / "results" / f"{stage}_raw.csv") for job in stage_jobs], ignore_index=True)
        seeds = sensitivity_seeds if stage == "sensitivity" else main_seeds
        if set(raw.seed) != set(seeds):
            raise RuntimeError(f"{stage}: merged seed set differs")
        raw.to_csv(output / f"{stage}_raw.csv", index=False)
        aggregate(raw, GROUPS[stage]).to_csv(output / f"{stage}_summary.csv", index=False)
        seconds[stage] = max(job["seconds"] for job in stage_jobs)
        compute_seconds[stage] = sum(job["seconds"] for job in stage_jobs)
    if frozen_checkpoints(root) != before:
        raise RuntimeError("Frozen checkpoint hashes changed during the experiment")
    write_json(output / "metadata.json", {
        "status": "complete", "mode": args.mode, "stages": list(dict.fromkeys(args.stages)),
        "main_seeds": main_seeds, "sensitivity_seeds": sensitivity_seeds,
        "started_unix": started, "finished_unix": time.time(),
        "stage_seconds": seconds, "stage_compute_seconds": compute_seconds,
        "parallel_workers": args.max_parallel, "shards_per_stage": args.shards_per_stage,
        "runtime": runtime_metadata(root, device), "checkpoint_hashes_unchanged": True,
    })
    print(json.dumps({"status": "complete", "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
