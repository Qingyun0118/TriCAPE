"""Run one original-paper experiment family using existing frozen weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from campe.config import SimConfig
from campe.experiment import (run_adaptation, run_control_plane, run_domain_shift,
                              run_robustness, run_safety_ablation, run_sensitivity)
from campe.runtime import create_run_directory, frozen_checkpoints, resolve_device, runtime_metadata, write_json


RUNNERS = {
    "domain_shift": run_domain_shift, "adaptation": run_adaptation,
    "safety_ablation": run_safety_ablation, "control_plane": run_control_plane,
    "robustness": run_robustness, "sensitivity": run_sensitivity,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=RUNNERS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct nonnegative integers")
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    before = frozen_checkpoints(root)
    output = create_run_directory(root, "stage", args.output)
    if any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}; choose a new --output")
    # The released family functions resolve both weights and output relative to
    # their supplied root. This local read-only weight link keeps those calls intact.
    (output / "checkpoints").symlink_to(root / "checkpoints", target_is_directory=True)
    (output / "results").mkdir()
    started = time.time()
    timer = time.perf_counter()
    frame = RUNNERS[args.stage](output, SimConfig(), args.seeds)
    after = frozen_checkpoints(root)
    if after != before:
        raise RuntimeError("Frozen checkpoint hashes changed during the experiment")
    record = {
        "stage": args.stage, "seeds": args.seeds, "rows": len(frame),
        "seconds": time.perf_counter() - timer, "started_unix": started,
        "finished_unix": time.time(), "runtime": runtime_metadata(root, device),
        "checkpoint_hashes_unchanged": True,
    }
    write_json(output / "results" / f"{args.stage}_timing.json", record)
    write_json(output / "metadata.json", record)
    print(f"[stage:done] {args.stage}: rows={len(frame)} output={output}", flush=True)


if __name__ == "__main__":
    main()
