"""Shared runtime metadata and output paths for frozen-checkpoint experiments."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

from .config import SimConfig


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_value,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_device(name: str = "cuda") -> torch.device:
    if name not in {"cuda", "cpu"}:
        raise ValueError("device must be cuda or cpu")
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; run in the GPU-accessible host rlenv environment or explicitly use --device cpu for debugging")
        probe = torch.arange(8, device=device)
        if int((probe * probe).sum().item()) != 140:
            raise RuntimeError("CUDA tensor verification failed")
    return device


def frozen_checkpoints(root: Path, required: tuple[str, ...] | None = None) -> dict[str, str]:
    """Read existing weights; experiment entry points never create or train them."""
    root = Path(root).resolve()
    names = required or ("td3_2auv.pt", "td3_3auv.pt", "td3_4auv.pt", "td3_6auv.pt", "sac_4auv.pt")
    hashes = {}
    for name in names:
        path = root / "checkpoints" / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint: {path}; restore the existing Git LFS weights before running")
        hashes[str(path.relative_to(root))] = sha256(path)
    return hashes


def create_run_directory(root: Path, suite: str, output: Path | None = None) -> Path:
    root = Path(root).resolve()
    base = (root / "results").resolve()
    if output is None:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        directory = base / suite / stamp
    else:
        output = Path(output)
        directory = output if output.is_absolute() else root / output
        directory = directory.resolve()
    if directory == base or not directory.is_relative_to(base):
        raise ValueError(f"Output must be a run directory below {base}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def runtime_metadata(root: Path, device: torch.device) -> dict[str, Any]:
    root = Path(root).resolve()
    device = torch.device(device)
    sources = sorted((root / "campe").glob("*.py")) + sorted(root.glob("run_*.py"))
    weights = {str(path.relative_to(root)): sha256(path) for path in sorted((root / "checkpoints").glob("*.pt"))}
    return {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "matplotlib", "torch")},
        "device": str(device), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "source_hashes": {str(path.relative_to(root)): sha256(path) for path in sources},
        "checkpoint_hashes": weights,
        "checkpoint_sha256": weights.get("checkpoints/td3_4auv.pt"),
        "sim_config": asdict(SimConfig()), "torch_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
