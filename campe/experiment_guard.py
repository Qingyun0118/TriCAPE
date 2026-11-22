"""Shared freeze-manifest and shard-integrity guards for formal evaluation runners."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from .config import SimConfig
from .runtime import sha256, write_json


def lightweight_hashes_and_config(
    root: Path,
    config: SimConfig | None = None,
    extra_checkpoints: Sequence[Path] = (),
) -> dict[str, Any]:
    """Compute source, checkpoint, and SimConfig fingerprints without initializing CUDA."""
    root = Path(root).resolve()
    sources = sorted((root / "campe").glob("*.py")) + sorted(root.glob("run_*.py"))
    ckpts = sorted(set((root / "checkpoints").glob("*.pt")) | {root / p for p in extra_checkpoints})
    return {
        "source_hashes": {str(p.relative_to(root)): sha256(p) for p in sources},
        "checkpoint_hashes": {str(p.relative_to(root)): sha256(p) for p in ckpts},
        "sim_config": asdict(SimConfig() if config is None else config),
    }


def write_freeze_manifest(
    root: Path,
    manifest_path: Path,
    *,
    device_name: str = "cuda",
    precision: str = "high",
    config: SimConfig | None = None,
    extra_checkpoints: Sequence[Path] = (),
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a complete code, checkpoint, config, device, and precision freeze manifest."""
    manifest = {
        **lightweight_hashes_and_config(root, config, extra_checkpoints),
        "device": str(device_name),
        "precision": str(precision),
        "protocol": dict(protocol or {}),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(Path(manifest_path).resolve(), manifest)
    return manifest


def verify_freeze_manifest(
    root: Path,
    manifest_path: Path,
    *,
    expected_device: str,
    expected_precision: str = "high",
    config: SimConfig | None = None,
    extra_checkpoints: Sequence[Path] = (),
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly verify code, checkpoints, SimConfig, device, and precision against a manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        raise RuntimeError(f"Freeze manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    current = lightweight_hashes_and_config(root, config, extra_checkpoints)

    expected_src = manifest.get("source_hashes")
    if not isinstance(expected_src, dict) or not expected_src:
        raise RuntimeError("Invalid --freeze-manifest: missing non-empty source_hashes.")
    if expected_src != current["source_hashes"]:
        raise RuntimeError("Source hashes do not match --freeze-manifest; re-freeze after final code changes.")

    expected_ckpt = manifest.get("checkpoint_hashes")
    if not isinstance(expected_ckpt, dict) or not expected_ckpt:
        raise RuntimeError("Invalid --freeze-manifest: missing non-empty checkpoint_hashes.")
    if expected_ckpt != current["checkpoint_hashes"]:
        raise RuntimeError("Checkpoint hashes do not match --freeze-manifest.")

    expected_cfg = manifest.get("sim_config")
    if not isinstance(expected_cfg, dict) or expected_cfg != current["sim_config"]:
        raise RuntimeError("Effective SimConfig (including --max-steps) does not match --freeze-manifest.")
    if protocol is not None and manifest.get("protocol") != json.loads(json.dumps(protocol)):
        raise RuntimeError("Experiment protocol does not match --freeze-manifest.")

    if manifest.get("device") != str(expected_device):
        raise RuntimeError(
            f"Requested --device {expected_device!r} does not match manifest device {manifest.get('device')!r}."
        )
    if manifest.get("precision") != str(expected_precision):
        raise RuntimeError(
            f"Requested --precision {expected_precision!r} does not match manifest precision {manifest.get('precision')!r}."
        )
    return manifest


def build_shard_metadata(
    root: Path,
    *,
    device_name: str,
    precision: str,
    scope: Mapping[str, Any],
    config: SimConfig | None = None,
    extra_checkpoints: Sequence[Path] = (),
) -> dict[str, Any]:
    """Return a canonical shard fingerprint binding code, weights, device, precision, and scope."""
    fp = lightweight_hashes_and_config(root, config, extra_checkpoints)
    return json.loads(json.dumps({
        **fp,
        "device": str(device_name),
        "precision": str(precision),
        "scope": dict(scope),
    }))


def shard_meta_path(shard_csv: Path) -> Path:
    return Path(shard_csv).with_suffix(".meta.json")


def write_shard_metadata(shard_csv: Path, meta: Mapping[str, Any]) -> None:
    write_json(shard_meta_path(shard_csv), dict(meta))


def shard_metadata_matches(shard_csv: Path, expected_meta: Mapping[str, Any]) -> bool:
    meta_file = shard_meta_path(shard_csv)
    if not meta_file.is_file():
        return False
    try:
        actual = json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    return actual == expected_meta
