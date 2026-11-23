#!/usr/bin/env python3
"""Scalability & parameter-sensitivity evaluation for TriCAPE (Item 8C).

Zero edits to any frozen baseline or campe/ module. Evaluates Causal CAMPE vs.
TriCAPE (48 B binary codec) across 4 representative scenarios and 10 paired test
seeds (0-9) along 4 single-factor axes around the nominal workpoint
(n_auv=4, bandwidth=9000 B/s, uav_noise_scale=1.0, strength=1.0):
  1. Team scale:            n_auv in {2, 3, 4, 6} (using frozen td3_{2,3,4,6}auv.pt)
  2. Acoustic budget:       total_bandwidth in {6000, 9000, 12000} B/s
  3. UAV sensing precision: camera_noise & surface_noise scaled by {0.5, 1.0, 2.0}
  4. Disturbance strength:  strength in {0.75, 1.0, 1.25}
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from campe.aerial import AerialConfig
from campe.config import DomainConfig, SimConfig
from campe.evidence_codec import (
    DEFAULT_EVIDENCE_CODEC,
    NEED_PACKET_BYTES,
    decode_evidence,
    encode_evidence,
    _q_u8,
    _dq_u8,
)
from campe.experiment import (
    _capture_profiles,
    _domain_for,
    _recovery_time,
    checkpoint_path,
)
from campe.legacy_aerial import LegacyAerialConfig
from campe.oracle_diagnosis import is_physically_unchanged
from campe.runtime import resolve_device, runtime_metadata, write_json
from campe.tridomain_loop import (
    TRI_METHODS,
    DecisionNeeds,
    TriLoopController,
    TriLoopEnv,
    _advance_stale_evidence,
    compute_auv_decision_needs,
    merge_usv_local_needs,
)


SENS_SCENARIOS: Tuple[str, ...] = (
    "joint",
    "strong_current",
    "sensor_anomaly",
    "blackout_chase",
)

SENS_METHODS: Tuple[str, ...] = (
    "baseline_causal",
    "uav_tridomain_coopt",
)

# Unique configurations: (config_id, n_auv, bandwidth, noise_scale, strength)
SENS_CONFIGS: Tuple[Tuple[str, int, float, float, float], ...] = (
    ("nominal",       4,  9000.0, 1.0, 1.00),
    ("auv_2",         2,  9000.0, 1.0, 1.00),
    ("auv_3",         3,  9000.0, 1.0, 1.00),
    ("auv_6",         6,  9000.0, 1.0, 1.00),
    ("bw_6000",       4,  6000.0, 1.0, 1.00),
    ("bw_12000",      4, 12000.0, 1.0, 1.00),
    ("noise_0.5x",    4,  9000.0, 0.5, 1.00),
    ("noise_2.0x",    4,  9000.0, 2.0, 1.00),
    ("strength_0.75", 4,  9000.0, 1.0, 0.75),
    ("strength_1.25", 4,  9000.0, 1.0, 1.25),
)


def _encode_needs_var(needs: DecisionNeeds, n_auv: int) -> bytes:
    """Variable-team-size fixed-point needs codec: (6 + n_auv) B <= 12 B for n_auv <= 6."""
    vals = [
        _q_u8(needs.n_target, 1.0),
        _q_u8(needs.n_intent, 1.0),
        _q_u8(needs.n_current, 1.0),
        _q_u8(needs.regret_target, 1.0),
        _q_u8(needs.regret_intent, 1.0),
        _q_u8(needs.regret_current, 1.0),
    ] + [_q_u8(needs.auv_needs[i] if i < len(needs.auv_needs) else 0.0, 1.0) for i in range(n_auv)]
    wire = struct.pack(f"!{6 + n_auv}B", *vals)
    if len(wire) > NEED_PACKET_BYTES:
        raise AssertionError(f"Encoded needs ({len(wire)} B) > NEED_PACKET_BYTES ({NEED_PACKET_BYTES} B)")
    return wire


def _decode_needs_var(wire: bytes, n_auv: int) -> DecisionNeeds:
    vals = struct.unpack(f"!{6 + n_auv}B", wire)
    return DecisionNeeds(
        n_target=_dq_u8(vals[0], 1.0),
        n_intent=_dq_u8(vals[1], 1.0),
        n_current=_dq_u8(vals[2], 1.0),
        regret_target=_dq_u8(vals[3], 1.0),
        regret_intent=_dq_u8(vals[4], 1.0),
        regret_current=_dq_u8(vals[5], 1.0),
        auv_needs=tuple(_dq_u8(vals[6 + i], 1.0) for i in range(n_auv)),
    )


class ScalableTriLoopEnv(TriLoopEnv):
    """TriLoopEnv supporting arbitrary n_auv in {2, 3, 4, 6} within the strict 12 B/48 B budget.

    For n_auv == 4, delegates directly to TriLoopEnv.step() for bit-for-bit identity.
    """

    def step(
        self,
        command: np.ndarray,
        domain: DomainConfig,
        planner: str,
        drift: float,
        learning_active: float = 0.0,
    ):
        if self.cfg.n_auv == 4:
            return super().step(command, domain, planner, drift, learning_active)

        prev_learning_bytes = self.learning_bytes
        slot_step = self.step_id
        # Call grandparent LegacyAerialEnv.step directly to mirror TriLoopEnv.step with variable n_auv.
        obs, reward, done, _ = super(TriLoopEnv, self).step(command, domain, planner, drift, learning_active)
        now = self.step_id * self.cfg.dt

        slot_cap = self.cfg.total_bandwidth * self.cfg.dt
        spare = max(0.0, slot_cap - self.last_control_bytes_step)
        actual_extra = 0.0

        if np.all(self._last_uplink_success):
            self.latest_auv_residual = self.pending_auv_residual.copy()
            self.latest_auv_effectiveness = float(self.pending_auv_effectiveness)
            self.latest_sensor_disagreement = float(self.pending_sensor_disagreement)

        needs_delivered_count = 0
        if self.spec.use_need_feedback:
            need_wire = _encode_needs_var(self.pending_needs, self.cfg.n_auv)
            self._last_needs_wire = need_wire
            decoded_pending = _decode_needs_var(need_wire, self.cfg.n_auv)
            delivered_auv_needs = list(self.latest_needs.auv_needs)
            if len(delivered_auv_needs) != self.cfg.n_auv:
                delivered_auv_needs = [0.0] * self.cfg.n_auv
            delivered = 0
            for i in range(self.cfg.n_auv):
                if spare < NEED_PACKET_BYTES - 1e-9:
                    break
                spare -= NEED_PACKET_BYTES
                actual_extra += NEED_PACKET_BYTES
                self.need_bytes += NEED_PACKET_BYTES
                if self._last_uplink_success[i]:
                    delivered_auv_needs[i] = decoded_pending.auv_needs[i]
                    delivered += 1
            self.need_deliveries += delivered
            needs_delivered_count = delivered
            aggregate = decoded_pending if delivered == self.cfg.n_auv else self.latest_needs
            self.latest_needs = replace(aggregate, auv_needs=tuple(delivered_auv_needs))

        needs_evidence_link = (
            self.spec.use_state_fusion
            or self.spec.use_intent
            or self.spec.use_current_prior
            or self.spec.use_attrib_gate
        )
        ev_bytes = float(self.evidence_packet_bytes)
        ev_budget_ok = needs_evidence_link and spare >= ev_bytes - 1e-9
        if ev_budget_ok:
            spare -= ev_bytes
            actual_extra += ev_bytes
            self.evidence_bytes += ev_bytes

        step_learning = self.learning_bytes - prev_learning_bytes
        max_learning = max(0.0, spare)
        if step_learning > max_learning:
            self.learning_bytes = prev_learning_bytes + max_learning
            step_learning = max_learning
        if self.last_control_bytes_step + actual_extra + step_learning > slot_cap + 1e-6:
            self.slot_budget_ok = False
        self.last_control_bytes_step += actual_extra
        self.control_bytes += actual_extra

        aerial_obs = self.aerial_observation
        aerial_is_new = (
            aerial_obs is not None
            and float(aerial_obs["time"]) > self._last_fused_aerial_time + 1e-9
        )
        if aerial_is_new:
            self._last_fused_aerial_time = float(aerial_obs["time"])
            self.uav_pos_known = np.asarray(aerial_obs["sensor_pos"], dtype=np.float64).copy()

        acoustic_z = self.last_target_measurement.copy() if self.target_measurement_age == 0 else None
        acoustic_sigma = float(np.clip(0.35 + 1.2 * float(np.mean(self.per_ema)), 0.30, 1.80))

        self.latest_evidence = self.fusion.step(
            now,
            acoustic_z=acoustic_z,
            acoustic_sigma=acoustic_sigma,
            aerial_obs=aerial_obs,
            aerial_is_new=aerial_is_new,
            cached_auv=self.cached_auv,
            cached_auv_vel=self.cached_auv_vel,
            auv_residual_est=self.latest_auv_residual,
            auv_effectiveness_est=self.latest_auv_effectiveness,
            sensor_disagreement=self.latest_sensor_disagreement,
        )

        if (
            self.spec.use_need_feedback
            and self.evidence_codec == "48b"
            and needs_delivered_count == self.cfg.n_auv
        ):
            self.latest_needs = merge_usv_local_needs(
                self.latest_needs,
                self.latest_evidence,
                self.fusion,
                self.cached_auv,
                self.cached_auv_vel,
                self.latest_auv_residual,
                self.aoi,
                self.per_ema,
                self.cfg,
            )

        min_recv = max(1, (self.cfg.n_auv + 1) // 2)
        if ev_budget_ok:
            ev_wire = encode_evidence(
                self.latest_evidence,
                self.fusion,
                self.cached_auv,
                include_needs=self.spec.use_need_feedback,
                codec=self.evidence_codec,
            )
            self._last_evidence_wire = ev_wire
            if np.count_nonzero(self._ev_downlink_draws[slot_step] >= self._last_base_per) >= min_recv:
                self.held_evidence = decode_evidence(ev_wire, codec=self.evidence_codec)
                self.evidence_deliveries += 1
            elif self.held_evidence is not None:
                self.held_evidence = _advance_stale_evidence(self.held_evidence, self.cfg.dt, self.cfg.arena_size)
        elif self.held_evidence is not None:
            self.held_evidence = _advance_stale_evidence(self.held_evidence, self.cfg.dt, self.cfg.arena_size)

        if self.spec.use_state_fusion:
            self.cached_target = self.latest_evidence.target_pos.copy()
            self.cached_target_vel = self.latest_evidence.target_vel.copy()
            if self.held_evidence is not None:
                obs["target_pos"] = self.held_evidence.target_pos.astype(np.float32).copy()
                obs["target_vel"] = self.held_evidence.target_vel.astype(np.float32).copy()

        return obs, reward, done, self.causal_control_info()


def run_sens_episode(
    root: Path,
    *,
    config_id: str,
    n_auv: int,
    bandwidth: float,
    noise_scale: float,
    strength: float,
    method_key: str,
    scenario: str,
    seed: int,
    device: str,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = replace(
        SimConfig(),
        n_auv=int(n_auv),
        total_bandwidth=float(bandwidth),
        max_steps=SimConfig().max_steps if max_steps is None else int(max_steps),
    )
    aerial = replace(
        AerialConfig(),
        camera_noise=AerialConfig().camera_noise * float(noise_scale),
        surface_noise=AerialConfig().surface_noise * float(noise_scale),
    )
    settings = replace(LegacyAerialConfig(), aerial=aerial)
    spec = TRI_METHODS[method_key]

    env = ScalableTriLoopEnv(
        cfg,
        spec=spec,
        aerial_config=settings,
        seed=seed,
        fault_profile="none",
        evidence_codec=DEFAULT_EVIDENCE_CODEC,
    )
    obs = env.reset()
    info = env.causal_control_info()
    ckpt = checkpoint_path(root, "td3", cfg.n_auv)
    controller = TriLoopController(
        cfg=cfg,
        method="campe",
        checkpoint=ckpt,
        spec=spec,
        seed=seed,
        ablation="full",
        device=device,
    )

    target_pos_errors: List[float] = []
    unchanged_learning_steps: List[float] = []
    wall_start = time.perf_counter()

    while env.step_id < cfg.max_steps:
        step_idx = env.step_id
        domain = _domain_for(scenario, step_idx, cfg.max_steps, strength)
        phys_unchanged = is_physically_unchanged(domain)

        ev = env.held_evidence
        if ev is not None:
            if spec.use_need_feedback:
                needs_now = compute_auv_decision_needs(obs, ev, controller, cfg)
                env.pending_needs = needs_now
                controller.set_evidence(ev, needs_now)
            else:
                controller.set_evidence(ev, None)

        obs_target_pos = np.asarray(obs["target_pos"], dtype=np.float64)
        target_pos_errors.append(float(np.linalg.norm(obs_target_pos - env.target_pos)))

        action = controller.act(obs, info)
        if phys_unchanged:
            unchanged_learning_steps.append(float(controller.learning_active > 0.5))

        env.pending_auv_residual = np.mean(controller.residual_ensemble, axis=0).copy()
        env.pending_auv_effectiveness = float(np.mean(controller.effectiveness_ensemble))
        env.pending_sensor_disagreement = float(controller.sensor_disagreement_score)

        next_obs, _, done, next_info = env.step(
            action, domain, planner="full_mpc",
            drift=controller.drift_score, learning_active=controller.learning_active,
        )
        controller.feedback(obs, next_obs, action, next_info, next_evidence=env.held_evidence)
        obs, info = next_obs, next_info
        if done:
            break

    metrics: Dict[str, Any] = {}
    metrics.update(env.summary())
    metrics.update(_capture_profiles(env, scenario))
    metrics.update(controller.summary())
    metrics.update(env.aerial_summary())
    metrics.update({
        "config_id": config_id,
        "tri_method": method_key,
        "scenario": scenario,
        "seed": int(seed),
        "n_auv": int(n_auv),
        "bandwidth": float(bandwidth),
        "noise_scale": float(noise_scale),
        "strength": float(strength),
        "recovery_time": _recovery_time(env.score_history, scenario, cfg.dt),
        "target_pos_rmse": math.sqrt(float(np.mean(np.square(target_pos_errors)))) if target_pos_errors else 0.0,
        "false_update_rate": float(np.mean(unchanged_learning_steps)) if unchanged_learning_steps else float("nan"),
        "need_bytes": float(env.need_bytes),
        "evidence_bytes": float(env.evidence_bytes),
        "slot_budget_ok": bool(env.slot_budget_ok),
        "evidence_codec": str(env.evidence_codec),
        "device": str(controller.device),
        "wall_time": time.perf_counter() - wall_start,
    })
    return metrics


def _parse_seeds(raw: Sequence[str]) -> List[int]:
    out: List[int] = []
    for tok in raw:
        tok = tok.strip()
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return list(dict.fromkeys(out))


def _partition(items: Sequence[int], count: int) -> List[List[int]]:
    count = max(1, min(count, len(items)))
    return [list(items[i::count]) for i in range(count)]


def _run_worker(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(args.precision)
    device = str(resolve_device(args.device))
    seeds = _parse_seeds(args.seeds)

    rows: List[Dict[str, Any]] = []
    total = len(seeds) * len(SENS_CONFIGS) * len(SENS_SCENARIOS) * len(SENS_METHODS)
    done = 0
    t0 = time.perf_counter()
    for seed in seeds:
        for cfg_id, n_auv, bw, n_sc, strg in SENS_CONFIGS:
            for sc in SENS_SCENARIOS:
                for m in SENS_METHODS:
                    row = run_sens_episode(
                        root,
                        config_id=cfg_id,
                        n_auv=n_auv,
                        bandwidth=bw,
                        noise_scale=n_sc,
                        strength=strg,
                        method_key=m,
                        scenario=sc,
                        seed=seed,
                        device=device,
                        max_steps=args.max_steps,
                    )
                    rows.append(row)
                    done += 1
                    if done % 20 == 0 or done == total:
                        el = time.perf_counter() - t0
                        print(
                            f"[worker {args.worker_output.name}] {done}/{total} ({el:.1f}s, {el/done:.2f}s/ep) "
                            f"last={cfg_id}/{sc}/{m}/s{seed} S={row['formation_score']:.3f}",
                            flush=True,
                        )
    out = Path(args.worker_output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("results/triloop/sensitivity_test10"))
    parser.add_argument("--seeds", nargs="+", default=["0-9"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--max-parallel", type=int, default=8)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_output is not None:
        _run_worker(args)
        return

    root = args.root.resolve()
    out_dir = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision(args.precision)
    device = resolve_device(args.device)
    seeds = _parse_seeds(args.seeds)

    seed_groups = _partition(seeds, args.shards)
    shard_paths: List[Path] = []
    procs: List[Tuple[int, subprocess.Popen]] = []
    started = time.perf_counter()

    def _wait_one() -> None:
        idx, p = procs.pop(0)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Shard {idx} failed with exit code {rc}")

    for idx, group in enumerate(seed_groups):
        sp = shards_dir / f"shard_{idx:02d}.csv"
        shard_paths.append(sp)
        expected_n = len(group) * len(SENS_CONFIGS) * len(SENS_SCENARIOS) * len(SENS_METHODS)
        if sp.is_file():
            try:
                if len(pd.read_csv(sp)) == expected_n:
                    print(f"[main] Reusing completed shard {sp.name} ({expected_n} rows)", flush=True)
                    continue
            except Exception:
                pass
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--root", str(root),
            "--device", args.device,
            "--precision", args.precision,
            "--seeds", *[str(s) for s in group],
            "--worker-output", str(sp),
        ]
        if args.max_steps is not None:
            cmd.extend(["--max-steps", str(args.max_steps)])
        procs.append((idx, subprocess.Popen(cmd)))
        if len(procs) >= args.max_parallel:
            _wait_one()
    while procs:
        _wait_one()

    df = pd.concat([pd.read_csv(p) for p in shard_paths], ignore_index=True)
    df = df.sort_values(["config_id", "scenario", "tri_method", "seed"]).reset_index(drop=True)
    df.to_csv(out_dir / "metrics.csv", index=False)

    # Cross-check exact consistency on nominal config vs frozen main_clean_test30
    ref_path = root / "results/triloop/triloop_main_clean_test30/metrics.csv"
    consistency: Dict[str, Any] = {}
    if ref_path.is_file() and args.max_steps is None:
        ref_df = pd.read_csv(ref_path)
        nom = df[df["config_id"] == "nominal"]
        for m in SENS_METHODS:
            sub_new = nom[nom["tri_method"] == m].set_index(["scenario", "seed"])
            sub_ref = ref_df[(ref_df["tri_method"] == m) & (ref_df["scenario"].isin(SENS_SCENARIOS))].set_index(["scenario", "seed"])
            common = sub_new.index.intersection(sub_ref.index)
            if len(common) > 0:
                consistency[m] = {
                    "matched_episodes": int(len(common)),
                    "max_abs_diff_score": float(np.max(np.abs(sub_new.loc[common, "formation_score"] - sub_ref.loc[common, "formation_score"]))),
                }

    meta = runtime_metadata(root, device=device)
    meta["config"] = {
        "seeds": seeds,
        "scenarios": list(SENS_SCENARIOS),
        "methods": list(SENS_METHODS),
        "configs": [list(c) for c in SENS_CONFIGS],
        "codec": DEFAULT_EVIDENCE_CODEC,
        "wall_time_s": round(time.perf_counter() - started, 2),
        "consistency_vs_frozen_main": consistency,
    }
    write_json(out_dir / "metadata.json", meta)

    print("\n=== Sensitivity & Scalability Summary ===")
    print(df.groupby(["config_id", "tri_method"])[["formation_score", "capture_success_medium", "capture_success_strict", "aoi", "slot_budget_ok"]].mean().round(4))
    print("\nConsistency vs frozen main:", json.dumps(consistency, indent=2))
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
