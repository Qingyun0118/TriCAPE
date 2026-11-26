#!/usr/bin/env python3
"""Controlled USV Co-Optimization Ablation (Multi-Hop + Single-Hop Fallback Alignment).

Two targeted P0 verification experiments on all 30 formal test seeds (0-29):
  1. Multi-hop ablation (`tridomain_topo_no_usv_coopt`):
     Bit-for-bit identical loop to `run_tridomain_topology_episode`, with
     Hysteresis 125-tree + TriCAPE 4-channel closed-loop + 3D need UAV scheduling
     + 48 B/12 B binary codec, EXCEPT `use_usv_coopt=False`, evaluated on:
       - Exact 19-condition main topology matrix (570 episodes)
       - Exact 4 non-stationary compound stress conditions (120 episodes)
     Directly paired against `topology_unified_clean_test30/metrics_{main19,nonstationary}.csv`.
  2. Single-hop Control-Plane-5 unified-criterion fallback audit:
     Bit-for-bit identical loop to `run_triloop_episode` for `baseline_causal`,
     `uav_full_closed_loop`, and `uav_tridomain_coopt` on all 5 Control-Plane
     scenarios x 30 seeds (450 episodes), non-invasively logging apples-to-apples
     planner confidence & fallback metrics at every USV replanning tick.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from campe.config import DomainConfig, SimConfig
from campe.evidence_codec import DEFAULT_EVIDENCE_CODEC
from campe.experiment import _capture_profiles, _domain_for, checkpoint_path
from campe.legacy_aerial import LegacyAerialConfig
from campe.oracle_diagnosis import paired_seed_means, paired_t_summary
from campe.runtime import resolve_device, write_json
from campe.topology_environment import TopologyConfig
from campe.topology_report import analyze_episode
from campe.topology_network import FaultSpec
from campe.tridomain_loop import (
    TRI_METHODS,
    TriLoopController,
    TriLoopEnv,
    compute_auv_decision_needs,
)
from campe.tridomain_topology import (
    HysteresisNeedTopology,
    TriDomainTopologyEnv,
    TriTopoSpec,
)
from run_coopt_control_plane import CONTROL_PLANE_SCENARIOS
from run_tridomain_topology import MAIN_CONDITIONS, NONSTAT_STRESS

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/triloop/usv_coopt_ablation_test30"
TOPO_REF_DIR = ROOT / "results/triloop/topology_unified_clean_test30"
CP_REF_CSV = ROOT / "results/triloop/control_plane_clean_test30/metrics.csv"

NO_USV_COOPT_SPEC = TriTopoSpec(
    name="tridomain_topo_no_usv_coopt",
    topo_kind="hysteresis_need",
    use_triloop=True,
    use_usv_coopt=False,
    uav_mode="decision_value",
)


def _worker_init(precision: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(precision)


def _run_topo_no_coopt_episode(
    cfg: SimConfig,
    scenario: str,
    family: str,
    level: int,
    seed: int,
    device: str,
) -> Dict[str, Any]:
    """Exact mirror of campe.tridomain_topology.run_tridomain_topology_episode with use_usv_coopt=False."""
    fault = FaultSpec(family=family, level=level, start=45.0, duration=150.0)
    policy = HysteresisNeedTopology(seed)
    env = TriDomainTopologyEnv(
        cfg=cfg,
        policy=policy,
        spec=NO_USV_COOPT_SPEC,
        fault=fault,
        seed=seed,
        settings=TopologyConfig(visual_fusion=True),
        record=True,
        evidence_codec=DEFAULT_EVIDENCE_CODEC,
    )
    tri_spec = TRI_METHODS["uav_full_closed_loop"]
    controller = TriLoopController(
        cfg=cfg,
        method="campe",
        checkpoint=checkpoint_path(ROOT, "td3", 4),
        spec=tri_spec,
        seed=seed,
        ablation="full",
        device=device,
    )

    obs = env.observe(DomainConfig())
    info = env.control_info()
    started = time.perf_counter()

    while env.step_id < cfg.max_steps:
        domain = DomainConfig() if scenario == "source" else _domain_for(scenario, env.step_id, cfg.max_steps, 1.0)
        env.pending_needs = compute_auv_decision_needs(obs, env.held_evidence, controller, cfg)
        controller.set_evidence(env.held_evidence, env.pending_needs)

        action = controller.act(obs, info)
        env.pending_telemetry = (
            np.mean(controller.residual_ensemble, axis=0),
            float(np.mean(controller.effectiveness_ensemble)),
            float(controller.sensor_disagreement_score),
        )

        nxt, _, done, next_info = env.step(
            action,
            domain,
            "full_mpc",
            controller.drift_score,
            controller.learning_active,
        )
        transition = env.feedback_transition(nxt)
        if transition is not None:
            controller.feedback(*transition, next_info, next_evidence=env.held_evidence)
        obs, info = nxt, next_info
        if done:
            break

    metrics: Dict[str, Any] = {
        **env.summary(),
        **_capture_profiles(env, scenario),
        "topo_method": NO_USV_COOPT_SPEC.name,
        "topo_kind": NO_USV_COOPT_SPEC.topo_kind,
        "use_triloop": True,
        "use_usv_coopt": False,
        "evidence_codec": str(env.evidence_codec),
        "evidence_packet_bytes": int(env.evidence_packet_bytes),
        "scenario": scenario,
        "fault_family": fault.family,
        "level": int(fault.level),
        "seed": int(seed),
        "elapsed_s": time.perf_counter() - started,
        "physical_steps": env.step_id,
        "switching_count": int(env.switching_count),
        "edge_edits": int(env.edge_edits),
        "switches_per_minute": float(env.switching_count / max(env.step_id * cfg.dt / 60.0, 1e-6)),
        "delivery_ratio": float(env.delivered_updates / max(env.source_updates, 1)),
        "uav_energy": float(env.uav.energy),
        "uav_distance": float(env.uav.distance),
        "usv_distance": float(env.usv_distance),
        "device": str(device),
    }
    trace = env.trace_frame()
    events = env.events_frame()
    fault_end = fault.start + (30.0, 60.0, 105.0)[fault.level - 1] if fault.family == "single_link" else None
    diag = analyze_episode(trace, events, fault_start=fault.start, fault_end=fault_end)
    metrics.update(diag)
    metrics["target_error_mean"] = float(trace["target_error"].mean()) if "target_error" in trace.columns else float("nan")
    return metrics


def _run_topo_batch(args_tuple: Tuple[List[Tuple[str, str, int, int]], str]) -> List[Dict[str, Any]]:
    jobs, device_name = args_tuple
    device = str(resolve_device(device_name))
    cfg = SimConfig()
    return [
        _run_topo_no_coopt_episode(cfg, sc, fam, lvl, sd, device)
        for sc, fam, lvl, sd in jobs
    ]


class FallbackAuditTriLoopEnv(TriLoopEnv):
    """Non-invasive observer wrapping TriLoopEnv.plan_usv to record apples-to-apples fallback stats."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_replan_ticks = 0
        self.audit_coopt_active_ticks = 0
        self.audit_ac_low48_ticks = 0
        self.audit_eff_low48_ticks = 0
        self.audit_eff_low28_ticks = 0
        self.audit_native_fb_ticks = 0
        self.audit_ac_conf_sum = 0.0
        self.audit_eff_conf_sum = 0.0
        self.audit_uav_vis_sum = 0.0
        self.audit_stress_sum = 0.0

    def plan_usv(self, planner: str, drift: float, geom: float) -> float:
        will_replan = (planner != "fixed") and (self.step_id - self.last_usv_plan >= self.usv_period)
        if will_replan:
            mean_aoi = float(np.mean(self.aoi))
            mean_per = float(np.mean(self.per_ema))
            ac_conf = float(np.clip(math.exp(-mean_aoi / 2.2) * (1.0 - mean_per), 0.0, 1.0))
            if self.latest_evidence is not None and self.spec.use_state_fusion:
                ev = self.latest_evidence
                vis_fresh = math.exp(-ev.uav_target_age / 3.2) if ev.uav_target_age < 100.0 else 0.0
                pos_sigma = math.sqrt(max(float(np.trace(ev.target_cov)), 0.0))
                uav_vis = float(np.clip(vis_fresh * np.clip(1.0 - max(0.0, pos_sigma - 1.0) / 3.5, 0.0, 1.0), 0.0, 1.0))
            else:
                uav_vis = 0.0
            eff_conf = max(ac_conf, 0.85 * uav_vis)
            link_stress = max(
                float(np.clip((mean_per - 0.30) / 0.32, 0.0, 1.0)),
                float(np.clip((mean_aoi - 0.85) / 1.40, 0.0, 1.0)),
                float(np.clip((float(np.max(self.aoi)) - 1.50) / 2.50, 0.0, 1.0)),
            )
            coopt_will_run = bool(
                self.spec.use_usv_coopt
                and self.latest_evidence is not None
                and link_stress > 1e-6
            )

        res = super().plan_usv(planner, drift, geom)

        if will_replan:
            self.audit_replan_ticks += 1
            self.audit_coopt_active_ticks += int(coopt_will_run)
            self.audit_ac_low48_ticks += int(ac_conf < self.cfg.mpc_min_confidence)
            self.audit_eff_low48_ticks += int(eff_conf < self.cfg.mpc_min_confidence)
            self.audit_eff_low28_ticks += int(eff_conf < 0.28)
            self.audit_native_fb_ticks += int(bool(self.full_mpc_fallback_active))
            self.audit_ac_conf_sum += ac_conf
            self.audit_eff_conf_sum += eff_conf
            self.audit_uav_vis_sum += uav_vis
            self.audit_stress_sum += link_stress
        return res


def _run_cp_audit_episode(cfg: SimConfig, method_key: str, scenario: str, seed: int, device: str) -> Dict[str, Any]:
    """Exact mirror of campe.tridomain_loop.run_triloop_episode with FallbackAuditTriLoopEnv."""
    spec = TRI_METHODS[method_key]
    env = FallbackAuditTriLoopEnv(
        cfg=cfg,
        spec=spec,
        aerial_config=LegacyAerialConfig(),
        seed=seed,
        fault_profile="none",
        evidence_codec=DEFAULT_EVIDENCE_CODEC,
    )
    obs = env.reset()
    info = env.causal_control_info()
    controller = TriLoopController(
        cfg=cfg,
        method="campe",
        checkpoint=checkpoint_path(ROOT, "td3", cfg.n_auv),
        spec=spec,
        seed=seed,
        ablation="full",
        device=device,
    )
    while env.step_id < cfg.max_steps:
        step_idx = env.step_id
        domain = _domain_for(scenario, step_idx, cfg.max_steps, 1.0)
        ev = env.held_evidence
        if spec.name != "baseline" and ev is not None:
            if spec.use_need_feedback:
                needs_now = compute_auv_decision_needs(obs, ev, controller, cfg)
                env.pending_needs = needs_now
                controller.set_evidence(ev, needs_now)
            else:
                controller.set_evidence(ev, None)

        action = controller.act(obs, info)
        env.pending_auv_residual = np.mean(controller.residual_ensemble, axis=0).copy()
        env.pending_auv_effectiveness = float(np.mean(controller.effectiveness_ensemble))
        env.pending_sensor_disagreement = float(controller.sensor_disagreement_score)

        next_obs, _, done, next_info = env.step(
            action,
            domain,
            planner="full_mpc",
            drift=controller.drift_score,
            learning_active=controller.learning_active,
        )
        controller.feedback(obs, next_obs, action, next_info, next_evidence=env.held_evidence)
        obs, info = next_obs, next_info
        if done:
            break

    n_ticks = max(env.audit_replan_ticks, 1)
    cap_profiles = _capture_profiles(env, scenario)
    return {
        "method": method_key,
        "scenario": scenario,
        "seed": int(seed),
        "formation_score": float(np.mean(env.score_history or [0.0])),
        "capture_success_medium": float(cap_profiles["capture_success_medium"]),
        "aoi": float(np.mean(env.aoi_history or [0.0])),
        "per": float(np.mean(env.per_history or [0.0])),
        "usv_distance": float(env.usv_distance),
        "replan_ticks": int(env.audit_replan_ticks),
        "coopt_active_rate": env.audit_coopt_active_ticks / n_ticks,
        "ac_low48_rate": env.audit_ac_low48_ticks / n_ticks,
        "eff_low48_rate": env.audit_eff_low48_ticks / n_ticks,
        "eff_low28_rate": env.audit_eff_low28_ticks / n_ticks,
        "native_fallback_rate": env.audit_native_fb_ticks / n_ticks,
        "mean_ac_conf": env.audit_ac_conf_sum / n_ticks,
        "mean_eff_conf": env.audit_eff_conf_sum / n_ticks,
        "mean_uav_vis": env.audit_uav_vis_sum / n_ticks,
        "mean_link_stress": env.audit_stress_sum / n_ticks,
    }


def _run_cp_batch(args_tuple: Tuple[List[Tuple[str, str, int]], str]) -> List[Dict[str, Any]]:
    jobs, device_name = args_tuple
    device = str(resolve_device(device_name))
    cfg = SimConfig()
    return [_run_cp_audit_episode(cfg, m, sc, sd, device) for m, sc, sd in jobs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(30))
    mp_ctx = multiprocessing.get_context("spawn")
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(args.precision,),
    ) as ex:
        n_chunks = max(args.workers * 2, 8)

        # 1A. Multi-hop main19: tridomain_topo_no_usv_coopt (reuse if already completed)
        main_csv = out_dir / "metrics_main19_no_usv_coopt.csv"
        main_jobs = [("source", fam, lvl, sd) for fam, lvl in MAIN_CONDITIONS for sd in seeds]
        if main_csv.is_file() and len(pd.read_csv(main_csv)) == len(main_jobs):
            main_no_coopt_df = pd.read_csv(main_csv)
            print(f"[reuse] multi-hop main19 no_usv_coopt: {len(main_no_coopt_df)} eps", flush=True)
        else:
            chunks = [main_jobs[i::n_chunks] for i in range(n_chunks) if main_jobs[i::n_chunks]]
            t1 = time.perf_counter()
            main_rows: List[Dict[str, Any]] = []
            for part in ex.map(_run_topo_batch, [(ch, args.device) for ch in chunks]):
                main_rows.extend(part)
            main_no_coopt_df = pd.DataFrame(main_rows)
            main_no_coopt_df.to_csv(main_csv, index=False)
            print(f"[done] multi-hop main19 no_usv_coopt: {len(main_no_coopt_df)} eps in {time.perf_counter()-t1:.1f}s", flush=True)

        # 1B. Multi-hop nonstationary: tridomain_topo_no_usv_coopt (reuse if already completed)
        ns_csv = out_dir / "metrics_nonstationary_no_usv_coopt.csv"
        ns_jobs = [(sc, fam, lvl, sd) for sc, fam, lvl in NONSTAT_STRESS for sd in seeds]
        if ns_csv.is_file() and len(pd.read_csv(ns_csv)) == len(ns_jobs):
            ns_no_coopt_df = pd.read_csv(ns_csv)
            print(f"[reuse] multi-hop nonstationary no_usv_coopt: {len(ns_no_coopt_df)} eps", flush=True)
        else:
            ns_chunks = [ns_jobs[i::n_chunks] for i in range(n_chunks) if ns_jobs[i::n_chunks]]
            t2 = time.perf_counter()
            ns_rows: List[Dict[str, Any]] = []
            for part in ex.map(_run_topo_batch, [(ch, args.device) for ch in ns_chunks]):
                ns_rows.extend(part)
            ns_no_coopt_df = pd.DataFrame(ns_rows)
            ns_no_coopt_df.to_csv(ns_csv, index=False)
            print(f"[done] multi-hop nonstationary no_usv_coopt: {len(ns_no_coopt_df)} eps in {time.perf_counter()-t2:.1f}s", flush=True)

        # 2. Single-hop Control-Plane-5 unified fallback audit (reuse if already completed)
        cp_csv = out_dir / "control_plane_fallback_audit.csv"
        cp_methods = ("baseline_causal", "uav_full_closed_loop", "uav_tridomain_coopt")
        cp_jobs = [(m, sc, sd) for m in cp_methods for sc in CONTROL_PLANE_SCENARIOS for sd in seeds]
        if cp_csv.is_file() and len(pd.read_csv(cp_csv)) == len(cp_jobs):
            cp_audit_df = pd.read_csv(cp_csv)
            print(f"[reuse] single-hop CP-5 fallback audit: {len(cp_audit_df)} eps", flush=True)
        else:
            cp_chunks = [cp_jobs[i::n_chunks] for i in range(n_chunks) if cp_jobs[i::n_chunks]]
            t3 = time.perf_counter()
            cp_rows: List[Dict[str, Any]] = []
            for part in ex.map(_run_cp_batch, [(ch, args.device) for ch in cp_chunks]):
                cp_rows.extend(part)
            cp_audit_df = pd.DataFrame(cp_rows)
            cp_audit_df.to_csv(cp_csv, index=False)
            print(f"[done] single-hop CP-5 fallback audit: {len(cp_audit_df)} eps in {time.perf_counter()-t3:.1f}s", flush=True)

    # Verify CP-5 scores match frozen control_plane_clean_test30/metrics.csv bit-for-bit
    ref_cp = pd.read_csv(CP_REF_CSV)
    cp_match = {}
    for m_key in ("baseline_causal", "uav_full_closed_loop", "uav_tridomain_coopt"):
        a = cp_audit_df[cp_audit_df["method"] == m_key].set_index(["scenario", "seed"])
        b = ref_cp[ref_cp["label"] == m_key].set_index(["scenario", "seed"])
        common = a.index.intersection(b.index)
        cp_match[m_key] = float(np.max(np.abs(a.loc[common, "formation_score"] - b.loc[common, "formation_score"])))

    # Paired analysis against existing frozen topology_unified_clean_test30 results
    ref_main = pd.read_csv(TOPO_REF_DIR / "metrics_main19.csv")
    ref_ns = pd.read_csv(TOPO_REF_DIR / "metrics_nonstationary.csv")

    summary: Dict[str, Any] = {
        "wall_sec": time.perf_counter() - t0,
        "cp5_score_max_diff_vs_frozen": cp_match,
        "multihop_main19": {},
        "multihop_nonstat": {},
        "cp5_fallback": {},
        "cp5_fallback_by_scenario": {},
    }
    test_metrics = [
        "formation_score",
        "capture_success_medium",
        "during_fault_score_mean",
        "aoi_online_mean",
        "switches_per_minute",
        "delivery_ratio",
    ]

    for scope_name, flt in [
        ("all_19", lambda d: d),
        ("single_link", lambda d: d[d["fault_family"] == "single_link"]),
        ("multi_link", lambda d: d[d["fault_family"] == "multi_link"]),
        ("burst_loss", lambda d: d[d["fault_family"] == "burst_loss"]),
        ("random_loss", lambda d: d[d["fault_family"] == "random_loss"]),
        ("snr_drop", lambda d: d[d["fault_family"] == "snr_drop"]),
        ("node_failure", lambda d: d[d["fault_family"] == "node_failure"]),
        ("none", lambda d: d[d["fault_family"] == "none"]),
    ]:
        u_sub = flt(ref_main[ref_main["topo_method"] == "tridomain_topo_unified"])
        n_sub = flt(main_no_coopt_df)
        h_sub = flt(ref_main[ref_main["topo_method"] == "hyst_topo_only"])
        u_s, n_s = paired_seed_means(u_sub, n_sub, test_metrics, ("fault_family", "level"))
        _, h_s = paired_seed_means(n_sub, h_sub, test_metrics, ("fault_family", "level"))
        summary["multihop_main19"][scope_name] = {}
        for m in test_metrics:
            d_un = paired_t_summary((u_s[m] - n_s[m]).to_numpy(dtype=np.float64))
            d_nh = paired_t_summary((n_s[m] - h_s[m]).to_numpy(dtype=np.float64))
            summary["multihop_main19"][scope_name][m] = {
                "unified": float(u_s[m].mean()),
                "no_usv_coopt": float(n_s[m].mean()),
                "hyst_only": float(h_s[m].mean()),
                "unified_minus_no_coopt": d_un,
                "no_coopt_minus_hyst": d_nh,
            }

    u_ns = ref_ns[ref_ns["topo_method"] == "tridomain_topo_unified"]
    h_ns = ref_ns[ref_ns["topo_method"] == "hyst_topo_only"]
    u_s, n_s = paired_seed_means(u_ns, ns_no_coopt_df, test_metrics, ("scenario", "fault_family", "level"))
    _, h_s = paired_seed_means(ns_no_coopt_df, h_ns, test_metrics, ("scenario", "fault_family", "level"))
    for m in test_metrics:
        summary["multihop_nonstat"][m] = {
            "unified": float(u_s[m].mean()),
            "no_usv_coopt": float(n_s[m].mean()),
            "hyst_only": float(h_s[m].mean()),
            "unified_minus_no_coopt": paired_t_summary((u_s[m] - n_s[m]).to_numpy(dtype=np.float64)),
            "no_coopt_minus_hyst": paired_t_summary((n_s[m] - h_s[m]).to_numpy(dtype=np.float64)),
        }

    fb_cols = (
        "formation_score",
        "capture_success_medium",
        "aoi",
        "per",
        "coopt_active_rate",
        "ac_low48_rate",
        "eff_low48_rate",
        "eff_low28_rate",
        "native_fallback_rate",
        "mean_ac_conf",
        "mean_eff_conf",
        "mean_uav_vis",
        "mean_link_stress",
    )
    for m_key, grp in cp_audit_df.groupby("method"):
        summary["cp5_fallback"][m_key] = {col: float(grp[col].mean()) for col in fb_cols}
    for (sc, m_key), grp in cp_audit_df.groupby(["scenario", "method"]):
        summary["cp5_fallback_by_scenario"].setdefault(sc, {})[m_key] = {col: float(grp[col].mean()) for col in fb_cols}

    def _sanitize(obj):
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    write_json(out_dir / "summary.json", _sanitize(summary))

    print("\n=== CP-5 score max abs diff vs frozen ===", cp_match)
    print("\n=== MULTI-HOP ALL-19: Unified vs No-USV-Coopt vs Hysteresis ===")
    for m in ("formation_score", "capture_success_medium", "during_fault_score_mean", "aoi_online_mean", "delivery_ratio"):
        r = summary["multihop_main19"]["all_19"][m]
        d = r["unified_minus_no_coopt"]
        print(f"  {m:24s}: Unified={r['unified']:.4f}  NoCoopt={r['no_usv_coopt']:.4f}  Hyst={r['hyst_only']:.4f}  "
              f"Δ(U-NoC)={d['mean']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}] p={d['p_value']:.4g}")

    print("\n=== MULTI-HOP BY FAULT FAMILY (score & med_cap): Δ(Unified - NoCoopt) ===")
    for fam in ("none", "random_loss", "burst_loss", "single_link", "multi_link", "node_failure", "snr_drop"):
        rs = summary["multihop_main19"][fam]["formation_score"]
        rc = summary["multihop_main19"][fam]["capture_success_medium"]
        print(f"  {fam:14s}: score U={rs['unified']:.4f} NoC={rs['no_usv_coopt']:.4f} Δ={rs['unified_minus_no_coopt']['mean']:+.4f} (p={rs['unified_minus_no_coopt']['p_value']:.3g}) | "
              f"med U={rc['unified']*100:5.1f}% NoC={rc['no_usv_coopt']*100:5.1f}% Δ={rc['unified_minus_no_coopt']['mean']*100:+5.1f}pp (p={rc['unified_minus_no_coopt']['p_value']:.3g})")

    print("\n=== MULTI-HOP NON-STATIONARY: Unified vs No-USV-Coopt vs Hysteresis ===")
    for m in ("formation_score", "capture_success_medium", "during_fault_score_mean", "aoi_online_mean", "delivery_ratio"):
        r = summary["multihop_nonstat"][m]
        d = r["unified_minus_no_coopt"]
        print(f"  {m:24s}: Unified={r['unified']:.4f}  NoCoopt={r['no_usv_coopt']:.4f}  Hyst={r['hyst_only']:.4f}  "
              f"Δ(U-NoC)={d['mean']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}] p={d['p_value']:.4g}")

    print("\n=== SINGLE-HOP CP-5 UNIFIED FALLBACK AUDIT ===")
    for m_key, vals in summary["cp5_fallback"].items():
        print(f"  {m_key:22s}: sc={vals['formation_score']:.4f} med={vals['capture_success_medium']*100:4.1f}% "
              f"coopt_act={vals['coopt_active_rate']*100:5.1f}% "
              f"ac<0.48={vals['ac_low48_rate']*100:5.1f}% eff<0.48={vals['eff_low48_rate']*100:5.1f}% "
              f"eff<0.28={vals['eff_low28_rate']*100:5.1f}% native_fb={vals['native_fallback_rate']*100:5.1f}%")


if __name__ == "__main__":
    main()
