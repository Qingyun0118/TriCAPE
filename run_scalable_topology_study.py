#!/usr/bin/env python3
"""Formal Scalability Evaluation of Polynomial IMSR Dynamic Multi-Hop Topology (Plan 2).

Evaluates three complementary pillars:
  Pillar A (Graph-Level Scaling Benchmark, K in {4, 5, 6, 8, 10, 12, 16, 20}):
    Compares Exact Cayley enumeration (K=4: 125 trees; K=5: 1,296 trees),
    IMSR (ScalableHysteresisTopology, O(I*K^3)), Dijkstra-SPT (O(K^2)), and
    Max-Spanning-Tree Kruskal (O(K^2 log K)) on 200 realistic fault instances per K.
    Reports wall-clock solve latency (ms), exact optimality gap & exact match rate,
    mean penalized utility J(T), relay load, and path reliability.

  Pillar B (K=4 Closed-Loop IMSR-vs-Exact Parity, 30 paired seeds 0-29):
    Evaluates `tridomain_topo_imsr` on 5 key static conditions (none, random_loss L2,
    burst_loss L2, single_link L2, multi_link L2, snr_drop L2 -> 6 conditions) +
    all 4 non-stationary compound stress conditions (10 x 30 = 300 episodes), paired
    against frozen `tridomain_topo_unified` (125-tree Exact) in
    `results/triloop/topology_unified_clean_test30/`.

  Pillar C (K=6 End-to-End Multi-Hop Closed-Loop Fault Evaluation, 15 paired seeds 0-14):
    Evaluates 5 methods (`fixed_base`, `heuristic_base`, `hyst_imsr_only`,
    `fixed_triloop`, `tridomain_topo_imsr`) on K=6 (16,807 spanning trees, where
    exact Cayley search is intractable) with proportional acoustic budget
    (13,500 B/s = 2.25 kB/s/AUV) and O(K) circulant-bounded causal control plane
    across 6 multi-hop conditions (none, random_loss L2, burst_loss L2,
    single_link L2, multi_link L2, and non-stationary joint + single_link L2).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from campe.config import SimConfig
from campe.evidence_codec import DEFAULT_EVIDENCE_CODEC
from campe.oracle_diagnosis import paired_seed_means, paired_t_summary
from campe.runtime import resolve_device, write_json
from campe.topology_network import FaultSpec, make_edges
from campe.tridomain_topology import (
    HysteresisConfig,
    ScalableHysteresisTopology,
    run_tridomain_topology_episode,
)
from run_tridomain_topology import NONSTAT_STRESS

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/triloop/scalable_topology_imsr"
TOPO_REF_DIR = ROOT / "results/triloop/topology_unified_clean_test30"

GRAPH_K_VALUES: Tuple[int, ...] = (4, 5, 6, 8, 10, 12, 16, 20)

PARITY_STATIC_CONDS: Tuple[Tuple[str, str, int], ...] = (
    ("source", "none", 1),
    ("source", "random_loss", 2),
    ("source", "burst_loss", 2),
    ("source", "single_link", 2),
    ("source", "multi_link", 2),
    ("source", "snr_drop", 2),
)

K6_CONDS: Tuple[Tuple[str, str, int], ...] = (
    ("source", "none", 1),
    ("source", "random_loss", 2),
    ("source", "burst_loss", 2),
    ("source", "single_link", 2),
    ("source", "multi_link", 2),
    ("joint", "single_link", 2),
)

K6_METHODS: Tuple[str, ...] = (
    "fixed_base",
    "heuristic_base",
    "hyst_imsr_only",
    "fixed_triloop",
    "tridomain_topo_imsr",
)


def _worker_init(precision: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(precision)


# ---------------------------------------------------------------------------
# Pillar A: Graph-Level Scaling Benchmark (K = 4 .. 20)
# ---------------------------------------------------------------------------
def _enumerate_all_parents(n_auv: int) -> List[Tuple[int, ...]]:
    """Enumerate all (K+1)^(K-1) rooted spanning trees on {0..K} for K <= 5."""
    n = n_auv + 1
    edges = make_edges(n_auv)
    n_edges = len(edges)
    trees: List[Tuple[int, ...]] = []
    for comb in combinations(range(n_edges), n_auv):
        uf = list(range(n))

        def find(x: int) -> int:
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        ok = True
        adj: List[List[int]] = [[] for _ in range(n)]
        for e_idx in comb:
            u, v = edges[e_idx]
            ru, rv = find(u), find(v)
            if ru == rv:
                ok = False
                break
            uf[ru] = rv
            adj[u].append(v)
            adj[v].append(u)
        if not ok:
            continue
        parent = [-1] * n
        visited = [False] * n
        visited[0] = True
        queue = [0]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for nxt in adj[u]:
                if not visited[nxt]:
                    visited[nxt] = True
                    parent[nxt] = u
                    queue.append(nxt)
        if len(queue) == n:
            trees.append(tuple(parent))
    return trees


def _max_spanning_tree_parent(solver: ScalableHysteresisTopology, q: np.ndarray) -> Tuple[int, ...]:
    """Kruskal Maximum Spanning Tree on q_e (standard MST baseline)."""
    n = solver.n_nodes
    uf = list(range(n))

    def find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    mask = np.zeros(solver.n_edges, dtype=np.float64)
    chosen = 0
    for idx in np.argsort(-q):
        u, v = solver.edges[int(idx)]
        ru, rv = find(u), find(v)
        if ru != rv:
            uf[ru] = rv
            mask[int(idx)] = 1.0
            chosen += 1
            if chosen == solver.n_auv:
                break
    return solver._parent_from_mask(mask)


def _sample_fault_instance(
    rng: np.random.Generator,
    solver: ScalableHysteresisTopology,
    regime: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Generate realistic causal link reliability q_e, AUV weights w_k, and previous tree T_{t-1}."""
    k = solver.n_auv
    q = rng.uniform(0.55, 0.96, size=solver.n_edges)
    # Apply fault regime to star or regional edges
    if regime == "single_link":
        cut = int(rng.integers(1, k + 1))
        q[solver._edge_mat[0, cut]] = rng.uniform(0.005, 0.04)
    elif regime == "multi_link":
        n_cut = max(2, min(k - 1, int(round(0.45 * k))))
        cuts = rng.choice(np.arange(1, k + 1), size=n_cut, replace=False)
        for c in cuts:
            q[solver._edge_mat[0, int(c)]] = rng.uniform(0.005, 0.04)
    elif regime == "snr_drop":
        n_deg = max(2, k // 2)
        degs = rng.choice(np.arange(1, k + 1), size=n_deg, replace=False)
        for d in degs:
            q[solver._edge_mat[0, int(d)]] *= rng.uniform(0.15, 0.45)
    elif regime == "random_loss":
        q *= rng.uniform(0.45, 0.95, size=solver.n_edges)
    q = np.clip(q, 0.005, 0.99)

    w = 1.0 + 0.45 * rng.uniform(0.0, 1.0, size=k) + 0.25 * rng.uniform(0.0, 1.0, size=k)

    # Half instances start from star, half from a previously detoured tree (tests incremental warm-start)
    if rng.random() < 0.5:
        prev_parent = solver.star_parent
    else:
        p = list(solver.star_parent)
        n_detour = max(1, k // 4)
        nodes = rng.choice(np.arange(1, k + 1), size=n_detour, replace=False)
        relays = [v for v in range(1, k + 1) if v not in set(nodes.tolist())]
        if relays:
            for nd in nodes:
                p[int(nd)] = int(rng.choice(relays))
        prev_parent = tuple(p)

    prev_mask = np.zeros(solver.n_edges, dtype=np.float64)
    for v in range(1, k + 1):
        prev_mask[solver._edge_mat[prev_parent[v], v]] = 1.0
    return q, w, prev_mask, prev_parent


def run_graph_scaling_benchmark(out_dir: Path, n_instances: int = 200) -> pd.DataFrame:
    """Benchmark IMSR vs Exact (K<=5), Dijkstra-SPT, and Max-ST across K = 4..20."""
    cfg = HysteresisConfig()
    regimes = ("single_link", "multi_link", "snr_drop", "random_loss")
    rows: List[Dict[str, Any]] = []

    for k in GRAPH_K_VALUES:
        solver = ScalableHysteresisTopology(seed=0, config=cfg, n_auv=k)
        rng = np.random.default_rng(20261127 + k * 97)
        exact_trees = _enumerate_all_parents(k) if k <= 5 else None
        cayley_count = (k + 1) ** (k - 1)

        lat_imsr: List[float] = []
        lat_exact: List[float] = []
        lat_spt: List[float] = []
        lat_mst: List[float] = []

        j_imsr: List[float] = []
        j_exact: List[float] = []
        j_spt: List[float] = []
        j_mst: List[float] = []

        exact_matches = 0
        opt_gaps: List[float] = []

        for idx in range(n_instances):
            regime = regimes[idx % len(regimes)]
            q, w, prev_mask, prev_parent = _sample_fault_instance(rng, solver, regime)
            w_sum = float(np.sum(w))

            # 1. IMSR (Ours)
            t0 = time.perf_counter()
            p_imsr, pen_imsr, _, _ = solver.solve_tree(q, w, prev_mask, prev_parent)
            lat_imsr.append((time.perf_counter() - t0) * 1000.0)
            j_imsr.append(pen_imsr)

            # 2. Pure Dijkstra-SPT
            t0 = time.perf_counter()
            p_spt = solver._dijkstra_spt(q, prev_mask)
            pen_spt, _, _ = solver.evaluate_parent(p_spt, q, w, w_sum, prev_mask)
            lat_spt.append((time.perf_counter() - t0) * 1000.0)
            j_spt.append(pen_spt)

            # 3. Max Spanning Tree (Kruskal)
            t0 = time.perf_counter()
            p_mst = _max_spanning_tree_parent(solver, q)
            pen_mst, _, _ = solver.evaluate_parent(p_mst, q, w, w_sum, prev_mask)
            lat_mst.append((time.perf_counter() - t0) * 1000.0)
            j_mst.append(pen_mst)

            # 4. Exact Cayley enumeration (feasible only for K <= 5)
            if exact_trees is not None:
                t0 = time.perf_counter()
                best_ex = -1e18
                for tp in exact_trees:
                    pen_tp, _, _ = solver.evaluate_parent(tp, q, w, w_sum, prev_mask)
                    if pen_tp > best_ex:
                        best_ex = pen_tp
                lat_exact.append((time.perf_counter() - t0) * 1000.0)
                j_exact.append(best_ex)
                gap = max(0.0, best_ex - pen_imsr)
                opt_gaps.append(gap)
                if gap <= 1e-9:
                    exact_matches += 1

        row: Dict[str, Any] = {
            "n_auv": k,
            "n_nodes": k + 1,
            "n_edges": solver.n_edges,
            "cayley_trees": float(cayley_count),
            "n_instances": n_instances,
            "imsr_ms_mean": float(np.mean(lat_imsr)),
            "imsr_ms_p95": float(np.quantile(lat_imsr, 0.95)),
            "spt_ms_mean": float(np.mean(lat_spt)),
            "mst_ms_mean": float(np.mean(lat_mst)),
            "exact_ms_mean": float(np.mean(lat_exact)) if lat_exact else float("nan"),
            "imsr_J_mean": float(np.mean(j_imsr)),
            "spt_J_mean": float(np.mean(j_spt)),
            "mst_J_mean": float(np.mean(j_mst)),
            "exact_J_mean": float(np.mean(j_exact)) if j_exact else float("nan"),
            "imsr_minus_spt_J": float(np.mean(np.array(j_imsr) - np.array(j_spt))),
            "imsr_minus_mst_J": float(np.mean(np.array(j_imsr) - np.array(j_mst))),
            "exact_match_rate": float(exact_matches / n_instances) if exact_trees is not None else float("nan"),
            "mean_opt_gap": float(np.mean(opt_gaps)) if opt_gaps else float("nan"),
            "max_opt_gap": float(np.max(opt_gaps)) if opt_gaps else float("nan"),
        }
        rows.append(row)
        ex_str = (
            f"Exact={row['exact_ms_mean']:6.2f}ms match={row['exact_match_rate']*100:5.1f}% gap={row['mean_opt_gap']:.2e}"
            if exact_trees is not None
            else f"Cayley={cayley_count:.2e} (intractable)"
        )
        print(
            f"  [Graph K={k:2d}] IMSR={row['imsr_ms_mean']:6.3f}ms (p95={row['imsr_ms_p95']:6.3f}ms) | "
            f"J: IMSR={row['imsr_J_mean']:.4f} SPT={row['spt_J_mean']:.4f} MST={row['mst_J_mean']:.4f} | {ex_str}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "graph_scaling_benchmark.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Pillars B & C: Closed-Loop Multi-Hop Batches
# ---------------------------------------------------------------------------
def _run_closed_loop_batch(
    args_tuple: Tuple[List[Tuple[int, float, str, str, str, int, int]], str]
) -> List[Dict[str, Any]]:
    jobs, device_name = args_tuple
    device = str(resolve_device(device_name))
    out: List[Dict[str, Any]] = []
    for n_auv, bandwidth, method_key, scenario, family, level, seed in jobs:
        cfg = SimConfig(n_auv=n_auv, total_bandwidth=bandwidth)
        fault = FaultSpec(family=family, level=level, start=45.0, duration=150.0)
        row = run_tridomain_topology_episode(
            ROOT,
            cfg,
            method_key,
            fault,
            seed,
            scenario=scenario,
            device=device,
            record=True,
            evidence_codec=DEFAULT_EVIDENCE_CODEC,
        )
        row["n_auv"] = int(n_auv)
        row["total_bandwidth"] = float(bandwidth)
        row["device"] = device
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--k6-seeds", type=int, default=15)
    parser.add_argument("--graph-instances", type=int, default=200)
    parser.add_argument("--graph-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("=== Pillar A: Graph-Level Scaling Benchmark (K = 4..20) ===", flush=True)
    graph_csv = out_dir / "graph_scaling_benchmark.csv"
    if not args.graph_only and graph_csv.is_file() and len(pd.read_csv(graph_csv)) == len(GRAPH_K_VALUES):
        graph_df = pd.read_csv(graph_csv)
        print(f"[reuse] Pillar A graph scaling benchmark ({len(graph_df)} K values)", flush=True)
    else:
        graph_df = run_graph_scaling_benchmark(out_dir, n_instances=args.graph_instances)
    if args.graph_only:
        return

    mp_ctx = multiprocessing.get_context("spawn")
    n_chunks = max(args.workers * 2, 8)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(args.precision,),
    ) as ex:
        # Pillar B: K=4 IMSR vs Exact Parity (30 seeds x 10 conditions = 300 eps)
        parity_csv = out_dir / "k4_imsr_parity.csv"
        parity_conds = list(PARITY_STATIC_CONDS) + list(NONSTAT_STRESS)
        parity_jobs = [
            (4, 9000.0, "tridomain_topo_imsr", sc, fam, lvl, sd)
            for sc, fam, lvl in parity_conds
            for sd in range(30)
        ]
        if parity_csv.is_file() and len(pd.read_csv(parity_csv)) == len(parity_jobs):
            parity_df = pd.read_csv(parity_csv)
            print(f"[reuse] Pillar B K=4 IMSR parity: {len(parity_df)} eps", flush=True)
        else:
            t1 = time.perf_counter()
            chunks = [parity_jobs[i::n_chunks] for i in range(n_chunks) if parity_jobs[i::n_chunks]]
            rows_b: List[Dict[str, Any]] = []
            for part in ex.map(_run_closed_loop_batch, [(ch, args.device) for ch in chunks]):
                rows_b.extend(part)
            parity_df = pd.DataFrame(rows_b)
            parity_df.to_csv(parity_csv, index=False)
            print(f"[done] Pillar B K=4 IMSR parity: {len(parity_df)} eps in {time.perf_counter()-t1:.1f}s", flush=True)

        # Pillar C: K=6 End-to-End Multi-Hop Closed-Loop Fault Evaluation
        k6_csv = out_dir / "k6_multihop_metrics.csv"
        k6_jobs = [
            (6, 13500.0, m_key, sc, fam, lvl, sd)
            for m_key in K6_METHODS
            for sc, fam, lvl in K6_CONDS
            for sd in range(args.k6_seeds)
        ]
        if k6_csv.is_file() and len(pd.read_csv(k6_csv)) == len(k6_jobs):
            k6_df = pd.read_csv(k6_csv)
            print(f"[reuse] Pillar C K=6 multi-hop: {len(k6_df)} eps", flush=True)
        else:
            t2 = time.perf_counter()
            chunks = [k6_jobs[i::n_chunks] for i in range(n_chunks) if k6_jobs[i::n_chunks]]
            rows_c: List[Dict[str, Any]] = []
            for part in ex.map(_run_closed_loop_batch, [(ch, args.device) for ch in chunks]):
                rows_c.extend(part)
            k6_df = pd.DataFrame(rows_c)
            k6_df.to_csv(k6_csv, index=False)
            print(f"[done] Pillar C K=6 multi-hop: {len(k6_df)} eps in {time.perf_counter()-t2:.1f}s", flush=True)

        # Pillar C2: K=6 Tree-Broadcast Evidence Dissemination (same 6 conds x k6_seeds)
        k6_bcast_csv = out_dir / "k6_multihop_bcast_metrics.csv"
        k6_bcast_jobs = [
            (6, 13500.0, "tridomain_topo_imsr_bcast", sc, fam, lvl, sd)
            for sc, fam, lvl in K6_CONDS
            for sd in range(args.k6_seeds)
        ]
        if k6_bcast_csv.is_file() and len(pd.read_csv(k6_bcast_csv)) == len(k6_bcast_jobs):
            k6_bcast_df = pd.read_csv(k6_bcast_csv)
            print(f"[reuse] Pillar C2 K=6 tree-broadcast: {len(k6_bcast_df)} eps", flush=True)
        else:
            t3 = time.perf_counter()
            chunks = [k6_bcast_jobs[i::n_chunks] for i in range(n_chunks) if k6_bcast_jobs[i::n_chunks]]
            rows_c2: List[Dict[str, Any]] = []
            for part in ex.map(_run_closed_loop_batch, [(ch, args.device) for ch in chunks]):
                rows_c2.extend(part)
            k6_bcast_df = pd.DataFrame(rows_c2)
            k6_bcast_df.to_csv(k6_bcast_csv, index=False)
            print(f"[done] Pillar C2 K=6 tree-broadcast: {len(k6_bcast_df)} eps in {time.perf_counter()-t3:.1f}s", flush=True)
        k6_all_df = pd.concat([k6_df, k6_bcast_df], ignore_index=True)

    # Summarize Pillar B vs frozen 125-tree Exact
    ref_main = pd.read_csv(TOPO_REF_DIR / "metrics_main19.csv")
    ref_ns = pd.read_csv(TOPO_REF_DIR / "metrics_nonstationary.csv")
    ref_u_static = ref_main[ref_main["topo_method"] == "tridomain_topo_unified"]
    ref_u_ns = ref_ns[ref_ns["topo_method"] == "tridomain_topo_unified"]

    par_static = parity_df[parity_df["scenario"] == "source"]
    par_ns = parity_df[parity_df["scenario"] != "source"]

    # Match exact static conditions
    static_keys = {(fam, lvl) for _, fam, lvl in PARITY_STATIC_CONDS}
    ref_u_static_sub = ref_u_static[
        ref_u_static.apply(lambda r: (r["fault_family"], int(r["level"])) in static_keys, axis=1)
    ]

    summary: Dict[str, Any] = {"wall_sec": time.perf_counter() - t0, "k4_parity": {}, "k6_overall": {}, "k6_paired": {}}
    eval_metrics = ["formation_score", "capture_success_medium", "aoi_online_mean", "switches_per_minute", "delivery_ratio"]

    for tag, imsr_sub, exact_sub, grp_cols in [
        ("static_6cond", par_static, ref_u_static_sub, ("fault_family", "level")),
        ("nonstat_4cond", par_ns, ref_u_ns, ("scenario", "fault_family", "level")),
    ]:
        a_s, b_s = paired_seed_means(imsr_sub, exact_sub, eval_metrics, grp_cols)
        summary["k4_parity"][tag] = {}
        print(f"\n=== Pillar B K=4 Parity ({tag}, 30 seeds): IMSR vs 125-Tree Exact ===")
        for m in eval_metrics:
            d = paired_t_summary((a_s[m] - b_s[m]).to_numpy(dtype=np.float64))
            summary["k4_parity"][tag][m] = {
                "imsr": float(a_s[m].mean()),
                "exact_125": float(b_s[m].mean()),
                "diff": d,
            }
            print(f"  {m:22s}: IMSR={a_s[m].mean():.4f}  Exact={b_s[m].mean():.4f}  "
                  f"Δ={d['mean']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}] p={d['p_value']:.4g}")

    # Summarize Pillar C + C2: K=6 end-to-end multi-hop (including Tree-Broadcast)
    all_k6_methods = K6_METHODS + ("tridomain_topo_imsr_bcast",)
    print(f"\n=== Pillar C K=6 End-to-End Multi-Hop Overall (6 conds x {args.k6_seeds} seeds) ===")
    for m_key in all_k6_methods:
        sub = k6_all_df[k6_all_df["topo_method"] == m_key]
        seed_df = sub.groupby("seed")[eval_metrics + ["during_fault_score_mean", "capacity_rejects"]].mean()
        summary["k6_overall"][m_key] = {c: float(seed_df[c].mean()) for c in seed_df.columns}
        print(
            f"  {m_key:26s}: sc={seed_df['formation_score'].mean():.4f} "
            f"dur={seed_df['during_fault_score_mean'].mean():.4f} "
            f"med={seed_df['capture_success_medium'].mean()*100:5.1f}% "
            f"aoi={seed_df['aoi_online_mean'].mean():.3f}s "
            f"pdr={seed_df['delivery_ratio'].mean()*100:5.2f}% "
            f"sw/m={seed_df['switches_per_minute'].mean():5.2f} "
            f"cap_rej={seed_df['capacity_rejects'].mean():5.1f}"
        )

    summary["k6_bcast_paired"] = {}
    for champ_key, store_key in [("tridomain_topo_imsr", "k6_paired"), ("tridomain_topo_imsr_bcast", "k6_bcast_paired")]:
        print(f"\n=== Pillar C K=6 Paired Comparisons ({champ_key} - ref) ===")
        u6 = k6_all_df[k6_all_df["topo_method"] == champ_key]
        refs = ("fixed_base", "heuristic_base", "fixed_triloop", "hyst_imsr_only") + (
            ("tridomain_topo_imsr",) if champ_key == "tridomain_topo_imsr_bcast" else ()
        )
        for ref_m in refs:
            r6 = k6_all_df[k6_all_df["topo_method"] == ref_m]
            u_s, r_s = paired_seed_means(u6, r6, eval_metrics, ("scenario", "fault_family", "level"))
            summary[store_key][ref_m] = {}
            for m in ("formation_score", "capture_success_medium", "aoi_online_mean", "switches_per_minute"):
                d = paired_t_summary((u_s[m] - r_s[m]).to_numpy(dtype=np.float64))
                summary[store_key][ref_m][m] = d
            ds = summary[store_key][ref_m]["formation_score"]
            dc = summary[store_key][ref_m]["capture_success_medium"]
            da = summary[store_key][ref_m]["aoi_online_mean"]
            print(
                f"  vs {ref_m:22s}: Δscore={ds['mean']:+.4f} [{ds['ci_low']:+.4f},{ds['ci_high']:+.4f}] (p={ds['p_value']:.3g}) | "
                f"Δmed={dc['mean']*100:+5.1f}pp (p={dc['p_value']:.3g}) | ΔAoI={da['mean']:+.3f}s"
            )

    print("\n=== Pillar C K=6 Per-Condition Score / Med-Capture / AoI / Sw/min ===")
    for sc, fam, lvl in K6_CONDS:
        print(f"  [{sc} + {fam} L{lvl}]")
        for m_key in all_k6_methods:
            sub = k6_all_df[(k6_all_df["scenario"]==sc) & (k6_all_df["fault_family"]==fam) & (k6_all_df["level"]==lvl) & (k6_all_df["topo_method"]==m_key)]
            print(f"    {m_key:26s}: sc={sub['formation_score'].mean():.4f} med={sub['capture_success_medium'].mean()*100:5.1f}% "
                  f"aoi={sub['aoi_online_mean'].mean():.2f}s sw/m={sub['switches_per_minute'].mean():5.2f} "
                  f"cap_rej={sub['capacity_rejects'].mean():5.1f} ac_ok={sub['acoustic_budget_ok'].mean()*100:.0f}%")

    def _sanitize(obj: Any) -> Any:
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    write_json(out_dir / "summary.json", _sanitize(summary))


if __name__ == "__main__":
    main()
