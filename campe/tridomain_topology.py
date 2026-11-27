"""Unified Tri-Domain Closed-Loop + Hysteresis Need-Driven Dynamic Multi-Hop Topology (Priority 3).

Combines:
  1. HysteresisNeedTopology: Exact 125-spanning-tree causal optimizer with
     uplink-liveness soft-vs-hard discrimination, hop airtime efficiency,
     AUV decision-need weighting (n_k), edge-edit switching penalty,
     hysteresis margin, and minimum dwell hold to suppress soft-fault chatter
     while preserving rapid hard-link detouring.
  2. TriDomainTopologyEnv: Subclasses TopologyEnv (zero edits to any baseline
     or topology_* module) to connect CrossDomainFusionHub (Channels S+A+B+C),
     TriLoopController, 3D anti-chatter DecisionValueUAVPlanner, and
     topology-aware USV mobility directly onto the causal multi-hop
     AcousticNetwork (9000 B/s half-duplex, 20/80 management/data split).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from itertools import combinations
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import DomainConfig, SimConfig, ideal_gap
from .evidence_codec import (
    DEFAULT_EVIDENCE_CODEC,
    EVIDENCE_CODECS,
    decode_evidence,
    decode_needs_bytes,
    encode_evidence,
    encode_needs_bytes,
    evidence_packet_bytes,
)
from .experiment import _capture_profiles, _domain_for, checkpoint_path
from .policy import AdaptiveController
from .topology_environment import TopologyConfig, TopologyEnv
from .topology_network import FaultSpec, make_edges
from .topology_policy import EDGES, STAR_EDGES, FixedTopology, HeuristicTopology, PPOTopology, RandomTopology, make_star_edges
from .topology_report import analyze_episode
from .tridomain_fusion import CausalEvidence, CrossDomainFusionHub
from .tridomain_loop import (
    EVIDENCE_MIN_RECEIVERS,
    EVIDENCE_PACKET_BYTES,
    NEED_PACKET_BYTES,
    TRI_METHODS,
    DecisionNeeds,
    DecisionValueUAVPlanner,
    TriLoopController,
    _advance_stale_evidence,
    _evidence_packet,
    compute_auv_decision_needs,
    merge_usv_local_needs,
)


_EDGE_TO_IDX: Dict[Tuple[int, int], int] = {edge: i for i, edge in enumerate(EDGES)}


def _build_spanning_trees() -> Tuple[
    Tuple[Tuple[Tuple[int, int], ...], ...],
    np.ndarray,
    Tuple[Tuple[Tuple[int, ...], ...], ...],
    np.ndarray,
    np.ndarray,
    int,
]:
    """Enumerate all 5^(5-2) = 125 labeled spanning trees on {0, 1, 2, 3, 4}."""
    trees_edges: List[Tuple[Tuple[int, int], ...]] = []
    masks: List[np.ndarray] = []
    paths_all: List[Tuple[Tuple[int, ...], ...]] = []
    hops_all: List[np.ndarray] = []
    relay_pen_all: List[float] = []
    star_idx = -1

    for comb in combinations(range(10), 4):
        parent = list(range(5))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ok = True
        adj: List[List[Tuple[int, int]]] = [[] for _ in range(5)]
        for e_idx in comb:
            u, v = EDGES[e_idx]
            ru, rv = find(u), find(v)
            if ru == rv:
                ok = False
                break
            parent[ru] = rv
            adj[u].append((v, e_idx))
            adj[v].append((u, e_idx))
        if not ok:
            continue

        # BFS from USV (node 0) to get unique edge path to each AUV (nodes 1..4).
        bfs_paths: Dict[int, Tuple[int, ...]] = {0: ()}
        bfs_nodes: Dict[int, Tuple[int, ...]] = {0: (0,)}
        queue = [0]
        while queue:
            cur = queue.pop(0)
            for nxt, e_idx in adj[cur]:
                if nxt not in bfs_paths:
                    bfs_paths[nxt] = bfs_paths[cur] + (e_idx,)
                    bfs_nodes[nxt] = bfs_nodes[cur] + (nxt,)
                    queue.append(nxt)
        if len(bfs_paths) != 5:
            continue

        edges_tuple = tuple(EDGES[e_idx] for e_idx in comb)
        mask = np.zeros(10, dtype=np.float64)
        mask[list(comb)] = 1.0
        auv_paths = tuple(bfs_paths[node] for node in range(1, 5))
        hops = np.array([len(p) for p in auv_paths], dtype=np.int64)

        # Count how many downstream AUVs each intermediate AUV relays (load concentration penalty).
        relay_counts = np.zeros(5, dtype=np.float64)
        for node in range(1, 5):
            for intermediate in bfs_nodes[node][1:-1]:
                relay_counts[intermediate] += 1.0
        relay_pen = float(np.sum(np.maximum(0.0, relay_counts[1:] - 1.0) ** 2))

        if edges_tuple == STAR_EDGES:
            star_idx = len(trees_edges)
        trees_edges.append(edges_tuple)
        masks.append(mask)
        paths_all.append(auv_paths)
        hops_all.append(hops)
        relay_pen_all.append(relay_pen)

    assert len(trees_edges) == 125 and star_idx >= 0
    return (
        tuple(trees_edges),
        np.asarray(masks, dtype=np.float64),
        tuple(paths_all),
        np.asarray(hops_all, dtype=np.int64),
        np.asarray(relay_pen_all, dtype=np.float64),
        star_idx,
    )


_TREE_EDGES, _TREE_MASKS, _TREE_PATHS, _TREE_HOPS, _TREE_RELAY_PEN, _STAR_TREE_IDX = _build_spanning_trees()


@dataclass(frozen=True)
class HysteresisConfig:
    hop_efficiency: float = 0.86
    edit_penalty: float = 0.032
    hysteresis_margin: float = 0.055
    min_dwell_s: float = 4.5
    emergency_dwell_s: float = 2.0
    need_weight: float = 0.45
    relay_load_penalty: float = 0.012
    decision_period: float = 1.0


class HysteresisNeedTopology:
    """Strictly causal 125-tree optimizer with soft-vs-hard discrimination and hysteresis hold."""

    def __init__(self, seed: int = 0, config: Optional[HysteresisConfig] = None):
        self.config = config or HysteresisConfig()
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._tick = 0
        self._last_switch_time = -1e9
        self._current_tree_idx = _STAR_TREE_IDX
        self._initialized = False

    def _estimate_link_reliability(self, state: Mapping[str, Any], now: float) -> np.ndarray:
        """Causal per-edge delivery probability q_e in [0, 1] from arrived probes & uplink AoI."""
        edge_success = np.clip(np.asarray(state["edge_success"], dtype=np.float64), 0.0, 1.0)
        edge_age = np.asarray(state["edge_age"], dtype=np.float64)
        edge_seen = np.asarray(state["edge_seen"], dtype=np.float64)
        aoi = np.asarray(state["aoi"], dtype=np.float64)
        prev = np.asarray(state["previous_edges"], dtype=np.float64)

        q = np.zeros(10, dtype=np.float64)
        for e in range(10):
            seen = np.isfinite(edge_seen[e]) and edge_seen[e] >= 0.0
            age = float(edge_age[e]) if np.isfinite(edge_age[e]) else 1e6
            if not seen:
                # Startup prior on star edges before first discovery returns (~0-2 s).
                if now < 3.0 and EDGES[e][0] == 0:
                    q[e] = 0.85
                else:
                    q[e] = 0.02
                continue

            fresh = 1.0 if age <= 2.5 else math.exp(-(age - 2.5) / 2.0)
            qe = float(edge_success[e]) * fresh

            # Direct star edge (0, k+1) currently installed: cross-check with causal uplink AoI.
            u, v = EDGES[e]
            if u == 0 and prev[e] > 0.5:
                k = v - 1
                node_aoi = float(aoi[k])
                if node_aoi <= 2.5:
                    # Recent uplink delivery proves this direct link is physically alive (soft loss, not cut).
                    qe = max(qe, 0.62 * math.exp(-node_aoi / 3.2))
                elif node_aoi >= 3.2 and age >= 3.2:
                    # Both data uplinks and probes failed consecutively -> hard outage collapse.
                    outage_dur = min(node_aoi, age) - 3.0
                    qe *= math.exp(-outage_dur / 1.4)
            q[e] = float(np.clip(qe, 0.005, 0.99))
        return q

    def decide(self, state: Mapping[str, Any]) -> List[Tuple[int, int]]:
        cfg = self.config
        now = float(state["now"]) if "now" in state else self._tick * cfg.decision_period
        self._tick += 1

        prev = np.asarray(state["previous_edges"], dtype=np.float64)
        if not self._initialized or float(np.sum(prev)) < 0.5:
            self._initialized = True
            self._current_tree_idx = _STAR_TREE_IDX
            self._last_switch_time = now
            return list(STAR_EDGES)

        # Match current tree index if previous_edges matches a spanning tree.
        cur_idx = self._current_tree_idx
        if not np.allclose(_TREE_MASKS[cur_idx], prev, atol=0.1):
            dists = np.sum(np.abs(_TREE_MASKS - prev[None, :]), axis=1)
            cur_idx = int(np.argmin(dists))
            self._current_tree_idx = cur_idx

        q = self._estimate_link_reliability(state, now)
        aoi = np.asarray(state["aoi"], dtype=np.float64)
        raw_needs = state.get("auv_needs", None)
        if raw_needs is not None and len(raw_needs) == 4:
            need_vec = np.clip(np.asarray(raw_needs, dtype=np.float64), 0.0, 1.0)
        else:
            need_vec = np.zeros(4, dtype=np.float64)

        aoi_urg = np.clip((aoi - 2.0) / 6.0, 0.0, 1.0)
        auv_weights = 1.0 + cfg.need_weight * need_vec + 0.25 * aoi_urg
        w_sum = float(np.sum(auv_weights))

        # Exact evaluation across all 125 spanning trees.
        rel_mat = np.empty((125, 4), dtype=np.float64)
        eff_mat = np.empty((125, 4), dtype=np.float64)
        for m in range(125):
            paths = _TREE_PATHS[m]
            hops = _TREE_HOPS[m]
            for k in range(4):
                p_rel = 1.0
                for e_idx in paths[k]:
                    p_rel *= q[e_idx]
                rel_mat[m, k] = p_rel
                eff_mat[m, k] = (cfg.hop_efficiency ** (int(hops[k]) - 1)) * p_rel

        utilities = (eff_mat @ auv_weights) / w_sum - cfg.relay_load_penalty * _TREE_RELAY_PEN
        swaps = 0.5 * np.sum(np.abs(_TREE_MASKS - prev[None, :]), axis=1)
        penalized = utilities - cfg.edit_penalty * swaps

        best_idx = int(np.argmax(penalized))
        cur_util = float(utilities[cur_idx])
        best_pen = float(penalized[best_idx])
        net_gain = best_pen - cur_util

        if best_idx == cur_idx or net_gain <= cfg.hysteresis_margin:
            return list(_TREE_EDGES[cur_idx])

        since_switch = now - self._last_switch_time
        # Emergency override: a node suffered sustained hard outage & candidate provides strong rescue.
        edge_age = np.asarray(state["edge_age"], dtype=np.float64)
        emergency = False
        for k in range(4):
            star_e = _EDGE_TO_IDX[(0, k + 1)]
            star_age = float(edge_age[star_e]) if np.isfinite(edge_age[star_e]) else 1e6
            if aoi[k] >= 3.2 and star_age >= 3.2 and (rel_mat[best_idx, k] - rel_mat[cur_idx, k]) >= 0.28:
                emergency = True
                break

        required_dwell = cfg.emergency_dwell_s if emergency else cfg.min_dwell_s
        if since_switch < required_dwell - 1e-9:
            return list(_TREE_EDGES[cur_idx])

        self._current_tree_idx = best_idx
        self._last_switch_time = now
        return list(_TREE_EDGES[best_idx])


class ScalableHysteresisTopology:
    """Polynomial O(I * K^3) Incremental Multi-Start Re-parenting (IMSR) topology optimizer.

    Replaces Cayley O((K+1)^(K-1) * K) exhaustive spanning-tree enumeration with a
    strictly causal, deterministic, training-free combinatorial optimizer that works for
    arbitrary team size K >= 2 while optimizing the EXACT same objective J(T) and
    preserving the exact same hysteresis & dwell-time stability guarantees:
      1. Five O(K^2) deterministic seed trees:
         - T_prev: currently installed spanning tree (zero-edit incremental warm start)
         - T_star: direct star tree (fast recovery anchor once faults clear)
         - T_SPT: exact Dijkstra Shortest-Path Tree on w_e = -ln(q_e) - ln(eta)
                  (globally exact for the primary path-reliability term!)
         - T_SPT-sw: switching-biased Dijkstra SPT favoring edges already in T_prev
         - T_SPT-load: relay-load-aware greedy Dijkstra avoiding single-relay bottlenecks
      2. Steepest-ascent 1-opt legal re-parenting from each unique seed:
         re-assigns any AUV v in {1..K} to any parent u not in subtree(v), which
         mathematically guarantees a valid cycle-free spanning tree in O(1) bitmask
         check without union-find overhead.
      3. Exact same hysteresis margin (delta_hyst), edit penalty (c_sw), and
         minimum/emergency dwell holds as HysteresisNeedTopology (Proposition 3 holds
         identically for any K >= 2).
    """

    def __init__(self, seed: int = 0, config: Optional[HysteresisConfig] = None, n_auv: int = 4):
        self.config = config or HysteresisConfig()
        self.n_auv = int(n_auv)
        self._setup_graph(self.n_auv)
        self.reset(seed)

    def _setup_graph(self, n_auv: int) -> None:
        self.n_auv = int(n_auv)
        self.n_nodes = self.n_auv + 1
        self.edges = make_edges(self.n_auv)
        self.n_edges = len(self.edges)
        self.star_edges = make_star_edges(self.n_auv)
        self.star_parent = (-1,) + (0,) * self.n_auv
        self._edge_mat = np.full((self.n_nodes, self.n_nodes), -1, dtype=np.int64)
        for idx, (u, v) in enumerate(self.edges):
            self._edge_mat[u, v] = idx
            self._edge_mat[v, u] = idx
        self._hop_pow = np.array(
            [self.config.hop_efficiency ** h for h in range(self.n_nodes)], dtype=np.float64
        )
        # Scale-invariant barrier normalization (exact 1.0 at K=4; prevents 1/K utility dilution at large K).
        scale = 4.0 / float(self.n_auv)
        self._edit_pen_scaled = self.config.edit_penalty * scale
        self._relay_pen_scaled = self.config.relay_load_penalty * scale
        self._hyst_margin_scaled = self.config.hysteresis_margin * scale

    def reset(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._tick = 0
        self._last_switch_time = -1e9
        self._current_parent: Tuple[int, ...] = self.star_parent
        self._initialized = False

    def _estimate_link_reliability(self, state: Mapping[str, Any], now: float) -> np.ndarray:
        """Causal per-edge delivery probability q_e in [0, 1] generalized to arbitrary K."""
        edge_success = np.clip(np.asarray(state["edge_success"], dtype=np.float64), 0.0, 1.0)
        edge_age = np.asarray(state["edge_age"], dtype=np.float64)
        edge_seen = np.asarray(state["edge_seen"], dtype=np.float64)
        aoi = np.asarray(state["aoi"], dtype=np.float64)
        prev = np.asarray(state["previous_edges"], dtype=np.float64)

        fresh_win = 4.5 if self.n_auv > 4 else 2.5
        outage_win = 4.2 if self.n_auv > 4 else 3.2
        q = np.zeros(self.n_edges, dtype=np.float64)
        for e, (u, v) in enumerate(self.edges):
            seen = np.isfinite(edge_seen[e]) and edge_seen[e] >= 0.0
            age = float(edge_age[e]) if np.isfinite(edge_age[e]) else 1e6
            if not seen:
                q[e] = 0.85 if (now < 3.0 and u == 0) else 0.02
                continue
            fresh = 1.0 if age <= fresh_win else math.exp(-(age - fresh_win) / 2.0)
            qe = float(edge_success[e]) * fresh
            if u == 0 and prev[e] > 0.5:
                k = v - 1
                node_aoi = float(aoi[k])
                if node_aoi <= 2.5:
                    qe = max(qe, 0.62 * math.exp(-node_aoi / 3.2))
                elif node_aoi >= outage_win and age >= outage_win:
                    outage_dur = min(node_aoi, age) - (outage_win - 0.2)
                    qe *= math.exp(-outage_dur / 1.4)
            q[e] = float(np.clip(qe, 0.005, 0.99))
        return q

    def _parent_from_mask(self, mask: np.ndarray) -> Tuple[int, ...]:
        """Extract rooted spanning-tree parent tuple via BFS from USV (0); fallback to star."""
        adj: List[List[int]] = [[] for _ in range(self.n_nodes)]
        for idx, (u, v) in enumerate(self.edges):
            if mask[idx] > 0.5:
                adj[u].append(v)
                adj[v].append(u)
        parent = [-1] * self.n_nodes
        visited = [False] * self.n_nodes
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
        if len(queue) == self.n_nodes:
            return tuple(parent)
        return self.star_parent

    def parent_to_edges(self, parent: Sequence[int]) -> List[Tuple[int, int]]:
        edges = []
        for v in range(1, self.n_nodes):
            u = int(parent[v])
            edges.append((u, v) if u < v else (v, u))
        edges.sort()
        return edges

    def evaluate_parent(
        self,
        parent: Sequence[int],
        q: np.ndarray,
        auv_weights: np.ndarray,
        w_sum: float,
        prev_mask: np.ndarray,
    ) -> Tuple[float, float, np.ndarray]:
        """Evaluate (penalized_utility, raw_utility, path_rel[1..K]) in O(K)."""
        n = self.n_nodes
        edge_mat = self._edge_mat
        hop_pow = self._hop_pow
        children: List[List[int]] = [[] for _ in range(n)]
        shared = 0
        for v in range(1, n):
            p = parent[v]
            children[p].append(v)
            if prev_mask[edge_mat[p, v]] > 0.5:
                shared += 1

        order = [0]
        hops = [0] * n
        rel = [1.0] * n
        weighted_eff = 0.0
        head = 0
        while head < len(order):
            u = order[head]
            head += 1
            hu = hops[u]
            ru = rel[u]
            for c in children[u]:
                hc = hu + 1
                rc = ru * float(q[edge_mat[u, c]])
                hops[c] = hc
                rel[c] = rc
                weighted_eff += hop_pow[hc - 1] * rc * float(auv_weights[c - 1])
                order.append(c)

        desc = [0] * n
        for u in reversed(order):
            s = 0
            for c in children[u]:
                s += 1 + desc[c]
            desc[u] = s
        relay_pen = 0.0
        for v in range(1, n):
            d = desc[v]
            if d > 1:
                dm = float(d - 1)
                relay_pen += dm * dm

        raw_util = weighted_eff / w_sum - self._relay_pen_scaled * relay_pen
        swaps = self.n_auv - shared
        pen_util = raw_util - self._edit_pen_scaled * float(swaps)
        return pen_util, raw_util, np.array(rel[1:], dtype=np.float64)

    def _dijkstra_spt(
        self,
        q: np.ndarray,
        prev_mask: np.ndarray,
        *,
        sw_bonus: float = 0.0,
        load_surcharge: float = 0.0,
    ) -> Tuple[int, ...]:
        """O(K^2) exact / biased Dijkstra Shortest-Path Tree from USV root 0."""
        n = self.n_nodes
        edge_mat = self._edge_mat
        neg_log_eta = -math.log(max(self.config.hop_efficiency, 1e-6))
        dist = [math.inf] * n
        parent = [-1] * n
        used = [False] * n
        out_deg = [0] * n
        dist[0] = 0.0

        for _ in range(n):
            u = -1
            best_d = math.inf
            for cand in range(n):
                if not used[cand] and dist[cand] < best_d:
                    best_d = dist[cand]
                    u = cand
            if u < 0:
                break
            used[u] = True
            if parent[u] >= 0:
                out_deg[parent[u]] += 1
            extra_u = load_surcharge * (2 * out_deg[u] + 1) if (load_surcharge > 0.0 and u >= 1) else 0.0
            for v in range(1, n):
                if used[v]:
                    continue
                e_idx = int(edge_mat[u, v])
                w = -math.log(max(float(q[e_idx]), 1e-6)) + neg_log_eta + extra_u
                if sw_bonus > 0.0 and prev_mask[e_idx] > 0.5:
                    w = max(1e-6, w - sw_bonus)
                nd = best_d + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u

        for v in range(1, n):
            if parent[v] < 0:
                parent[v] = 0
        return tuple(parent)

    def _subtree_bitmasks(self, parent: Sequence[int]) -> List[int]:
        """Compute O(1)-query subtree membership bitmasks for every node in O(K)."""
        n = self.n_nodes
        children: List[List[int]] = [[] for _ in range(n)]
        for v in range(1, n):
            children[parent[v]].append(v)
        order = [0]
        head = 0
        while head < len(order):
            u = order[head]
            head += 1
            order.extend(children[u])
        masks = [0] * n
        for u in reversed(order):
            m = 1 << u
            for c in children[u]:
                m |= masks[c]
            masks[u] = m
        return masks

    def _local_reparent_ascent(
        self,
        init_parent: Tuple[int, ...],
        q: np.ndarray,
        auv_weights: np.ndarray,
        w_sum: float,
        prev_mask: np.ndarray,
    ) -> Tuple[Tuple[int, ...], float, float, np.ndarray]:
        """Steepest-ascent 1-opt legal re-parenting preserving spanning-tree feasibility."""
        cur = list(init_parent)
        cur_pen, cur_raw, cur_rel = self.evaluate_parent(cur, q, auv_weights, w_sum, prev_mask)
        n = self.n_nodes
        max_iters = max(8, 2 * self.n_auv)

        for _ in range(max_iters):
            sub_masks = self._subtree_bitmasks(cur)
            best_pen = cur_pen
            best_raw = cur_raw
            best_rel = cur_rel
            best_move: Optional[Tuple[int, int]] = None

            for v in range(1, n):
                old_p = cur[v]
                vmask = sub_masks[v]
                for u in range(n):
                    if u == old_p or ((vmask >> u) & 1):
                        continue
                    cur[v] = u
                    cand_pen, cand_raw, cand_rel = self.evaluate_parent(cur, q, auv_weights, w_sum, prev_mask)
                    if cand_pen > best_pen + 1e-12:
                        best_pen = cand_pen
                        best_raw = cand_raw
                        best_rel = cand_rel
                        best_move = (v, u)
                cur[v] = old_p

            if best_move is None:
                break
            cur[best_move[0]] = best_move[1]
            cur_pen, cur_raw, cur_rel = best_pen, best_raw, best_rel

        return tuple(cur), cur_pen, cur_raw, cur_rel

    def solve_tree(
        self,
        q: np.ndarray,
        auv_weights: np.ndarray,
        prev_mask: np.ndarray,
        cur_parent: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[Tuple[int, ...], float, float, np.ndarray]:
        """Find high-utility spanning tree in polynomial O(I * K^3) time via IMSR."""
        w_sum = float(np.sum(auv_weights))
        if cur_parent is None:
            cur_parent = self._parent_from_mask(prev_mask)

        sw_bonus = 0.5 * self._edit_pen_scaled * float(self.n_auv)
        load_surcharge = 2.0 * self._relay_pen_scaled * float(self.n_auv)
        seeds = [
            cur_parent,
            self.star_parent,
            self._dijkstra_spt(q, prev_mask),
            self._dijkstra_spt(q, prev_mask, sw_bonus=sw_bonus),
            self._dijkstra_spt(q, prev_mask, sw_bonus=0.5 * sw_bonus, load_surcharge=load_surcharge),
        ]

        seen_seeds: set[Tuple[int, ...]] = set()
        best_parent = cur_parent
        best_pen, best_raw, best_rel = self.evaluate_parent(cur_parent, q, auv_weights, w_sum, prev_mask)
        for seed_p in seeds:
            if seed_p in seen_seeds:
                continue
            seen_seeds.add(seed_p)
            cand_p, cand_pen, cand_raw, cand_rel = self._local_reparent_ascent(
                seed_p, q, auv_weights, w_sum, prev_mask
            )
            if cand_pen > best_pen + 1e-12:
                best_parent, best_pen, best_raw, best_rel = cand_p, cand_pen, cand_raw, cand_rel
        return best_parent, best_pen, best_raw, best_rel

    def decide(self, state: Mapping[str, Any]) -> List[Tuple[int, int]]:
        aoi = np.asarray(state["aoi"], dtype=np.float64)
        if len(aoi) != self.n_auv:
            self._setup_graph(len(aoi))
            self._current_parent = self.star_parent
            self._initialized = False

        cfg = self.config
        now = float(state["now"]) if "now" in state else self._tick * cfg.decision_period
        self._tick += 1

        prev = np.asarray(state["previous_edges"], dtype=np.float64)
        if not self._initialized or float(np.sum(prev)) < 0.5:
            self._initialized = True
            self._current_parent = self.star_parent
            self._last_switch_time = now
            return list(self.star_edges)

        cur_parent = self._parent_from_mask(prev)
        self._current_parent = cur_parent

        q = self._estimate_link_reliability(state, now)
        raw_needs = state.get("auv_needs", None)
        if raw_needs is not None and len(raw_needs) == self.n_auv:
            need_vec = np.clip(np.asarray(raw_needs, dtype=np.float64), 0.0, 1.0)
        else:
            need_vec = np.zeros(self.n_auv, dtype=np.float64)

        aoi_urg = np.clip((aoi - 2.0) / 6.0, 0.0, 1.0)
        auv_weights = 1.0 + cfg.need_weight * need_vec + 0.25 * aoi_urg
        w_sum = float(np.sum(auv_weights))

        _, cur_util, cur_rel = self.evaluate_parent(cur_parent, q, auv_weights, w_sum, prev)
        best_parent, best_pen, _, best_rel = self.solve_tree(q, auv_weights, prev, cur_parent)
        net_gain = best_pen - cur_util

        if best_parent == cur_parent or net_gain <= self._hyst_margin_scaled:
            return self.parent_to_edges(cur_parent)

        since_switch = now - self._last_switch_time
        edge_age = np.asarray(state["edge_age"], dtype=np.float64)
        emergency = False
        for k in range(self.n_auv):
            star_e = int(self._edge_mat[0, k + 1])
            star_age = float(edge_age[star_e]) if np.isfinite(edge_age[star_e]) else 1e6
            if aoi[k] >= 3.2 and star_age >= 3.2 and (best_rel[k] - cur_rel[k]) >= 0.28:
                emergency = True
                break

        required_dwell = cfg.emergency_dwell_s if emergency else cfg.min_dwell_s
        if since_switch < required_dwell - 1e-9:
            return self.parent_to_edges(cur_parent)

        self._current_parent = best_parent
        self._last_switch_time = now
        return self.parent_to_edges(best_parent)


@dataclass(frozen=True)
class TriTopoSpec:
    name: str
    topo_kind: str  # "fixed" | "heuristic" | "learning" | "hysteresis_need" | "imsr"
    use_triloop: bool = False
    use_usv_coopt: bool = False
    uav_mode: str = "active"  # "follow" | "active" | "decision_value"
    evidence_multicast: bool = False


TRI_TOPO_METHODS: Dict[str, TriTopoSpec] = {
    "fixed_base": TriTopoSpec("fixed_base", "fixed", use_triloop=False, use_usv_coopt=False, uav_mode="active"),
    "heuristic_base": TriTopoSpec("heuristic_base", "heuristic", use_triloop=False, use_usv_coopt=False, uav_mode="active"),
    "learning_base": TriTopoSpec("learning_base", "learning", use_triloop=False, use_usv_coopt=False, uav_mode="active"),
    "hyst_topo_only": TriTopoSpec("hyst_topo_only", "hysteresis_need", use_triloop=False, use_usv_coopt=False, uav_mode="active"),
    "hyst_imsr_only": TriTopoSpec("hyst_imsr_only", "imsr", use_triloop=False, use_usv_coopt=False, uav_mode="active"),
    "fixed_triloop": TriTopoSpec("fixed_triloop", "fixed", use_triloop=True, use_usv_coopt=False, uav_mode="decision_value"),
    "tridomain_topo_unified": TriTopoSpec(
        "tridomain_topo_unified", "hysteresis_need", use_triloop=True, use_usv_coopt=True, uav_mode="decision_value"
    ),
    "tridomain_topo_imsr": TriTopoSpec(
        "tridomain_topo_imsr", "imsr", use_triloop=True, use_usv_coopt=True, uav_mode="decision_value"
    ),
    "tridomain_topo_imsr_bcast": TriTopoSpec(
        "tridomain_topo_imsr_bcast", "imsr", use_triloop=True, use_usv_coopt=True, uav_mode="decision_value",
        evidence_multicast=True,
    ),
    "tridomain_topo_imsr_no_coopt": TriTopoSpec(
        "tridomain_topo_imsr_no_coopt", "imsr", use_triloop=True, use_usv_coopt=False, uav_mode="decision_value"
    ),
}


class TriDomainTopologyEnv(TopologyEnv):
    """Unites causal multi-hop AcousticNetwork with CrossDomainFusionHub, 3D UAV planning & USV co-opt."""

    def __init__(
        self,
        cfg: SimConfig,
        policy: Any,
        spec: TriTopoSpec,
        fault: Optional[FaultSpec] = None,
        seed: int = 0,
        settings: Optional[TopologyConfig] = None,
        record: bool = True,
        evidence_codec: str = DEFAULT_EVIDENCE_CODEC,
    ):
        if evidence_codec not in EVIDENCE_CODECS:
            raise ValueError(f"Unknown evidence_codec: {evidence_codec!r}")
        self.topo_spec = spec
        self.evidence_codec = evidence_codec
        self.evidence_packet_bytes = evidence_packet_bytes(evidence_codec)
        self._air_motion_ok = True
        self._needs_epoch_updated = False
        self.fusion: Optional[CrossDomainFusionHub] = None
        self.uav_planner: Optional[DecisionValueUAVPlanner] = None
        self.latest_evidence: Optional[CausalEvidence] = None
        self.latest_needs = DecisionNeeds(0.5, 0.5, 0.3, 0.0, 0.0, 0.0)
        self.latest_auv_residual = np.zeros(2, dtype=np.float64)
        self.latest_auv_effectiveness = 1.0
        self.latest_sensor_disagreement = 0.0
        self.uav_pos_known = np.zeros(3, dtype=np.float64)
        self._last_planned_waypoint: Optional[np.ndarray] = None
        self._last_fused_aerial_time = -1.0
        self._step_acoustic_targets: List[Tuple[float, np.ndarray]] = []
        base_uav_mode = "follow" if spec.uav_mode == "follow" else "active"
        super().__init__(
            cfg=cfg,
            policy=policy,
            fault=fault,
            uav_mode=base_uav_mode,
            seed=seed,
            settings=settings,
            record=record,
        )

    def reset(self):
        self.held_evidence: Optional[CausalEvidence] = None
        obs = super().reset()
        self._air_motion_ok = True
        self._needs_epoch_updated = False
        orig_advance = self.uav.advance
        uav_cfg = self.settings.aerial

        def _checked_advance(dt: float, *args, **kwargs):
            before = self.uav.vel.copy()
            result = orig_advance(dt, *args, **kwargs)
            self._air_motion_ok &= bool(
                uav_cfg.min_altitude - 1e-9 <= self.uav.pos[2] <= uav_cfg.max_altitude + 1e-9
                and float(np.linalg.norm(self.uav.vel)) <= uav_cfg.speed + 1e-9
                and float(np.linalg.norm(self.uav.vel - before)) <= uav_cfg.accel * dt + 1e-9
            )
            return result

        self.uav.advance = _checked_advance
        self._evidence_receipts: Dict[float, set[int]] = {}
        self._last_cross_domain_uplink = -1.0
        self.pending_telemetry = (np.zeros(2, dtype=np.float64), 1.0, 0.0)
        self.latest_needs = DecisionNeeds(0.5, 0.5, 0.3, 0.0, 0.0, 0.0, (0.0,) * self.cfg.n_auv)
        self.pending_needs = self.latest_needs
        self.latest_auv_residual = np.zeros(2, dtype=np.float64)
        self.latest_auv_effectiveness = 1.0
        self.latest_sensor_disagreement = 0.0
        self.uav_pos_known = np.array([
            float(self.usv_pos[0]),
            float(self.usv_pos[1]),
            float(self.settings.aerial.altitude),
        ], dtype=np.float64)
        self._last_planned_waypoint = self.uav_pos_known.copy()
        self._last_fused_aerial_time = -1.0
        self._step_acoustic_targets = []
        if self.topo_spec.use_triloop:
            self.fusion = CrossDomainFusionHub(self.cfg, self.cached_target, self.cached_target_vel)
            self.uav_planner = DecisionValueUAVPlanner(
                self.cfg, self.settings.aerial, self.settings.radio
            )
            self.latest_evidence = self.fusion.step(
                0.0,
                acoustic_z=None,
                acoustic_sigma=0.5,
                aerial_obs=None,
                aerial_is_new=False,
                cached_auv=self.cached_auv,
                cached_auv_vel=self.cached_auv_vel,
                auv_residual_est=self.latest_auv_residual,
                auv_effectiveness_est=self.latest_auv_effectiveness,
                sensor_disagreement=self.latest_sensor_disagreement,
            )
            self.held_evidence = _evidence_packet(
                self.latest_evidence, self.fusion, self.cached_auv, include_needs=False, codec=self.evidence_codec
            )
        return obs

    def observe(self, domain):
        obs = super().observe(domain)
        if self.held_evidence is not None:
            obs["target_pos"] = self.held_evidence.target_pos.astype(np.float32)
            obs["target_vel"] = self.held_evidence.target_vel.astype(np.float32)
        return obs

    def control_info(self):
        target = None if self.held_evidence is None else self.held_evidence.target_pos
        return super().control_info(target)

    def policy_state(self):
        state = super().policy_state()
        state["now"] = float(self.step_id * self.cfg.dt)
        if self.topo_spec.use_triloop and len(self.latest_needs.auv_needs) == self.cfg.n_auv:
            state["auv_needs"] = np.asarray(self.latest_needs.auv_needs, dtype=np.float64)
        else:
            state["auv_needs"] = np.zeros(self.cfg.n_auv, dtype=np.float64)
        return state

    def _consume(self, delivery):
        if not self.topo_spec.use_triloop:
            super()._consume(delivery)
            return
        sampled = float(delivery["sampled_at"])
        min_receivers = max(EVIDENCE_MIN_RECEIVERS, (self.cfg.n_auv + 1) // 2)
        if delivery["kind"] == "cross_domain_evidence":
            if sampled <= self.held_evidence.time_s:
                return
            receipts = self._evidence_receipts.setdefault(sampled, set())
            receipts.add(int(delivery["destination"]))
            if len(receipts) >= min_receivers:
                raw_payload = delivery["payload"]
                self.held_evidence = decode_evidence(raw_payload, codec=self.evidence_codec)
                self._evidence_receipts = {t: nodes for t, nodes in self._evidence_receipts.items() if t > sampled}
            return
        if delivery["kind"] != "uplink":
            super()._consume(delivery)
            return

        i = int(delivery["source"]) - 1
        if sampled <= self._source_received[i]:
            return
        payload = delivery["payload"]
        self._step_acoustic_targets.append((sampled, np.asarray(payload["target"], dtype=np.float64)))
        super()._consume(delivery)
        priorities = list(self.latest_needs.auv_needs)
        if len(priorities) != self.cfg.n_auv:
            priorities = [0.0] * self.cfg.n_auv
        priorities[i] = float(payload["decision_need_u8"]) / 255.0
        aggregate = self.latest_needs
        epoch = self.telemetry_epochs.get(sampled, {})
        if len(epoch) == self.cfg.n_auv and sampled > self._last_cross_domain_uplink:
            needs_wire, telemetry = epoch[0]["cross_domain_summary"]
            aggregate = DecisionNeeds(*decode_needs_bytes(needs_wire, n_auv=self.cfg.n_auv))
            self.latest_auv_residual, self.latest_auv_effectiveness, self.latest_sensor_disagreement = telemetry
            self._last_cross_domain_uplink = sampled
            self._needs_epoch_updated = True
        self.latest_needs = replace(aggregate, auv_needs=tuple(priorities))

    def _prepare(self, command, domain, learning_active):
        if not self.topo_spec.use_triloop:
            super()._prepare(command, domain, learning_active)
            return

        now = self.step_id * self.cfg.dt
        self._step_snapshot = self._positions().copy()
        self._step_acoustic_targets = []
        self.filter.predict_to(now)
        tick = int(math.floor(now / self.settings.decision_period + 1e-9))
        if tick > self._management_tick:
            self.network.discover(now, self._step_snapshot)
            state = self.policy_state()
            if hasattr(self.topology_policy, "act"):
                selected, self._policy_record = self.topology_policy.act(
                    state, deterministic=not getattr(self, "training", False)
                )
            else:
                selected = self.topology_policy.decide(state)
                self._policy_record = None
            selected = sorted(tuple(sorted(edge)) for edge in selected)
            old = set(self.selected_edges)
            if self._previous_selection is not None and set(selected) != old:
                self.switching_count += 1
                self.edge_edits += len(old.symmetric_difference(selected))
            if self._previous_selection is None or selected != self.selected_edges:
                self.network.set_topology(selected, now, self._step_snapshot)
            self.selected_edges = selected
            self._previous_selection = selected.copy()
            self._management_tick = tick

            # 3D anti-chatter decision-value UAV planning strictly from causal USV state.
            link_stress = self._topo_link_stress(now) if self.topo_spec.use_usv_coopt else 0.0
            raw_wp = self.uav_planner.plan(
                self.topo_spec.uav_mode,
                evidence=self.latest_evidence,
                cached_auv=self.cached_auv,
                usv_pos=self.usv_pos,
                uav_pos_known=self.uav_pos_known,
                needs=self.latest_needs,
                coopt=self.topo_spec.use_usv_coopt,
                link_stress=link_stress,
            )
            if self.topo_spec.uav_mode == "decision_value" and self._last_planned_waypoint is not None:
                prev_wp = self._last_planned_waypoint
                u_sense = max(self.latest_needs.n_target, self.latest_needs.n_intent)
                horiz_db = 5.0 if u_sense >= 0.42 else 7.5
                dh = float(np.linalg.norm(raw_wp[:2] - prev_wp[:2]))
                xy_out = prev_wp[:2].copy() if dh < horiz_db else (0.50 * raw_wp[:2] + 0.50 * prev_wp[:2])
                waypoint = np.array([xy_out[0], xy_out[1], float(raw_wp[2])], dtype=np.float64)
            else:
                waypoint = raw_wp
            self._last_planned_waypoint = waypoint.copy()
            distance = float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0.0]))
            self.radio.send(
                distance=distance,
                time=now,
                sampled_at=now,
                kind="uav_waypoint",
                source="usv",
                receiver="uav",
                payload={"waypoint": waypoint},
            )

        # Camera exposure at UAV actual footprint (same Snell model as TopologyEnv).
        theta = domain.current_turn_rate * now
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        current = rotation @ np.array([domain.current_x, domain.current_y])
        current += domain.current_gust * np.array([np.sin(0.075 * now + 0.4), np.cos(0.061 * now - 0.7)])
        exposure = self.uav.observe(self.target_pos, self.usv_pos, current, now)
        self.camera_observation = exposure
        if exposure["time"] > self._last_air_sample:
            self._last_air_sample = exposure["time"]
            self.radio.send(
                distance=float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0.0])),
                time=now,
                sampled_at=exposure["time"],
                kind="aerial_observation",
                source="uav",
                receiver="usv",
                payload=exposure,
            )

        # Same exact multi-hop acoustic traffic protocol (512 B uplink, 64 B command, 2048 B adaptation).
        needs_wire = encode_needs_bytes(
            self.pending_needs.n_target,
            self.pending_needs.n_intent,
            self.pending_needs.n_current,
            self.pending_needs.regret_target,
            self.pending_needs.regret_intent,
            self.pending_needs.regret_current,
            self.pending_needs.auv_needs,
            n_auv=self.cfg.n_auv,
        )
        for i in range(self.cfg.n_auv):
            payload = {
                "position": self.auv_pos[i] + domain.localization_noise * self.sensor_auv_noise[self.step_id, i],
                "velocity": self.auv_vel[i].copy(),
                "target": self.target_pos + domain.localization_noise * self.sensor_target_noise[self.step_id, i],
                "target_cov": np.eye(2) * 0.25 ** 2,
                "executed_command": self.prev_cmd[i].copy(),
                "decision_need_u8": int(needs_wire[6 + i]),
            }
            if i == 0:
                payload["cross_domain_summary"] = (needs_wire, self.pending_telemetry)
            self.source_updates += 2
            self.network.send("uplink", i + 1, 0, payload, now, now, self._step_snapshot, 512 + NEED_PACKET_BYTES)
            self.network.send(
                "command", 0, i + 1, {"velocity": np.asarray(command[i]).copy()},
                now, now, self._step_snapshot, 64,
            )
        if self.latest_evidence is not None:
            ev_wire = encode_evidence(
                self.latest_evidence,
                self.fusion,
                self.cached_auv,
                include_needs=True,
                codec=self.evidence_codec,
            )
            if self.topo_spec.evidence_multicast:
                # Omnidirectional tree-scoped broadcast: 1 tx at USV + 1 tx per internal relay (O(relays) vs O(K*hops)).
                self.network.send_tree_broadcast(
                    "cross_domain_evidence", 0, ev_wire,
                    self.latest_evidence.time_s, now, self._step_snapshot, self.evidence_packet_bytes,
                )
            else:
                # Legacy per-AUV unicast evidence delivery; multihop relays charge full airtime per copy.
                for destination in range(1, self.cfg.n_auv + 1):
                    self.network.send(
                        "cross_domain_evidence", 0, destination, ev_wire,
                        self.latest_evidence.time_s, now, self._step_snapshot, self.evidence_packet_bytes,
                    )
        if learning_active:
            self.network.send(
                "adaptation", 1 + self.step_id % self.cfg.n_auv, 0, {"active": float(learning_active)},
                now, now, self._step_snapshot, int(self.cfg.learning_packet_bytes),
            )

    def _communicate(self, domain):
        if not self.topo_spec.use_triloop or self.fusion is None:
            super()._communicate(domain)
            return
        start = self.step_id * self.cfg.dt
        end = start + self.cfg.dt
        before = self.held_evidence
        super()._communicate(domain)
        age_step = self.cfg.dt if self.held_evidence is before else max(0.0, end - self.held_evidence.time_s)
        self.held_evidence = _advance_stale_evidence(self.held_evidence, age_step, self.cfg.arena_size)
        aerial_obs = self.aerial_observation
        aerial_is_new = False
        if aerial_obs is not None and float(aerial_obs["time"]) > self._last_fused_aerial_time + 1e-9:
            aerial_is_new = True
            self._last_fused_aerial_time = float(aerial_obs["time"])
            if "sensor_pos" in aerial_obs:
                self.uav_pos_known = np.asarray(aerial_obs["sensor_pos"], dtype=np.float64).copy()

        # Group fresh arrived acoustic target samples by their true sampled_at epoch
        # so multi-hop delay triggers exact causal OOSM replay rather than bias drift.
        grouped_ac: Dict[float, List[np.ndarray]] = {}
        for t_s, z_val in self._step_acoustic_targets:
            t_key = round(float(t_s), 6)
            grouped_ac.setdefault(t_key, []).append(z_val)
        acoustic_measurements = [
            (t_key, np.mean(vals, axis=0), 0.25 / math.sqrt(len(vals)))
            for t_key, vals in sorted(grouped_ac.items())
        ]
        self.latest_evidence = self.fusion.step(
            end,
            acoustic_z=None,
            acoustic_sigma=0.25,
            aerial_obs=aerial_obs,
            aerial_is_new=aerial_is_new,
            cached_auv=self.cached_auv,
            cached_auv_vel=self.cached_auv_vel,
            auv_residual_est=self.latest_auv_residual,
            auv_effectiveness_est=self.latest_auv_effectiveness,
            sensor_disagreement=self.latest_sensor_disagreement,
            acoustic_measurements=acoustic_measurements if acoustic_measurements else None,
        )
        # The fused state is local to the USV until an evidence delivery succeeds.
        self.cached_target = self.latest_evidence.target_pos.copy()
        self.cached_target_vel = self.latest_evidence.target_vel.copy()
        if self.evidence_codec == "48b" and self._needs_epoch_updated:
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
            self._needs_epoch_updated = False

    def _topo_link_stress(self, now: float) -> float:
        received = self.network.received_state(now)
        star_succ = np.array(
            [received["edge_success"][self.network.edge_index[(0, i + 1)]] for i in range(self.cfg.n_auv)],
            dtype=np.float64,
        )
        mean_aoi = float(np.mean(self.aoi))
        mean_per = float(np.mean(self.per_ema))
        return max(
            float(np.clip((mean_per - 0.25) / 0.30, 0.0, 1.0)),
            float(np.clip((mean_aoi - 1.20) / 2.50, 0.0, 1.0)),
            float(np.clip((0.75 - float(np.min(star_succ))) / 0.45, 0.0, 1.0)),
        )

    def plan_usv(self, planner, drift, geom):
        if not self.topo_spec.use_usv_coopt or not self.topo_spec.use_triloop or self.latest_evidence is None:
            return super().plan_usv(planner, drift, geom)

        # Topology-aware causal USV mobility: when UAV locks target & acoustic links experience stress,
        # pull USV toward the reachable, high-need/high-AoI AUV centroid to shorten acoustic hops
        # and escape localized SNR drops, strictly inside the 70 m USV movement budget.
        now = self.step_id * self.cfg.dt
        received = self.network.received_state(now)
        star_succ = np.array(
            [received["edge_success"][self.network.edge_index[(0, i + 1)]] for i in range(self.cfg.n_auv)],
            dtype=np.float64,
        )
        stress = self._topo_link_stress(now)
        if stress <= 0.05:
            return super().plan_usv(planner, drift, geom)

        ev = self.latest_evidence
        vis_fresh = math.exp(-ev.uav_target_age / 3.2) if ev.uav_target_age < 100.0 else 0.0
        pos_sigma = math.sqrt(max(float(np.trace(ev.target_cov)), 0.0))
        uav_vis = float(np.clip(vis_fresh * np.clip(1.0 - max(0.0, pos_sigma - 1.0) / 3.5, 0.0, 1.0), 0.0, 1.0))

        # Strictly match PursuitEnv.plan_usv cadence: advance USV only on replanning steps.
        self.usv_period = self.cfg.usv_update_period
        if self.step_id - self.last_usv_plan < self.usv_period:
            return self.control_ratio
        self.last_usv_plan = self.step_id

        # Exclude likely offline AUVs (aoi > 12 s) from pulling USV uselessly toward a dead node.
        alive_mask = (self.aoi < 12.0).astype(np.float64)
        if float(np.sum(alive_mask)) < 0.5:
            return super().plan_usv(planner, drift, geom)

        need_vec = np.asarray(self.latest_needs.auv_needs, dtype=np.float64)
        if len(need_vec) != self.cfg.n_auv:
            need_vec = np.zeros(self.cfg.n_auv, dtype=np.float64)
        auv_w = alive_mask * (0.45 + 0.55 * (1.0 - star_succ) + 0.45 * need_vec + 0.30 * np.clip(self.aoi / 4.0, 0.0, 1.0))
        auv_centroid = (auv_w[:, None] * self.cached_auv).sum(axis=0) / max(float(auv_w.sum()), 1e-6)
        target_anchor_w = 0.25 * (1.0 - 0.70 * uav_vis)
        desired = (1.0 - target_anchor_w) * auv_centroid + target_anchor_w * ev.target_pos
        desired = np.clip(desired, 0.0, self.cfg.arena_size)

        # Keep RF distance to UAV comfortable.
        uav_xy = self.uav_pos_known[:2]
        rf_vec = desired - uav_xy
        rf_dist = float(np.linalg.norm(rf_vec))
        rf_cap = 0.70 * self.settings.radio.range_m
        if rf_dist > rf_cap:
            desired = uav_xy + rf_vec * (rf_cap / rf_dist)

        self.usv_waypoint = np.clip(desired, 0.0, self.cfg.arena_size)
        self._advance_usv(
            self.usv_waypoint,
            budget_paced=(planner == "full_mpc" and self.cfg.mpc_budget_pacing),
            urgency=stress,
        )
        return self.control_ratio


def run_tridomain_topology_episode(
    root: Path,
    cfg: SimConfig,
    method_key: str,
    fault: FaultSpec,
    seed: int,
    *,
    scenario: str = "source",
    device: str = "cpu",
    learning_checkpoint: Optional[Path] = None,
    record: bool = True,
    evidence_codec: str = DEFAULT_EVIDENCE_CODEC,
) -> Dict[str, Any]:
    """Run one matched multi-hop topology + tri-domain episode."""
    if method_key not in TRI_TOPO_METHODS:
        raise ValueError(f"Unknown tri-topology method: {method_key}")
    spec = TRI_TOPO_METHODS[method_key]

    if spec.topo_kind == "fixed":
        policy = FixedTopology(seed, n_auv=cfg.n_auv)
    elif spec.topo_kind == "heuristic":
        policy = HeuristicTopology(seed, n_auv=cfg.n_auv)
    elif spec.topo_kind == "learning":
        if cfg.n_auv != 4:
            raise ValueError("PPOTopology checkpoint only supports n_auv=4")
        if learning_checkpoint is None:
            raise ValueError("learning_base requires learning_checkpoint")
        policy = PPOTopology.load(learning_checkpoint, device=device, seed=seed)
        policy.reset(seed)
    elif spec.topo_kind == "hysteresis_need":
        if cfg.n_auv == 4:
            policy = HysteresisNeedTopology(seed)
        else:
            policy = ScalableHysteresisTopology(seed, n_auv=cfg.n_auv)
    elif spec.topo_kind == "imsr":
        policy = ScalableHysteresisTopology(seed, n_auv=cfg.n_auv)
    else:
        raise ValueError(f"Unknown topo_kind: {spec.topo_kind}")

    env = TriDomainTopologyEnv(
        cfg=cfg,
        policy=policy,
        spec=spec,
        fault=fault,
        seed=seed,
        settings=TopologyConfig(visual_fusion=True),
        record=record,
        evidence_codec=evidence_codec,
    )
    if spec.use_triloop:
        tri_spec = TRI_METHODS["uav_tridomain_coopt" if spec.use_usv_coopt else "uav_full_closed_loop"]
        controller = TriLoopController(
            cfg=cfg,
            method="campe",
            checkpoint=checkpoint_path(root, "td3", cfg.n_auv),
            spec=tri_spec,
            seed=seed,
            ablation="full",
            device=device,
        )
    else:
        controller = AdaptiveController(
            cfg=cfg,
            method="campe",
            checkpoint=checkpoint_path(root, "td3", cfg.n_auv),
            seed=seed,
            device=device,
        )

    obs = env.observe(DomainConfig())
    info = env.control_info()
    started = time.perf_counter()

    while env.step_id < cfg.max_steps:
        domain = DomainConfig() if scenario == "source" else _domain_for(scenario, env.step_id, cfg.max_steps, 1.0)
        if spec.use_triloop:
            env.pending_needs = compute_auv_decision_needs(obs, env.held_evidence, controller, cfg)
            controller.set_evidence(env.held_evidence, env.pending_needs)

        action = controller.act(obs, info)
        if spec.use_triloop:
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
            if spec.use_triloop:
                controller.feedback(*transition, next_info, next_evidence=env.held_evidence)
            else:
                controller.feedback(*transition, next_info)
        obs, info = nxt, next_info
        if done:
            break

    rf_consumed = [e for e in env.rf_queue.events if e["event"] == "consume"]
    rf_causality_ok = all(
        e["sampled_at"] <= e["sent_at"] <= e["arrived_at"] <= e["consumed_at"] + 1e-9
        for e in rf_consumed
    )
    metrics: Dict[str, Any] = {
        **env.summary(),
        **_capture_profiles(env, scenario),
        "topo_method": method_key,
        "topo_kind": spec.topo_kind,
        "use_triloop": spec.use_triloop,
        "use_usv_coopt": spec.use_usv_coopt,
        "evidence_codec": str(env.evidence_codec),
        "evidence_packet_bytes": int(env.evidence_packet_bytes),
        "scenario": scenario,
        "fault_family": fault.family,
        "level": fault.level,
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
        "rf_budget_ok": bool(
            all(v <= env.settings.radio.bandwidth * cfg.dt + 1e-9 for v in env.radio.slot_bytes.values())
        ),
        "rf_causality_ok": bool(rf_causality_ok),
        "aerial_motion_constraints_ok": bool(env._air_motion_ok),
        "acoustic_budget_ok": bool(
            all(sum(v.values()) <= cfg.total_bandwidth * cfg.dt + 1e-8 for v in env.network.slot_bytes.values())
        ),
    }
    if record:
        trace = env.trace_frame()
        events = env.events_frame()
        fault_end = fault.start + (30.0, 60.0, 105.0)[fault.level - 1] if fault.family == "single_link" else None
        diag = analyze_episode(trace, events, fault_start=fault.start, fault_end=fault_end)
        metrics.update(diag)
        # Keep unambiguous scalar columns
        metrics["target_error_mean"] = float(trace["target_error"].mean()) if "target_error" in trace.columns else float("nan")
    return metrics
