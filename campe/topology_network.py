"""Causal, budgeted acoustic transport for the explicit topology experiment.

Nodes are 0 (USV) and 1..4 (AUVs).  The ten possible acoustic edges are
undirected; transmissions, observations and forwarding remain directional.
No part of this module is imported by the released legacy environment.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import heapq
import math
from itertools import combinations
from typing import Any

import numpy as np


EDGES = tuple(combinations(range(5), 2))
_EDGE_INDEX = {edge: index for index, edge in enumerate(EDGES)}
_FAMILIES = {"none", "random_loss", "burst_loss", "single_link", "multi_link",
             "node_failure", "snr_drop", "staircase"}


def _random(seed: int, *key: Any) -> float:
    """Stable indexed draws; additional traffic cannot shift another stream."""
    raw = repr((int(seed), *key)).encode("utf-8")
    integer = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
    return (integer + 0.5) / 2**64


@dataclass(frozen=True)
class FaultSpec:
    family: str = "none"
    level: int = 1
    start: float = 45.0
    duration: float = 150.0

    def __post_init__(self):
        if self.family not in _FAMILIES:
            raise ValueError(f"unknown acoustic fault family: {self.family}")
        if self.level not in (1, 2, 3):
            raise ValueError("fault level must be 1, 2 or 3")
        if not math.isfinite(self.start) or not math.isfinite(self.duration):
            raise ValueError("fault times must be finite")
        if self.start < 0 or self.duration <= 0:
            raise ValueError("fault start must be nonnegative and duration positive")


class FaultProcess:
    """The latent fault process. Policies only receive delivered probe reports."""

    def __init__(self, seed: int, spec: FaultSpec | None = None):
        self.seed = int(seed)
        self.spec = spec or FaultSpec()
        self._burst_segments: dict[int, list[tuple[float, bool]]] = {}
        self.snr_center = np.array([70.0 + 60.0 * _random(seed, "snr_center", axis)
                                    for axis in range(2)])
        self.snr_radius = 25.0

    def active(self, now: float) -> bool:
        duration = self.spec.duration
        if self.spec.family == "single_link":
            duration = min(duration, (30.0, 60.0, 105.0)[self.spec.level - 1])
        return self.spec.family != "none" and self.spec.start <= now < self.spec.start + duration

    def online_mask(self, now: float) -> np.ndarray:
        result = np.ones(5, dtype=bool)
        if self.active(now) and self.spec.family == "node_failure":
            result[1:1 + self.spec.level] = False
        return result

    def physical_edges(self, now: float) -> np.ndarray:
        online = self.online_mask(now)
        result = np.array([online[u] and online[v] for u, v in EDGES])
        if not self.active(now):
            return result
        family, level = self.spec.family, self.spec.level
        blocked: list[tuple[int, int]] = []
        if family == "single_link" and now < self.spec.start + (30.0, 60.0, 105.0)[level - 1]:
            blocked = [(0, 1)]
        elif family == "multi_link":
            blocked = [(0, node) for node in range(1, level + 2)]
        elif family == "staircase":
            count = min(4, 2 + int((now - self.spec.start) // 35.0))
            blocked = [(0, node) for node in range(1, count + 1)]
        for edge in blocked:
            result[_EDGE_INDEX[edge]] = False
        return result

    def _burst_bad(self, edge: int, now: float) -> bool:
        q = (0.1, 0.3, 0.6)[self.spec.level - 1]
        bad_mean = (1.0, 3.0, 8.0)[self.spec.level - 1]
        segments = self._burst_segments.setdefault(edge, [])
        if not segments:
            bad = _random(self.seed, "burst_initial", edge) < q
            mean = bad_mean if bad else bad_mean * (1 - q) / q
            end = self.spec.start - mean * math.log(_random(self.seed, "burst_dwell", edge, 0))
            segments.append((end, bad))
        while segments[-1][0] <= now:
            previous_end, previous_bad = segments[-1]
            bad = not previous_bad
            mean = bad_mean if bad else bad_mean * (1 - q) / q
            end = previous_end - mean * math.log(_random(self.seed, "burst_dwell", edge, len(segments)))
            segments.append((end, bad))
        for end, bad in segments:
            if now < end:
                return bad
        raise AssertionError("burst segment lookup")

    def loss_probability(self, now: float, edge: int, distance: float,
                         midpoint=None) -> float:
        # 112 m is the original soft attenuation scale, not a hard range cutoff.
        base = float(np.clip(0.03 + 0.72 * min((distance / 112.0) ** 2, 0.62), 0.0, 0.96))
        if not self.physical_edges(now)[edge]:
            return 1.0
        if not self.active(now):
            return base
        family, level = self.spec.family, self.spec.level
        if family == "random_loss":
            extra = (0.1, 0.3, 0.6)[level - 1]
            return 1.0 - (1.0 - base) * (1.0 - extra)
        if family == "burst_loss":
            extra = 0.95 if self._burst_bad(edge, now) else 0.02
            return 1.0 - (1.0 - base) * (1.0 - extra)
        local_snr_fault = (midpoint is not None and
                           np.linalg.norm(np.asarray(midpoint)[:2] - self.snr_center) <= self.snr_radius)
        if family == "snr_drop" and local_snr_fault:
            # Abstract PER(SNR)=sigmoid((8-SNR)/2), inverted at the base PER.
            snr = 8.0 + 2.0 * math.log((1.0 - base) / base)
            snr -= (3.0, 6.0, 12.0)[level - 1]
            return 1.0 / (1.0 + math.exp((snr - 8.0) / 2.0))
        return base


class AcousticNetwork:
    """One shared half-duplex channel with causal management and data hops.

    Each dt slot reserves 20% for management and 80% for task/adaptation data.
    An empty queue releases its share to the other queue. Packets that cannot
    finish in their current slot are capacity rejects, not channel losses.
    There is no ARQ. The caller supplies a step-start geometry snapshot.
    """

    def __init__(self, seed: int, fault: FaultSpec | None = None, dt: float = 0.5,
                 bandwidth: float = 9000.0):
        if not math.isfinite(dt) or not math.isfinite(bandwidth) or dt <= 0 or bandwidth <= 0:
            raise ValueError("dt and bandwidth must be finite and positive")
        self.seed, self.dt, self.bandwidth = int(seed), float(dt), float(bandwidth)
        self.fault = fault or FaultSpec()
        self.fault_process = FaultProcess(seed, self.fault)
        self.selected_edges = np.zeros(10, dtype=bool)
        self.installed = np.zeros((5, 10), dtype=bool)
        self.installed_versions = np.full(5, -1, dtype=int)
        self.version = 0
        self.events: list[dict] = []
        self.record_events = True
        self.now = 0.0
        self.tx_attempts = self.tx_losses = self.capacity_rejects = self.bytes_sent = 0
        self.management_bytes = self.data_bytes = 0
        self.slot_bytes: dict[int, dict[str, int]] = {}
        self._pending: list[tuple[float, int, str, dict]] = []
        self._counter = 0
        self._sequences: dict[tuple, int] = {}
        self._waiting: dict[str, list[dict]] = {"management": [], "data": []}
        self._scheduler_pending = False
        self._busy_until = 0.0
        self._deliveries: list[dict] = []
        self._last_discovery = -math.inf
        self._discovery_seen = np.full(5, -1, dtype=int)
        self._management_paths: dict[int, tuple[int, ...]] = {0: (0,)}
        self._probe_confirmed: set[tuple[int, int]] = set()
        self._edge_success = np.full(10, 0.5)
        self._edge_delay = np.full(10, 2.0)
        self._edge_seen = np.full(10, -math.inf)
        self._edge_sampled = np.full(10, -math.inf)
        self._delivery_seen = np.full(10, -math.inf)
        self._fault_stage = None

    @staticmethod
    def _positions(positions) -> np.ndarray:
        result = np.asarray(positions, dtype=float)
        if result.ndim != 2 or result.shape[0] != 5 or result.shape[1] not in (2, 3) or not np.isfinite(result).all():
            raise ValueError("positions must be finite coordinates with shape (5,2) or (5,3)")
        return result

    @staticmethod
    def _edges(edges) -> np.ndarray:
        values = np.asarray(edges)
        if values.shape == (10,) and (values.dtype == bool or np.isin(values, [0, 1]).all()):
            return values.astype(bool).copy()
        result = np.zeros(10, dtype=bool)
        for item in edges:
            if np.isscalar(item):
                index = int(item)
                if not 0 <= index < 10:
                    raise ValueError("edge index outside 0..9")
            else:
                edge = tuple(sorted(map(int, item)))
                if edge not in _EDGE_INDEX:
                    raise ValueError(f"invalid acoustic edge: {edge}")
                index = _EDGE_INDEX[edge]
            result[index] = True
        return result

    def _record(self, event: str, now: float, **details):
        if not self.record_events:
            return
        row = {"event": event, "time": float(now), **copy.deepcopy(details)}
        self.events.append(row)

    def _push(self, when: float, event: str, data: dict):
        self._counter += 1
        heapq.heappush(self._pending, (float(when), self._counter, event, data))

    def _packet(self, kind, source, destination, payload, sampled_at, path, version, size, management=False):
        key = (kind, int(source), int(destination), round(float(sampled_at), 9))
        seq = self._sequences.get(key, 0)
        self._sequences[key] = seq + 1
        return {"kind": kind, "source": int(source), "destination": int(destination),
                "payload": copy.deepcopy(payload), "sampled_at": float(sampled_at),
                "path": tuple(path), "version": int(version), "bytes": int(size),
                "management": bool(management), "sequence": seq, "hop": 0}

    def _queue(self, packet: dict, when: float):
        queued = copy.deepcopy(packet)
        queued["requested_at"] = float(when)
        self._push(when, "ready", queued)

    def _schedule(self, now: float):
        if not self._scheduler_pending and any(self._waiting.values()):
            self._scheduler_pending = True
            self._push(max(now, self._busy_until), "schedule", {})

    def _path(self, source: int, destination: int, edges: np.ndarray) -> tuple[int, ...] | None:
        pending = [(source,)]
        seen = {source}
        for path in pending:
            if path[-1] == destination:
                return path
            for index, (u, v) in enumerate(EDGES):
                if not edges[index] or path[-1] not in (u, v):
                    continue
                node = v if u == path[-1] else u
                if node not in seen:
                    seen.add(node)
                    pending.append((*path, node))
        return None

    def _flood(self, kind: str, source: int, payload: dict, path: tuple[int, ...],
               sampled_at: float, now: float, version: int):
        # Candidate discovery/topology management may try unselected physical
        # neighbors. Hard failures are tested by the transmitter, not the policy.
        for node in range(5):
            if node in path:
                continue
            packet = self._packet(kind, path[0], node, payload, sampled_at,
                                  (*path, node), version, 64, True)
            packet["hop"] = len(path) - 1
            self._queue(packet, now)

    def set_topology(self, edges, now: float, positions):
        self._run(float(now), self._positions(positions))
        chosen = self._edges(edges)
        if self.installed_versions[0] >= 0 and np.array_equal(chosen, self.selected_edges):
            return self.version
        self.version += 1
        self.selected_edges = chosen
        self.installed[0] = chosen
        self.installed_versions[0] = self.version
        self._record("selection", now, source=0, path=(0,), version=self.version,
                     edges=chosen.tolist())
        self._record("install", now, node=0, path=(0,), version=self.version,
                     edges=chosen.tolist())
        self._flood("_topology", 0, {"edges": chosen.tolist()}, (0,), now, now, self.version)
        return self.version

    def discover(self, now: float, positions):
        self._run(float(now), self._positions(positions))
        if now < self._last_discovery + 1.0 - 1e-9:
            return False
        self._last_discovery = float(now)
        generation = int(round(now * 1_000_000))
        self._discovery_seen[0] = generation
        self._management_paths[0] = (0,)
        self._flood("_discovery", 0, {"generation": generation,
                                     "edges": self.selected_edges.tolist()},
                    (0,), now, now, self.version)
        self._start_probes(0, generation, now, now)
        for edge in range(10):
            self._push(now + 2.0, "probe_timeout", {"generation": generation, "edge": edge})
        return True

    def _start_probes(self, node: int, generation: int, sampled_at: float, now: float):
        # One round trip per undirected candidate edge; the return report also
        # traverses the causal root-discovery path, rather than teleporting.
        for other in range(node + 1, 5):
            edge = _EDGE_INDEX[(node, other)]
            packet = self._packet("_probe", node, other,
                                  {"generation": generation, "edge": edge,
                                   "return_path": self._management_paths[node]},
                                  sampled_at, (node, other), self.version, 64, True)
            self._queue(packet, now)

    def send(self, kind: str, source: int, destination: int, payload: Any,
             sampled_at: float, time: float, positions, bytes: int = 512) -> bool:
        self._run(float(time), self._positions(positions))
        if not 0 <= source < 5 or not 0 <= destination < 5 or source == destination:
            raise ValueError("source and destination must be distinct nodes 0..4")
        if not math.isfinite(sampled_at) or not 0 <= sampled_at <= time or bytes <= 0 or int(bytes) != bytes:
            raise ValueError("invalid packet sample time or byte count")
        version = int(self.installed_versions[source])
        path = self._path(source, destination, self.installed[source]) if version >= 0 else None
        if not self.fault_process.online_mask(time)[source] or path is None:
            self._record("reject", time, kind=kind, source=source, destination=destination,
                         sampled_at=sampled_at, version=version, path=(), reason="offline_or_no_route")
            return False
        packet = self._packet(kind, source, destination, payload, sampled_at, path, version, bytes)
        self._record("enqueue", time, kind=kind, source=source, destination=destination,
                     sampled_at=sampled_at, path=path, version=version, bytes=bytes)
        self._queue(packet, time)
        return True

    def _transmit(self, packet: dict, now: float, positions: np.ndarray):
        hop = packet["hop"]
        source, destination = packet["path"][hop:hop + 2]
        edge = _EDGE_INDEX[tuple(sorted((source, destination)))]
        details = {key: packet[key] for key in ("kind", "source", "destination", "sampled_at", "path", "version", "bytes")}
        details.update(hop=hop, hop_source=source, hop_destination=destination, edge=edge)
        if not self.fault_process.online_mask(now)[source]:
            self._record("drop", now, **details, reason="source_offline", transmitted=False)
            return
        if not packet["management"] and (self.installed_versions[source] != packet["version"] or not self.installed[source, edge]):
            self._record("drop", now, **details, reason="version_or_edge_not_installed", transmitted=False)
            return
        slot = int(math.floor((packet["requested_at"] + 1e-10) / self.dt))
        used = self.slot_bytes.setdefault(slot, {"management": 0, "data": 0})
        finish = now + packet["bytes"] / self.bandwidth
        if sum(used.values()) + packet["bytes"] > self.bandwidth * self.dt + 1e-8 or finish > (slot + 1) * self.dt + 1e-9:
            self.capacity_rejects += 1
            self._record("drop", now, **details, reason="capacity", transmitted=False, slot=slot)
            return
        category = "management" if packet["management"] else "data"
        used[category] += packet["bytes"]
        self.tx_attempts += 1
        self.bytes_sent += packet["bytes"]
        if packet["management"]:
            self.management_bytes += packet["bytes"]
        else:
            self.data_bytes += packet["bytes"]
        self._busy_until = finish
        distance = float(np.linalg.norm(positions[source] - positions[destination]))
        midpoint = 0.5 * (positions[source] + positions[destination])
        probability = self.fault_process.loss_probability(now, edge, distance, midpoint)
        draw = _random(self.seed, "packet", int(now / self.dt + 1e-9), edge,
                       source, packet["kind"], packet["sampled_at"], packet["sequence"])
        arrival = finish + 0.1 + distance / 1500.0
        self._record("send", now, **details, sent_at=now, finished_at=finish,
                     arrived_at=arrival, loss_probability=probability, slot=slot)
        if draw < probability:
            self.tx_losses += 1
            self._push(finish, "lost", {"details": details, "probability": probability})
        else:
            packet = copy.deepcopy(packet)
            packet["last_sent_at"] = now
            packet["last_edge"] = edge
            self._push(arrival, "arrival", packet)

    def _schedule_one(self, now: float, positions: np.ndarray):
        self._scheduler_pending = False
        if now < self._busy_until - 1e-10:
            self._schedule(self._busy_until)
            return
        slot = int(math.floor((now + 1e-10) / self.dt))
        used = self.slot_bytes.get(slot, {"management": 0, "data": 0})
        capacity = self.bandwidth * self.dt
        management, data = self._waiting["management"], self._waiting["data"]
        if management and (used["management"] < 0.2 * capacity or not data):
            category = "management"
        elif data:
            category = "data"
        elif management:
            category = "management"
        else:
            return
        self._transmit(self._waiting[category].pop(0), now, positions)
        self._schedule(max(now, self._busy_until))

    def _arrival(self, packet: dict, now: float):
        hop = packet["hop"]
        source, node = packet["path"][hop:hop + 2]
        edge = packet["last_edge"]
        details = {key: packet[key] for key in ("kind", "source", "destination", "sampled_at", "path", "version", "bytes")}
        details.update(hop=hop, hop_source=source, hop_destination=node, edge=edge)
        if not self.fault_process.physical_edges(now)[edge]:
            self.tx_losses += 1
            self._record("drop", now, **details, reason="link_or_receiver_failed_in_flight", transmitted=True)
            return
        if not packet["management"] and (self.installed_versions[node] != packet["version"] or not self.installed[node, edge]):
            self._record("drop", now, **details, reason="receiver_version_not_installed", transmitted=True)
            return
        if not packet["management"]:
            self._delivery_seen[edge] = now
        self._record("arrive", now, **details, sent_at=packet["last_sent_at"], arrived_at=now)
        if hop + 2 < len(packet["path"]):
            packet["hop"] += 1
            self._queue(packet, now)
            return
        kind = packet["kind"]
        if kind == "_topology":
            if packet["version"] <= self.installed_versions[node]:
                return
            self.installed_versions[node] = packet["version"]
            self.installed[node] = np.asarray(packet["payload"]["edges"], dtype=bool)
            self._management_paths[node] = tuple(packet["path"])
            self._record("install", now, node=node, path=packet["path"], version=packet["version"],
                         edges=self.installed[node].tolist())
            self._flood(kind, node, packet["payload"], packet["path"], packet["sampled_at"], now, packet["version"])
        elif kind == "_discovery":
            # Periodic discovery advertises the current root configuration in
            # the same already-budgeted packet. A missed initial install can
            # therefore recover without a new selection or business-packet ARQ.
            if packet["version"] > self.installed_versions[node]:
                self.installed_versions[node] = packet["version"]
                self.installed[node] = np.asarray(packet["payload"]["edges"], dtype=bool)
                self._record("install", now, node=node, path=packet["path"], version=packet["version"],
                             edges=self.installed[node].tolist(), via="discovery")
            generation = packet["payload"]["generation"]
            if generation <= self._discovery_seen[node]:
                return
            self._discovery_seen[node] = generation
            self._management_paths[node] = tuple(packet["path"])
            self._flood(kind, node, packet["payload"], packet["path"], packet["sampled_at"], now, packet["version"])
            self._start_probes(node, generation, packet["sampled_at"], now)
        elif kind == "_probe":
            path = (node, *reversed(packet["payload"]["return_path"]))
            report = self._packet("_probe_report", node, 0, packet["payload"], packet["sampled_at"],
                                  path, packet["version"], 64, True)
            self._queue(report, now)
        elif kind == "_probe_report":
            self._accept_probe(packet, now)
        else:
            delivery = {key: copy.deepcopy(packet[key]) for key in
                        ("kind", "source", "destination", "payload", "sampled_at", "path", "version")}
            delivery.update(arrived_at=now, consumed_at=now)
            self._deliveries.append(delivery)
            self._record("deliver", now, **{key: delivery[key] for key in delivery
                                           if key not in ("payload", "consumed_at")})

    def _accept_probe(self, packet: dict, now: float):
        edge = int(packet["payload"]["edge"])
        generation = int(packet["payload"]["generation"])
        self._probe_confirmed.add((generation, edge))
        # A late old report cannot replace fresher root information.
        if packet["sampled_at"] <= self._edge_sampled[edge]:
            return
        self._edge_success[edge] = 0.8 * self._edge_success[edge] + 0.2
        self._edge_delay[edge] = now - packet["sampled_at"]
        self._edge_seen[edge] = now
        self._edge_sampled[edge] = packet["sampled_at"]
        self._record("probe_report", now, edge=edge, success=True, sampled_at=packet["sampled_at"],
                     path=packet["path"], version=packet["version"], delay=self._edge_delay[edge])

    def _check_fault(self, now: float):
        stage = (self.fault_process.active(now), tuple(self.fault_process.physical_edges(now)),
                 tuple(self.fault_process.online_mask(now)))
        if stage != self._fault_stage:
            self._record("fault_state", now, family=self.fault.family, level=self.fault.level,
                         active=stage[0], physical_edges=[EDGES[i] for i, value in enumerate(stage[1]) if value],
                         online_mask=[bool(value) for value in stage[2]],
                         snr_center=self.fault_process.snr_center.tolist(), snr_radius=self.fault_process.snr_radius)
            self._fault_stage = stage

    def _run(self, until: float, positions: np.ndarray):
        if not math.isfinite(until) or until < self.now - 1e-9:
            raise ValueError("network time must be finite and chronological")
        while self._pending and self._pending[0][0] <= until + 1e-10:
            now, _, event, packet = heapq.heappop(self._pending)
            self._check_fault(now)
            self.now = now
            if event == "ready":
                self._waiting["management" if packet["management"] else "data"].append(packet)
                self._schedule(now)
            elif event == "schedule":
                self._schedule_one(now, positions)
            elif event == "arrival":
                self._arrival(packet, now)
            elif event == "lost":
                self._record("drop", now, **packet["details"], reason="channel_or_hard_fault",
                             transmitted=True, loss_probability=packet["probability"])
            elif event == "probe_timeout":
                key = (packet["generation"], packet["edge"])
                if key not in self._probe_confirmed:
                    self._edge_success[packet["edge"]] *= 0.8
                    self._record("probe_timeout", now, **packet)
        self._check_fault(until)
        self.now = max(self.now, until)

    def advance(self, until: float, positions) -> list[dict]:
        self._run(float(until), self._positions(positions))
        deliveries, self._deliveries = self._deliveries, []
        for delivery in deliveries:
            delivery["consumed_at"] = float(until)
            self._record("consume", until, **{key: delivery[key] for key in delivery if key != "payload"})
        return deliveries

    def received_state(self, now: float) -> dict:
        age = np.maximum(0.0, now - self._edge_seen)
        sample_age = np.maximum(0.0, now - self._edge_sampled)
        return {"edge_success": self._edge_success.copy(), "edge_delay": self._edge_delay.copy(),
                "edge_seen": self._edge_seen.copy(), "edge_age": age,
                "edge_sampled_at": self._edge_sampled.copy(),
                "allowed": (age <= 2.0 + 1e-9) & (sample_age <= 2.0 + 1e-9)}

    def metric_snapshot(self, now: float, positions) -> dict:
        self._positions(positions)
        physical = self.fault_process.physical_edges(now)
        online = self.fault_process.online_mask(now)
        installed = np.array([self.installed_versions[u] == self.version
                              and self.installed_versions[v] == self.version
                              and self.installed[u, index] and self.installed[v, index]
                              for index, (u, v) in enumerate(EDGES)])
        graph = installed & physical
        reachable = sum(self._path(0, node, graph) is not None for node in range(1, 5) if online[node])
        delivery = now - self._delivery_seen <= 1.0
        return {"connectivity_ratio": reachable / max(1, int(np.sum(online[1:]))),
                "coverage_ratio": reachable / 4.0, "online_mask": online.copy(),
                "physical_edges": [edge for index, edge in enumerate(EDGES) if physical[index]],
                "selected_edges": [edge for index, edge in enumerate(EDGES) if self.selected_edges[index]],
                "installed_edges": [edge for index, edge in enumerate(EDGES) if installed[index]],
                "delivery_edges": [edge for index, edge in enumerate(EDGES) if delivery[index]],
                "physical_mask": physical.copy(), "installed_mask": installed,
                "selected_mask": self.selected_edges.copy(), "delivery_mask": delivery,
                "tx_attempts": self.tx_attempts, "tx_losses": self.tx_losses,
                "capacity_rejects": self.capacity_rejects, "bytes_sent": self.bytes_sent,
                "management_bytes": self.management_bytes, "data_bytes": self.data_bytes,
                "per": self.tx_losses / max(1, self.tx_attempts),
                "pending_hops": len(self._pending) + sum(map(len, self._waiting.values())),
                "version": self.version, "snr_center": self.fault_process.snr_center.copy(),
                "snr_radius": self.fault_process.snr_radius}
