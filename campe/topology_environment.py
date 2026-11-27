"""Explicit active-topology protocol. The released environments are untouched.

The original physical integrator advances once per control interval. Acoustic
commands accepted within that interval take effect at the next control boundary.
Only arrived telemetry is exposed to the surface controller.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .aerial import AerialConfig, UAVModel
from .config import DomainConfig, SimConfig, ideal_gap
from .environment import PursuitEnv
from .messaging import MessageQueue, RadioConfig, RadioLink
from .topology_network import AcousticNetwork, FaultSpec
from .topology_policy import EDGES, ActiveSensingPlanner, TargetFilter


@dataclass(frozen=True)
class TopologyConfig:
    aerial: AerialConfig = field(default_factory=AerialConfig)
    radio: RadioConfig = field(default_factory=RadioConfig)
    decision_period: float = 1.0
    visual_fusion: bool = True


class TopologyEnv(PursuitEnv):
    """Surface CAMPE controller, causal multihop network and aerial sensing."""

    def __init__(self, cfg: SimConfig, policy, fault: FaultSpec | None = None,
                 uav_mode: str = "active", seed: int = 0,
                 settings: TopologyConfig | None = None, record: bool = True):
        if cfg.n_auv < 2 or not math.isclose(cfg.dt, 0.5):
            raise ValueError("the topology protocol requires n_auv >= 2 and dt=0.5 s")
        if uav_mode not in {"active", "follow"}:
            raise ValueError("uav_mode must be active or follow")
        self.topology_policy = policy
        self.fault_spec = fault or FaultSpec()
        self.uav_mode = uav_mode
        self.settings = settings or TopologyConfig()
        self.record = record
        super().__init__(cfg, seed)

    def reset(self):
        # PursuitEnv.__init__ dispatches here. Avoid using the previous episode's
        # estimator from observe() while rebuilding the original water state.
        self._topology_ready = False
        super().reset()
        n_auv = self.cfg.n_auv
        self.network = AcousticNetwork(self.seed, self.fault_spec, dt=self.cfg.dt,
                                       bandwidth=self.cfg.total_bandwidth, n_auv=n_auv)
        self.network.record_events = self.record
        self.rf_queue = MessageQueue()
        self.radio = RadioLink(self.settings.radio, self.seed + 191_003,
                               self.rf_queue, slot_duration=self.cfg.dt)
        self.uav = UAVModel(self.settings.aerial, self.cfg.arena_size,
                            self.usv_pos, self.seed + 191_001)
        self.filter = TargetFilter(np.r_[self.cached_target, self.cached_target_vel])
        self.sensing = ActiveSensingPlanner(self.settings.aerial, self.settings.radio)
        self.held_commands = np.zeros((n_auv, 2))
        self.executed_commands = np.zeros((n_auv, 2))
        self.reported_commands = np.zeros((n_auv, 2))
        self.uplink_sample = np.zeros(n_auv)
        self._source_received = np.full(n_auv, -1.0)
        self.telemetry_epochs = {}
        self._last_feedback_epoch = -1.0
        self.downlink_sample = np.full(n_auv, -np.inf)
        self._last_air_sample = -1.0
        self._last_waypoint_sample = -1.0
        self.camera_observation = None
        self.aerial_observation = None
        self.source_updates = self.delivered_updates = 0
        self.switching_count = self.edge_edits = 0
        self.selected_edges = []
        self._previous_selection = None
        self._policy_record = None
        self._step_snapshot = None
        self._last_tx = self._last_loss = 0
        self._step_per = 0.0
        self._management_tick = -1
        self.trace_rows = []
        self.local_events = []
        self._topology_ready = True
        self._record()
        return self.observe(DomainConfig())

    def _positions(self):
        return np.vstack((self.usv_pos, self.auv_pos))

    def estimated_geometry(self, target=None):
        target = self.cached_target if target is None else target
        rel = self.cached_auv - target
        radius = np.linalg.norm(rel, axis=1)
        angles = np.sort(np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2 * np.pi))
        gap = float(np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])))
        error = float(np.mean(np.abs(radius - self.cfg.desired_radius)))
        distance = np.linalg.norm(self.cached_auv[:, None] - self.cached_auv[None, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        min_pair = float(distance.min())
        radial = math.exp(-error / self.cfg.radial_tolerance)
        gap_score = math.exp(-1.35 * max(0.0, gap / ideal_gap(self.cfg.n_auv) - 1))
        score = .48 * radial + .42 * gap_score + .10 * min(1, min_pair / self.cfg.safety_distance)
        stable = (gap <= self.cfg.capture_gap_multiplier * ideal_gap(self.cfg.n_auv)
                  and error <= self.cfg.radial_tolerance and gap <= np.pi
                  and min_pair >= self.cfg.collision_distance)
        return dict(max_gap=gap, radius_error=error, min_pair=min_pair,
                    score=float(score), stable=float(stable), target_inside=float(gap <= np.pi))

    def _escape_risk(self, geom):
        if not getattr(self, "_topology_ready", False):
            return super()._escape_risk(geom)
        return self._estimated_risk(geom, self.cached_target)

    def _estimated_risk(self, geom, target):
        offset = np.linalg.norm(target - self.cached_auv.mean(axis=0))
        return float(np.clip(.45 * np.clip(geom["max_gap"] / (1.8 * ideal_gap(self.cfg.n_auv)), 0, 1.5)
                             + .35 * np.clip(geom["radius_error"] / (2 * self.cfg.radial_tolerance), 0, 1.5)
                             + .20 * offset / 18, 0, 1.5))

    def plan_usv(self, planner, drift, geom):
        # Surface motion uses arrived estimates, including the risk calculation.
        return super().plan_usv(planner, drift, self.estimated_geometry())

    def control_info(self, target=None):
        target = self.cached_target if target is None else target
        geom = self.estimated_geometry(target)
        return {**geom, "risk": self._estimated_risk(geom, target), "aoi": float(self.aoi.mean()),
                "per": float(self.per_ema.mean()), "control_ratio": self.control_ratio,
                "current_displacement_x": 0.0, "current_displacement_y": 0.0}

    def observe(self, domain):
        if not getattr(self, "_topology_ready", False):
            return super().observe(domain)
        # No instantaneous remote self_pos/auv_vel side channel in this protocol.
        return {"self_pos": self.cached_auv.astype(np.float32).copy(),
                "team_pos": self.cached_auv.astype(np.float32).copy(),
                "target_pos": self.cached_target.astype(np.float32).copy(),
                "target_vel": self.cached_target_vel.astype(np.float32).copy(),
                "auv_vel": self.cached_auv_vel.astype(np.float32).copy(),
                "usv_pos": self.usv_pos.astype(np.float32).copy(),
                "aoi": self.aoi.astype(np.float32).copy(),
                "per": self.per_ema.astype(np.float32).copy(),
                "phase": np.array([(self.step_id % max(self.usv_period, 1)) / max(self.usv_period, 1)], np.float32),
                "control_ratio": np.array([self.control_ratio], np.float32)}

    def policy_state(self):
        now = self.step_id * self.cfg.dt
        state = self.network.received_state(now)
        state.update(positions=np.vstack((self.usv_pos, self.cached_auv)),
                     aoi=self.aoi.copy(), target_mean=self.filter.mean.copy(),
                     target_cov=self.filter.covariance.copy(),
                     previous_edges=np.array([edge in self.selected_edges for edge in self.network.edges], float),
                     budget=1.0)
        return state

    def _prepare(self, command, domain, learning_active):
        now = self.step_id * self.cfg.dt
        self._step_snapshot = self._positions().copy()
        self.filter.predict_to(now)
        tick = int(math.floor(now / self.settings.decision_period + 1e-9))
        if tick > self._management_tick:
            self.network.discover(now, self._step_snapshot)
            state = self.policy_state()
            if hasattr(self.topology_policy, "act"):
                selected, self._policy_record = self.topology_policy.act(
                    state, deterministic=not getattr(self, "training", False))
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
            waypoint = self.sensing.waypoint(self.uav, self.usv_pos.copy(), self.filter, self.uav_mode)
            distance = float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0]))
            self.radio.send(distance=distance, time=now, sampled_at=now, kind="uav_waypoint",
                            source="usv", receiver="uav", payload={"waypoint": waypoint})
        # Both modes sample the same camera model at the same source times.
        theta = domain.current_turn_rate * now
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        current = rotation @ np.array([domain.current_x, domain.current_y])
        current += domain.current_gust * np.array([np.sin(.075 * now + .4), np.cos(.061 * now - .7)])
        exposure = self.uav.observe(self.target_pos, self.usv_pos, current, now)
        self.camera_observation = exposure
        if exposure["time"] > self._last_air_sample:
            self._last_air_sample = exposure["time"]
            self.radio.send(distance=float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0])),
                            time=now, sampled_at=exposure["time"], kind="aerial_observation",
                            source="uav", receiver="usv", payload=exposure)
        for i in range(self.cfg.n_auv):
            payload = {"position": self.auv_pos[i] + domain.localization_noise * self.sensor_auv_noise[self.step_id, i],
                       "velocity": self.auv_vel[i].copy(),
                       "target": self.target_pos + domain.localization_noise * self.sensor_target_noise[self.step_id, i],
                       "target_cov": np.eye(2) * .25 ** 2,
                       # Position at this boundary resulted from the preceding
                       # interval, not the command about to run in this interval.
                       "executed_command": self.prev_cmd[i].copy()}
            self.source_updates += 2
            self.network.send("uplink", i + 1, 0, payload, now, now, self._step_snapshot, 512)
            self.network.send("command", 0, i + 1, {"velocity": np.asarray(command[i]).copy()},
                              now, now, self._step_snapshot, 64)
        if learning_active:
            self.network.send("adaptation", 1 + self.step_id % self.cfg.n_auv, 0, {"active": float(learning_active)},
                              now, now, self._step_snapshot, int(self.cfg.learning_packet_bytes))

    def _consume(self, delivery):
        kind = delivery["kind"]
        sampled = float(delivery["sampled_at"])
        payload = delivery["payload"]
        if kind == "uplink":
            i = int(delivery["source"]) - 1
            if sampled <= self._source_received[i]:
                return
            self._source_received[i] = sampled
            self.uplink_sample[i] = sampled
            self.cached_auv[i] = payload["position"]
            self.cached_auv_vel[i] = payload["velocity"]
            self.reported_commands[i] = payload["executed_command"]
            self.telemetry_epochs.setdefault(sampled, {})[i] = copy.deepcopy(payload)
            for old in sorted(self.telemetry_epochs)[:-32]:
                del self.telemetry_epochs[old]
            self.filter.update(payload["target"], payload["target_cov"], sampled)
            self.delivered_updates += 1
        elif kind == "command":
            i = int(delivery["destination"]) - 1
            if sampled <= self.downlink_sample[i]:
                return
            self.downlink_sample[i] = sampled
            self.held_commands[i] = np.asarray(payload["velocity"]).copy()
            self.delivered_updates += 1

    def _communicate(self, domain):
        # Called once by the unchanged physical integrator, after water motion.
        start = self.step_id * self.cfg.dt
        end = start + self.cfg.dt
        substeps = int(round(self.cfg.dt / self.settings.aerial.substep))
        for index in range(substeps + 1):
            now = start + index * self.cfg.dt / substeps
            self.filter.predict_to(now)
            for delivery in self.network.advance(now, self._step_snapshot):
                self._consume(delivery)
            for packet in self.rf_queue.pop_due(now):
                accepted = False
                if packet.kind == "uav_waypoint" and packet.sampled_at > self._last_waypoint_sample:
                    self.uav.waypoint = np.asarray(packet.payload["waypoint"]).copy()
                    self._last_waypoint_sample = packet.sampled_at
                    accepted = True
                elif packet.kind == "aerial_observation":
                    old = -1 if self.aerial_observation is None else self.aerial_observation["time"]
                    if packet.sampled_at > old:
                        self.aerial_observation = copy.deepcopy(packet.payload)
                        if self.settings.visual_fusion and packet.payload["target"] is not None:
                            self.filter.update(packet.payload["target"], packet.payload["target_cov"], packet.sampled_at)
                        accepted = True
                self.rf_queue.record("consume" if accepted else "stale", packet, now)
            if index < substeps:
                self.uav.advance(self.cfg.dt / substeps)
        self.filter.predict_to(end)
        self.prev_cached_target = self.cached_target.copy()
        self.cached_target = self.filter.mean[:2].copy()
        self.cached_target_vel = self.filter.mean[2:].copy()
        self.aoi = end - self.uplink_sample
        stats = self.network.metric_snapshot(end, self._positions())
        attempts = int(stats["tx_attempts"]) - self._last_tx
        losses = int(stats["tx_losses"]) - self._last_loss
        self._step_per = losses / attempts if attempts else 0.0
        self._last_tx, self._last_loss = int(stats["tx_attempts"]), int(stats["tx_losses"])
        # Global channel counters are evaluator-only. The controller learns
        # link quality solely from reports that have reached the USV.
        received = self.network.received_state(end)
        for i in range(self.cfg.n_auv):
            reached = {0: []}
            while i + 1 not in reached:
                additions = {}
                for edge in self.selected_edges:
                    index = self.network.edge_index[edge]
                    if not received["allowed"][index]:
                        continue
                    a, b = edge
                    if a in reached and b not in reached:
                        additions[b] = reached[a] + [index]
                    if b in reached and a not in reached:
                        additions[a] = reached[b] + [index]
                if not additions:
                    break
                reached.update(additions)
            route = reached.get(i + 1)
            estimated_loss = 1 - float(np.prod(received["edge_success"][route])) if route else 1.0
            self.per_ema[i] = .92 * self.per_ema[i] + .08 * estimated_loss
        self.packet_attempts, self.packet_losses = self._last_tx, self._last_loss
        self.control_bytes = float(stats["bytes_sent"])
        self.last_control_bytes_step = 0.0  # parent cannot add untransported status bytes

    def feedback_transition(self, observation):
        """Return only coherent, consecutive arrived full-team telemetry pairs.

        The original shared adapter expects a synchronous multi-AUV transition.
        Missing or asynchronously sampled nodes must not be fabricated as zero
        motion. An incomplete epoch therefore cannot update that adapter.
        """
        n_auv = self.cfg.n_auv
        complete = [at for at, samples in self.telemetry_epochs.items() if len(samples) == n_auv]
        for at in sorted(complete):
            before = at - self.cfg.dt
            if at <= self._last_feedback_epoch or before not in complete:
                continue
            first, second = copy.deepcopy(observation), copy.deepcopy(observation)
            for item, sample_time in ((first, before), (second, at)):
                packets = self.telemetry_epochs[sample_time]
                item["self_pos"] = np.asarray([packets[i]["position"] for i in range(n_auv)], np.float32)
                item["team_pos"] = item["self_pos"].copy()
                item["auv_vel"] = np.asarray([packets[i]["velocity"] for i in range(n_auv)], np.float32)
            executed = np.asarray([self.telemetry_epochs[at][i]["executed_command"] for i in range(n_auv)])
            self._last_feedback_epoch = at
            return first, second, executed
        return None

    def step(self, command, domain=None, planner="full_mpc", drift=0.0, learning_active=0.0):
        domain = domain or DomainConfig()
        self.executed_commands = self.held_commands.copy()
        self._prepare(command, domain, learning_active)
        observation, reward, done, _ = super().step(self.executed_commands, domain, planner, drift, 0.0)
        self._record()
        return observation, reward, done, self.control_info()

    def _record(self):
        if not self.record:
            return
        now = self.step_id * self.cfg.dt
        stats = self.network.metric_snapshot(now, self._positions())
        geom = self._geometry()
        online = np.asarray(stats["online_mask"], bool)[1:]
        timely = (now - self.uplink_sample <= 2) & (now - self.downlink_sample <= 2)
        row = {**stats, **geom, "time_s": now, "aoi_mean": float(self.aoi.mean()),
               "aoi_online_mean": float(self.aoi[online].mean()) if online.any() else 0.0,
               "aoi_p95": float(np.quantile(self.aoi, .95)), "aoi_max": float(self.aoi.max()),
               "per": self._step_per, "timely_ratio": float(timely.mean()),
               "source_updates": self.source_updates, "delivered_updates": self.delivered_updates,
               "switching_count": self.switching_count, "edge_edits": self.edge_edits,
               "selected_edges": self.selected_edges, "uav_x": self.uav.pos[0],
               "uav_y": self.uav.pos[1], "uav_z": self.uav.pos[2], "uav_energy": self.uav.energy,
               "usv_x": self.usv_pos[0], "usv_y": self.usv_pos[1],
               "target_x": self.target_pos[0], "target_y": self.target_pos[1],
               "estimated_target_x": self.cached_target[0], "estimated_target_y": self.cached_target[1],
               "target_error": float(np.linalg.norm(self.cached_target - self.target_pos)),
               "rf_bytes": self.radio.bytes_sent,
               "topology_version": getattr(self.network, "version", 0),
               "fault_active": self.network.fault_process.active(now),
               "strength": self.fault_spec.level if now >= self.fault_spec.start else 0}
        for i in range(self.cfg.n_auv):
            row.update({f"auv{i}_x": self.auv_pos[i, 0], f"auv{i}_y": self.auv_pos[i, 1],
                        f"node{i+1}_aoi": self.aoi[i],
                        f"command{i}_sampled_at": None if not np.isfinite(self.downlink_sample[i]) else self.downlink_sample[i],
                        f"executed{i}_x": self.executed_commands[i, 0],
                        f"executed{i}_y": self.executed_commands[i, 1]})
        for key in ("selected_edges", "physical_edges", "installed_edges", "online_mask"):
            if key in row:
                value = row[key].tolist() if isinstance(row[key], np.ndarray) else row[key]
                row[key] = json.dumps(value)
        self.trace_rows.append(row)

    def events_frame(self):
        events = [dict(item, medium="acoustic") for item in self.network.events]
        events += [dict(item, medium="rf") for item in self.rf_queue.events]
        events += self.local_events
        return pd.DataFrame(events)

    def trace_frame(self):
        return pd.DataFrame(self.trace_rows)
