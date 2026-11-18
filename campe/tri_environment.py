"""Causal P0 world for UAV--USV--AUV experiments, independent of legacy modes.

The inherited physical step and capture histories remain the evaluation path.
Only arrived telemetry populates planning caches. Oracle is explicitly the sole
exception to the measurement-only information boundary.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import math

import numpy as np

from .aerial import UAVModel
from .environment import PursuitEnv, _clip_norm
from .config import ideal_gap
from .messaging import MessageQueue, Packet, RadioLink
from .tri_config import (TriDomainConfig, FeatureFlags, scenario_state, dive_events,
                         current_change_times)
from .tri_world import TargetDepth, LayeredCurrent, Sonar, UAVSensing, module_seed


class TriDomainEnv(PursuitEnv):
    def __init__(self, config: TriDomainConfig, flags: FeatureFlags, scenario: str, seed: int = 0):
        if flags.fusion not in {"legacy", "oracle"} or flags.uav_mode not in {"none", "patrol"}:
            raise NotImplementedError("P0 supports C0, C1 and explicitly labelled Oracle only")
        self.tri_config = config
        self.flags = flags
        self.scenario = scenario
        if config.sim.n_auv != 4 or config.sim.dt != 0.5:
            raise ValueError("The three-domain protocol requires four AUVs and dt=0.5 s")
        super().__init__(config.sim, seed)

    def reset(self):
        super().reset()
        settings = self.tri_config
        self.depth = TargetDepth(settings, self.seed)
        self.layered_current = LayeredCurrent(settings, self.seed)
        self.sonar = Sonar(settings, self.seed)
        self.uav_sensing = UAVSensing(settings, self.seed)
        self.message_queue = MessageQueue()
        self.acoustic_queue = MessageQueue()
        self.radio = RadioLink(settings.radio, module_seed(self.seed, 0x545246),
                               self.message_queue, slot_duration=self.cfg.dt)
        air = replace(settings.aerial, speed=settings.patrol_speed) if self.flags.uav_mode == "patrol" else settings.aerial
        self.uav = UAVModel(air, self.cfg.arena_size, self.usv_pos,
                            module_seed(self.seed, 0x54414952))
        self.evidence_draws = np.random.default_rng(np.random.SeedSequence(
            [self.seed, 0x455649])).random((self.cfg.max_steps + 1, self.cfg.n_auv))
        self._packet_sequence = 0
        self._last_telemetry_sample = np.zeros(self.cfg.n_auv)
        self._last_observation_sample = -1.0
        self._last_waypoint_sample = -1.0
        self._last_exposure_sent = -1.0
        self._evidence_receipts = {}
        self._effective_evidence_sample = -1.0
        self.effective_evidence = None
        self.evidence_effective_count = 0
        self.evidence_broadcasts = 0
        self.camera_observation = None
        self.aerial_observation = None
        self.camera_observations = 0
        self.camera_detections = 0
        self.camera_true_detections = 0
        self.need_bytes = 0.0
        self.evidence_bytes = 0.0
        self.last_evidence_bytes_step = 0.0
        self.last_need_bytes_step = 0.0
        self.slot_usage = []
        self.target_cov = np.eye(4, dtype=np.float64)
        self.current_estimate = np.zeros(2)
        self.current_cov = np.eye(2, dtype=np.float64)
        self.kappa_hat = 1.0
        self.source_health = {**{f"sonar_{i}": 0.9 for i in range(4)},
                              "uav_vision": 0.9, "uav_current": 0.9, "auv_residual": 0.9}
        self.needs_T = self.needs_C = 0.5
        self.need_i = np.zeros(4)
        self.joint_iterations = 0
        self.joint_displacement = 0.0
        self.cusum_alarms = 0
        self._planned_this_step = False
        self._last_true_current = np.zeros((4, 2))
        self._air_motion_ok = True
        self._last_sonar = None
        self._state = scenario_state(self.scenario, 0, settings)
        if self.flags.oracle:
            self._update_oracle(self._state.domain)
        return self.observe(self._state.domain)

    def _current(self, domain):
        current = self.layered_current.deep(self.auv_pos, self.step_id, domain)
        self._last_true_current = current.copy()
        return current

    def estimated_geometry(self):
        if self.flags.oracle:
            return self._geometry()
        rel = self.cached_auv - self.cached_target
        radii = np.linalg.norm(rel, axis=1)
        angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
        ordered = np.sort(angles)
        gaps = np.diff(np.r_[ordered, ordered[0] + 2.0 * math.pi])
        max_gap = float(np.max(gaps))
        radius_error = float(np.mean(np.abs(radii - self.cfg.desired_radius)))
        radial_score = math.exp(-radius_error / max(self.cfg.radial_tolerance, 1e-6))
        gap_excess = max(0.0, max_gap / ideal_gap(self.cfg.n_auv) - 1.0)
        gap_score = math.exp(-1.35 * gap_excess)
        pairwise = self.cached_auv[:, None, :] - self.cached_auv[None, :, :]
        dist = np.linalg.norm(pairwise + np.eye(self.cfg.n_auv)[:, :, None] * 1e6, axis=2)
        min_pair = float(np.min(dist))
        safety_score = min(1.0, min_pair / self.cfg.safety_distance)
        score = float(0.48 * radial_score + 0.42 * gap_score + 0.10 * safety_score)
        target_inside = bool(max_gap <= math.pi + 1e-8)
        return {"max_gap": max_gap, "radius_error": radius_error, "min_pair": min_pair,
                "score": score, "target_inside": float(target_inside),
                "stable": float(max_gap <= self.cfg.capture_gap_multiplier * ideal_gap(self.cfg.n_auv)
                                and radius_error <= self.cfg.radial_tolerance and target_inside
                                and min_pair >= self.cfg.collision_distance)}

    def _escape_risk(self, geom):
        # Parent plan_usv also calls this helper: passing estimated geometry
        # alone would still leak truth through its original centroid term.
        if self.flags.oracle:
            centroid_offset = np.linalg.norm(self.target_pos - np.mean(self.auv_pos, axis=0))
        else:
            centroid_offset = np.linalg.norm(self.cached_target - np.mean(self.cached_auv, axis=0))
        gap_risk = np.clip(geom["max_gap"] / (1.8 * ideal_gap(self.cfg.n_auv)), 0.0, 1.5)
        radial_risk = np.clip(geom["radius_error"] / (2.0 * self.cfg.radial_tolerance), 0.0, 1.5)
        return float(np.clip(0.45 * gap_risk + 0.35 * radial_risk
                             + 0.20 * centroid_offset / 18.0, 0.0, 1.5))

    def _fim(self, usv=None, auv=None):
        return super()._fim(usv, self.cached_auv if auv is None else auv)

    def controller_info(self):
        geom = self.estimated_geometry()
        return {**geom, "risk": self._escape_risk(geom),
                "aoi": float(np.mean(self.aoi)), "per": float(np.mean(self.per_ema)),
                "control_ratio": self.control_ratio,
                "current_displacement_x": 0.0, "current_displacement_y": 0.0}

    def plan_usv(self, planner, drift, geom):
        if self.flags.oracle:
            self.cached_target = self.target_pos.copy()
            self.cached_target_vel = self.target_vel.copy()
        previous_plan = self.last_usv_plan
        result = super().plan_usv(planner, drift, self.estimated_geometry())
        self._planned_this_step = self.last_usv_plan != previous_plan
        return result

    def _update_oracle(self, domain):
        self.cached_target = self.target_pos.copy()
        self.cached_target_vel = self.target_vel.copy()
        self.target_cov = np.eye(4) * 1e-9
        self.current_estimate = np.mean(self.layered_current.deep(self.auv_pos, self.step_id, domain), axis=0)
        self.current_cov = np.zeros((2, 2))

    def _oracle_evidence(self, domain):
        now = self.step_id * self.cfg.dt
        changes = [time for time in current_change_times(self.scenario, self.tri_config) if time <= now]
        return {"c_deep": np.mean(self.layered_current.deep(self.auv_pos, self.step_id, domain), axis=0),
                "tr_P_c": 0.0, "change_flag": float(bool(changes)),
                "change_age": now - changes[-1] if changes else 0.0,
                "reliability": 1.0, "maneuver_prob": 0.0, "oracle": True}

    def _receive_evidence(self, version: int, receiver: int, ev: dict):
        """The shared adapter can use a broadcast only after two recipients."""
        if receiver not in range(self.cfg.n_auv):
            raise ValueError("invalid evidence receiver")
        entry = self._evidence_receipts.setdefault(version, {"receivers": set(), "evidence": copy.deepcopy(ev)})
        entry["receivers"].add(receiver)
        if len(entry["receivers"]) >= 2 and version > self._effective_evidence_sample:
            self.effective_evidence = copy.deepcopy(entry["evidence"])
            if self.effective_evidence["change_flag"]:
                sampled = self.effective_evidence.get("sampled_at", version * self.cfg.dt)
                self.effective_evidence["_change_at"] = sampled - self.effective_evidence["change_age"]
            self._effective_evidence_sample = version
            self.evidence_effective_count += 1

    def _send_evidence(self, domain, base_per, distances):
        if not self._planned_this_step or not (self.flags.evidence_gate or self.flags.evidence_prior):
            return
        if not self.flags.oracle:
            return  # Other evidence sources belong to the gated P1/P2 stages.
        now = self.step_id * self.cfg.dt
        size = self.tri_config.evidence_packet_bytes
        self.last_evidence_bytes_step = float(size)
        self.evidence_bytes += size
        self.evidence_broadcasts += 1
        ev = copy.deepcopy(self._oracle_snapshot)
        ev["sampled_at"] = now
        for i in range(self.cfg.n_auv):
            if self.evidence_draws[self.step_id, i] < base_per[i]:
                continue
            arrival = now + size / self.cfg.total_bandwidth + distances[i] / 1500.0 + 0.10
            packet = Packet(self._packet_sequence, "environment_evidence", "usv", f"auv_{i}",
                            now, now, arrival, size, {"version": self.step_id, "evidence": ev})
            self._packet_sequence += 1
            self.acoustic_queue.enqueue(packet)

    def _communicate(self, domain):
        """Copy of the legacy scheduler with finite sonar and metered evidence.

        The delivery phase is separate from generation: no sampled state enters
        a cache before its packet's propagation/processing delay has elapsed.
        """
        c = self.cfg
        distances = np.linalg.norm(self.auv_pos - self.usv_pos, axis=1)
        acoustic = np.clip((distances / c.acoustic_range) ** 2, 0.0, 0.62)
        midpoint = 0.5 * (self.auv_pos + self.usv_pos[None, :])
        shadow_centers = np.array([[68.0, 118.0], [138.0, 76.0]])
        shadow_distance = np.linalg.norm(midpoint[:, None, :] - shadow_centers[None, :, :], axis=2)
        shadow = np.max(np.exp(-0.5 * (shadow_distance / 24.0) ** 2), axis=1)
        temporal_fade = 0.5 + 0.5 * math.sin(0.11 * self.step_id + 0.4 * self.seed)
        base_per = np.clip(domain.packet_loss + acoustic + domain.channel_shadow * shadow * temporal_fade,
                           0.0, 0.96)
        base_per[np.asarray(self._state.acoustic_outage, dtype=bool)] = 1.0
        self.last_evidence_bytes_step = 0.0
        self.last_need_bytes_step = 0.0
        self._send_evidence(domain, base_per, distances)
        control_budget = max(0.0, c.total_bandwidth * c.dt * self.control_ratio
                             - self.last_evidence_bytes_step)
        packet_capacity = int(control_budget / max(c.control_packet_bytes, 1.0))
        attempts_per_step = min(c.max_retransmissions, packet_capacity // max(c.n_auv, 1))
        attempt_budget = np.full(c.n_auv, attempts_per_step, dtype=np.int64)
        priority_extras = 0
        if (self.active_planner == "full_mpc" and c.mpc_priority_retransmission and packet_capacity > 0
                and (float(np.mean(self.per_ema)) >= c.mpc_priority_per_threshold
                     or float(np.max(self.aoi)) >= c.mpc_priority_aoi_threshold)):
            remaining = max(0, packet_capacity - int(np.sum(attempt_budget)))
            rel = self.cached_auv - self.cached_target[None, :]
            radii = np.linalg.norm(rel, axis=1)
            angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
            order = np.argsort(angles)
            sorted_angles = angles[order]
            gaps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2.0 * math.pi])
            angular_pressure = np.zeros(c.n_auv, dtype=np.float64)
            for rank, index in enumerate(order):
                angular_pressure[index] = max(gaps[rank - 1], gaps[rank])
            angular_pressure = np.clip(angular_pressure / max(ideal_gap(c.n_auv), 1e-6) - 0.75,
                                       0.0, 1.5) / 1.5
            radial_pressure = np.clip(np.abs(radii - c.desired_radius)
                                      / max(2.0 * c.radial_tolerance, 1e-6), 0.0, 1.0)
            geometry_priority = 0.62 * angular_pressure + 0.38 * radial_pressure
            # The physical channel probability is latent. Retain the legacy
            # priority formula but estimate this term from received caches.
            assumed_attempts = max(1, min(c.max_retransmissions,
                                          packet_capacity // max(c.n_auv, 1)))
            predicted_delivery = self._prospective_link_quality(self.usv_pos, self.cached_auv)
            estimated_base_per = np.clip((1.0 - predicted_delivery) ** (1.0 / assumed_attempts), 0.0, 1.0)
            priority_score = (0.52 * self.per_ema + 0.18 * np.clip(self.aoi / 3.0, 0.0, 1.0)
                              + 0.30 * estimated_base_per
                              + max(0.0, c.mpc_geometry_priority_weight) * geometry_priority)
            priority_order = list(np.argsort(-priority_score))
            while remaining > 0:
                assigned = False
                for index in priority_order:
                    if attempt_budget[index] >= c.max_retransmissions:
                        continue
                    attempt_budget[index] += 1
                    remaining -= 1
                    priority_extras += 1
                    assigned = True
                    if remaining <= 0:
                        break
                if not assigned:
                    break
        if self.active_planner == "full_mpc":
            self.full_mpc_priority_extra_history.append(float(priority_extras))
        samples = self.sonar.sample(self.step_id, self.auv_pos, self.target_pos, domain,
                                    self._state.sonar_bias, self._state.sonar_failed)
        self._last_sonar = samples
        step_packet_attempts = 0
        self.aoi += c.dt
        self.target_measurement_age += 1
        if int(np.sum(attempt_budget)) <= 0:
            self.per_ema = 0.90 * self.per_ema + 0.10
        sampled_at = (self.step_id + 1) * c.dt
        for i in range(c.n_auv):
            burst_draw = self.channel_draws[self.step_id, i, 0, 0]
            if self.burst_state[i]:
                self.burst_state[i] = burst_draw < (0.52 + 0.40 * domain.burst_loss)
            else:
                self.burst_state[i] = burst_draw < 0.08 * domain.burst_loss
            success = False
            for attempt in range(int(attempt_budget[i])):
                per = 1.0 if self._state.acoustic_outage[i] else min(0.98, base_per[i] + (0.52 if self.burst_state[i] else 0.0))
                lost = self.channel_draws[self.step_id, i, attempt, 1] < per
                self.packet_attempts += 1
                step_packet_attempts += 1
                self.packet_losses += int(lost)
                self.per_ema[i] = 0.92 * self.per_ema[i] + 0.08 * float(lost)
                if not lost:
                    success = True
                    break
            if not success:
                continue
            fault = self.sensor_fault_draws[self.step_id, i] < domain.sensor_fault
            noise_scale = domain.localization_noise * (5.0 if fault else 1.0)
            bias = np.array([domain.localization_bias_x, domain.localization_bias_y])
            observed_auv = self.auv_pos[i] + bias + noise_scale * self.sensor_auv_noise[self.step_id, i]
            delay = distances[i] / 1500.0 + 0.10 + self.sensor_aoi_jitter[self.step_id, i]
            payload = {"index": i, "position": observed_auv,
                       "target": samples["measurements"][i].copy() if samples["detected"][i] else None,
                       "target_variance": float(samples["variance"][i])}
            packet = Packet(self._packet_sequence, "auv_telemetry", f"auv_{i}", "usv",
                            sampled_at, sampled_at, sampled_at + delay,
                            int(c.control_packet_bytes), payload)
            self._packet_sequence += 1
            self.acoustic_queue.enqueue(packet)
        control_bytes = step_packet_attempts * c.control_packet_bytes
        self.control_bytes += control_bytes
        self.last_control_bytes_step = control_bytes + self.last_evidence_bytes_step

    def _deliver_water(self, now):
        noisy_targets, variances = [], []
        for packet in self.acoustic_queue.pop_due(now):
            if packet.kind == "environment_evidence":
                self._receive_evidence(packet.payload["version"], int(packet.receiver.rsplit("_", 1)[1]),
                                       packet.payload["evidence"])
                self.acoustic_queue.record("consume", packet, now)
                continue
            i = packet.payload["index"]
            if packet.sampled_at <= self._last_telemetry_sample[i]:
                self.acoustic_queue.record("stale", packet, now)
                continue
            elapsed = max(self.cfg.dt, packet.sampled_at - self._last_telemetry_sample[i])
            observed_auv = np.asarray(packet.payload["position"]).copy()
            if self.active_planner == "full_mpc" and self.cfg.mpc_robust_information_filter:
                predicted_auv = self.cached_auv[i] + self.cached_auv_vel[i] * elapsed
                limit = max(0.0, self.cfg.mpc_innovation_slack) + 1.25 * self.cfg.auv_max_speed * elapsed
                observed_auv = predicted_auv + _clip_norm((observed_auv - predicted_auv)[None, :], limit)[0]
            observed_velocity = _clip_norm(((observed_auv - self.cached_auv[i]) / elapsed)[None, :],
                                           1.25 * self.cfg.auv_max_speed)[0]
            self.cached_auv_vel[i] = 0.78 * self.cached_auv_vel[i] + 0.22 * observed_velocity
            self.cached_auv[i] = observed_auv
            self.aoi[i] = max(0.0, now - packet.sampled_at)
            self._last_telemetry_sample[i] = packet.sampled_at
            if packet.payload["target"] is not None:
                noisy_targets.append(packet.payload["target"])
                variances.append(packet.payload["target_variance"])
            self.acoustic_queue.record("consume", packet, now)
        if noisy_targets and not self.flags.oracle:
            self._legacy_target_update(np.asarray(noisy_targets), np.asarray(variances))

    def _legacy_target_update(self, target_samples, variances):
        c = self.cfg
        measurement = np.mean(target_samples, axis=0)
        if self.active_planner == "full_mpc" and c.mpc_robust_information_filter and len(target_samples) >= 2:
            coordinate_median = np.median(target_samples, axis=0)
            residual = np.linalg.norm(target_samples - coordinate_median[None, :], axis=1)
            mad = float(np.median(residual))
            huber_radius = max(0.75, 2.5 * mad)
            weights = np.minimum(1.0, huber_radius / np.maximum(residual, 1e-6))
            measurement = np.sum(weights[:, None] * target_samples, axis=0) / max(float(np.sum(weights)), 1e-6)
            target_prediction = self.cached_target + self.cached_target_vel * c.dt
            limit = max(0.0, c.mpc_innovation_slack) + 1.35 * c.target_max_speed * c.dt
            measurement = target_prediction + _clip_norm((measurement - target_prediction)[None, :], limit)[0]
        self.prev_cached_target = self.cached_target.copy()
        self.cached_target = 0.68 * measurement + 0.32 * self.cached_target
        velocity = (self.cached_target - self.prev_cached_target) / max(c.dt, 1e-6)
        self.cached_target_vel = 0.72 * self.cached_target_vel + 0.28 * velocity
        self.last_target_measurement = measurement.copy()
        self.target_measurement_age = 0
        # P0 legacy filtering has no probabilistic target model; this is only
        # an explicitly labelled independent-noise covariance diagnostic.
        self.target_cov[:2, :2] = (0.32 ** 2 * self.target_cov[:2, :2]
                                         + 0.68 ** 2 * np.eye(2) * np.mean(variances) / len(variances))

    def patrol_waypoint(self, now):
        angle = self.tri_config.patrol_speed * now / self.tri_config.patrol_radius
        center = np.full(2, self.cfg.arena_size * 0.5)
        return np.r_[center + self.tri_config.patrol_radius * np.array([math.cos(angle), math.sin(angle)]),
                     self.tri_config.patrol_altitude]

    def _prepare_air(self, domain, now):
        if self.flags.uav_mode == "none":
            return
        distance = float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0.0]))
        if self._planned_this_step:
            self.radio.send(distance=distance, time=now, sampled_at=now, kind="uav_waypoint",
                            source="usv", receiver="uav", payload={"waypoint": self.patrol_waypoint(now)},
                            blackout=self._state.rf_blackout)
        surface = self.layered_current.surface(self.uav.pos[:2], self.step_id, domain, self._state.surface_wind)
        payload, evaluation = self.uav_sensing.observe(
            self.uav, self.target_pos, self.usv_pos, surface, now,
            self.depth.value(now, dive_events(self.scenario, self.tri_config)),
            p_fa=self._state.uav_false_alarm, bias=self._state.uav_bias, occluded=self._state.occluded)
        self.camera_observation = evaluation
        if payload["time"] <= self._last_exposure_sent:
            return
        self._last_exposure_sent = payload["time"]
        self.camera_observations += 1
        self.camera_detections += int(payload["target"] is not None)
        self.camera_true_detections += int(evaluation.get("true_detected", False))
        self.radio.send(distance=distance, time=now, sampled_at=payload["time"], kind="aerial_observation",
                        source="uav", receiver="usv", payload=payload, blackout=self._state.rf_blackout)

    def _deliver_air(self, now):
        for packet in self.message_queue.pop_due(now):
            if packet.kind == "uav_waypoint":
                accepted = packet.sampled_at > self._last_waypoint_sample
                if accepted:
                    self.uav.waypoint = np.asarray(packet.payload["waypoint"]).copy()
                    self._last_waypoint_sample = packet.sampled_at
            elif packet.kind == "aerial_observation":
                accepted = packet.sampled_at > self._last_observation_sample
                if accepted:
                    self.aerial_observation = copy.deepcopy(packet.payload)
                    self._last_observation_sample = packet.sampled_at
            else:
                raise ValueError(f"unknown aerial packet kind {packet.kind}")
            self.message_queue.record("consume" if accepted else "stale", packet, now)

    def _advance_air(self, start):
        if self.flags.uav_mode == "none":
            return
        steps = max(1, int(math.ceil(self.cfg.dt / self.tri_config.aerial.substep)))
        dt = self.cfg.dt / steps
        self._deliver_air(start)
        for i in range(steps):
            before = self.uav.vel.copy()
            self.uav.advance(dt)
            air = self.uav.config
            self._air_motion_ok &= bool(air.min_altitude - 1e-9 <= self.uav.pos[2] <= air.max_altitude + 1e-9
                                        and np.linalg.norm(self.uav.vel) <= air.speed + 1e-9
                                        and np.linalg.norm(self.uav.vel - before) <= air.accel * dt + 1e-9)
            self._deliver_air(start + (i + 1) * dt)

    def step(self, command, domain=None, planner="full_mpc", drift=0.0, learning_active=0.0):
        self._state = scenario_state(self.scenario, self.step_id, self.tri_config)
        domain = self._state.domain if domain is None else domain
        start = self.step_id * self.cfg.dt
        if self.flags.oracle:
            self._oracle_snapshot = self._oracle_evidence(domain)
        # Snapshot sensing precedes all underwater physics and aerial motion.
        self._planned_this_step = self.step_id - self.last_usv_plan >= self.usv_period
        self._prepare_air(domain, start)
        previous_learning = self.learning_bytes
        _, reward, done, _ = super().step(command, domain, planner, drift, learning_active)
        self._advance_air(start)
        self._deliver_water(self.step_id * self.cfg.dt)
        if self.flags.oracle:
            self._update_oracle(domain)
        if self.effective_evidence is not None:
            if self.effective_evidence["change_flag"]:
                self.effective_evidence["change_age"] = (self.step_id * self.cfg.dt
                                                        - self.effective_evidence["_change_at"])
        self.target_cov[:2, :2] += np.eye(2) * 0.01 * self.cfg.dt if not self.flags.oracle else 0.0
        self.slot_usage.append({"step": self.step_id - 1,
                                "control": self.last_control_bytes_step - self.last_evidence_bytes_step,
                                "need": self.last_need_bytes_step,
                                "evidence": self.last_evidence_bytes_step,
                                "learning": self.learning_bytes - previous_learning})
        return self.observe(domain), reward, done, self.controller_info()

    def evaluation_state(self):
        """Truth for post-step metrics only; never feed this to a decision maker."""
        return {"truth_current": self._last_true_current.copy(),
                "current_true": np.mean(self._last_true_current, axis=0),
                "target_depth": self.depth.value(self.step_id * self.cfg.dt,
                                                  dive_events(self.scenario, self.tri_config)),
                "oracle": self.flags.oracle}

    def aerial_summary(self):
        consumed = [event for event in self.message_queue.events if event["event"] == "consume"]
        return {"uav_enabled": self.flags.uav_mode != "none", "uav_energy": self.uav.energy,
                "uav_distance": self.uav.distance, "rf_bytes": self.radio.bytes_sent,
                "camera_observations": self.camera_observations, "camera_detections": self.camera_detections,
                "camera_true_detections": self.camera_true_detections,
                "aerial_motion_constraints_ok": self._air_motion_ok,
                "rf_budget_ok": all(value <= self.tri_config.radio.bandwidth * self.cfg.dt + 1e-9
                                    for value in self.radio.slot_bytes.values()),
                "rf_causality_ok": all(event["sampled_at"] <= event["sent_at"] <= event["arrived_at"]
                                       <= event["consumed_at"] + 1e-9 for event in consumed)}
