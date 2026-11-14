"""Independent UAV extension that preserves the released underwater protocol.

Every underwater update and controller observation is inherited unchanged from
PursuitEnv. Aerial observations are recorded for future information-fusion work
and never enter the estimator, planner, acoustic budget, or command path.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd

from .aerial import AerialConfig, UAVModel
from .config import DomainConfig, SimConfig
from .environment import PursuitEnv
from .messaging import MessageQueue, RadioConfig, RadioLink


@dataclass(frozen=True)
class LegacyAerialConfig:
    aerial: AerialConfig = field(default_factory=AerialConfig)
    radio: RadioConfig = field(default_factory=RadioConfig)
    uav_enabled: bool = True
    fault: str = "normal"
    fault_start: float = 30.0
    fault_end: float = 60.0

    def __post_init__(self):
        if self.fault not in {"normal", "visual_occlusion", "rf_blackout"}:
            raise ValueError("legacy aerial faults may affect only vision or radio")
        numbers = (self.fault_start, self.fault_end)
        if not all(math.isfinite(float(value)) for value in numbers):
            raise ValueError("legacy aerial parameters must be finite")
        if not 0 <= self.fault_start < self.fault_end:
            raise ValueError("fault window must satisfy 0 <= start < end")


class LegacyAerialEnv(PursuitEnv):
    """Original water simulation plus an independently clocked aerial sidecar."""

    def __init__(self, cfg: SimConfig, aerial_config: LegacyAerialConfig | None = None, seed: int = 0):
        self.aerial_config = aerial_config or LegacyAerialConfig()
        ticks = self.aerial_config.aerial.camera_period / cfg.dt
        if ticks < 1 or not math.isclose(ticks, round(ticks), abs_tol=1e-9):
            raise ValueError("camera_period must be an integer multiple of the AUV control interval")
        super().__init__(cfg, seed)

    def reset(self):
        # Original reset completes before rebuilding the independent air state.
        observation = super().reset()
        settings = self.aerial_config
        self.message_queue = MessageQueue()
        self.radio = RadioLink(settings.radio, self.seed + 191_003, self.message_queue, slot_duration=self.cfg.dt)
        self.uav = UAVModel(settings.aerial, self.cfg.arena_size, self.usv_pos, self.seed + 191_001)
        self.aerial_observation = None  # USV cache, populated by arrived RF only
        self.camera_observation = None  # UAV-local exposure, never a control input
        self._last_waypoint_sample = -1.0
        self._last_observation_sample = -1.0
        self._last_exposure_sent = -1.0
        self.camera_observations = 0
        self.camera_detections = 0
        self._air_motion_ok = True
        self.aerial_trace_rows = []
        self._record_air()
        return observation

    def _air_fault(self, name, now):
        settings = self.aerial_config
        return settings.fault == name and settings.fault_start <= now < settings.fault_end

    def _prepare_air(self, domain, now):
        settings = self.aerial_config
        if not settings.uav_enabled:
            return
        distance = float(np.linalg.norm(self.uav.pos - np.r_[self.usv_pos, 0.0]))
        blackout = self._air_fault("rf_blackout", now)
        self.radio.send(distance=distance, time=now, sampled_at=now,
                        kind="uav_waypoint", source="usv", receiver="uav",
                        payload={"waypoint": np.r_[self.usv_pos.copy(), settings.aerial.altitude]}, blackout=blackout)
        theta = domain.current_turn_rate * now
        rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        surface_current = rotation @ np.array([domain.current_x, domain.current_y])
        surface_current += domain.current_gust * np.array([math.sin(0.075 * now + 0.4), math.cos(0.061 * now - 0.7)])
        exposure = self.uav.observe(self.target_pos, self.usv_pos, surface_current, now,
                                    occluded=self._air_fault("visual_occlusion", now))
        self.camera_observation = exposure
        if exposure["time"] <= self._last_exposure_sent:
            return
        self._last_exposure_sent = exposure["time"]
        self.camera_observations += 1
        self.camera_detections += int(exposure["target"] is not None)
        self.radio.send(distance=distance, time=now, sampled_at=exposure["time"],
                        kind="aerial_observation", source="uav", receiver="usv",
                        payload=exposure, blackout=blackout)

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
                raise ValueError(f"unknown aerial packet kind: {packet.kind}")
            self.message_queue.record("consume" if accepted else "stale", packet, now)

    def _advance_air(self, start):
        if not self.aerial_config.uav_enabled:
            return
        steps = max(1, int(math.ceil(self.cfg.dt / self.aerial_config.aerial.substep)))
        dt = self.cfg.dt / steps
        self._deliver_air(start)
        config = self.aerial_config.aerial
        for index in range(steps):
            before = self.uav.vel.copy()
            self.uav.advance(dt)
            self._air_motion_ok &= bool(
                config.min_altitude - 1e-9 <= self.uav.pos[2] <= config.max_altitude + 1e-9
                and np.linalg.norm(self.uav.vel) <= config.speed + 1e-9
                and np.linalg.norm(self.uav.vel - before) <= config.accel * dt + 1e-9
            )
            self._deliver_air(start + (index + 1) * dt)

    def step(self, command, domain, planner, drift, learning_active=0.0):
        start = self.step_id * self.cfg.dt
        self._prepare_air(domain, start)
        observation, reward, done, info = super().step(command, domain, planner, drift, learning_active)
        self._advance_air(start)
        self._record_air()
        return observation, reward, done, info

    def _record_air(self):
        received = self.aerial_observation
        self.aerial_trace_rows.append({
            "time_s": self.step_id * self.cfg.dt,
            "uav_x": self.uav.pos[0], "uav_y": self.uav.pos[1], "uav_z": self.uav.pos[2],
            "uav_speed": float(np.linalg.norm(self.uav.vel)),
            "uav_energy": self.uav.energy, "uav_distance": self.uav.distance,
            "aerial_received": received is not None,
            "aerial_sampled_at": -1.0 if received is None else received["time"],
            "aerial_detected": received is not None and received["target"] is not None,
        })

    def aerial_summary(self):
        trace = pd.DataFrame(self.aerial_trace_rows)
        consumed = [event for event in self.message_queue.events if event["event"] == "consume"]
        return {
            "uav_enabled": self.aerial_config.uav_enabled,
            "aerial_state_finite": bool(np.isfinite(trace.select_dtypes(include=[np.number]).to_numpy()).all()),
            "aerial_motion_constraints_ok": self._air_motion_ok,
            "rf_budget_ok": all(value <= self.aerial_config.radio.bandwidth * self.cfg.dt + 1e-9
                                for value in self.radio.slot_bytes.values()),
            "rf_causality_ok": all(event["sampled_at"] <= event["sent_at"] <= event["arrived_at"] <= event["consumed_at"] + 1e-9
                                   for event in consumed),
            "rf_packets_sent": self.radio.packets_sent, "rf_packets_dropped": self.radio.packets_dropped,
            "rf_received": len(consumed), "rf_bytes": self.radio.bytes_sent,
            "camera_observations": self.camera_observations, "camera_detections": self.camera_detections,
            "uav_energy": self.uav.energy, "uav_distance": self.uav.distance,
        }
