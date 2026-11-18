"""Latent world and sensor models for the independent tri-domain protocol."""
from __future__ import annotations

import copy
import math

import numpy as np

from .config import DomainConfig
from .tri_config import TriDomainConfig


def module_seed(seed: int, constant: int) -> int:
    """Adapt an isolated SeedSequence to APIs that require an integer seed."""
    return int(np.random.SeedSequence([seed, constant]).generate_state(1, dtype=np.uint32)[0])


class TargetDepth:
    def __init__(self, cfg: TriDomainConfig, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x444550]))
        self.phase = float(rng.uniform(0.0, 2.0 * math.pi))

    def baseline(self, time: float) -> float:
        c = self.cfg
        return c.depth_base + c.depth_amplitude * math.sin(2 * math.pi * time / c.depth_period + self.phase)

    def value(self, time: float, events=()) -> float:
        for start, end, deep in events:
            if start <= time < start + self.cfg.depth_ramp:
                fraction = (time - start) / self.cfg.depth_ramp
                return (1.0 - fraction) * self.baseline(start) + fraction * deep
            if start + self.cfg.depth_ramp <= time <= end:
                return float(deep)
            if end < time < end + self.cfg.depth_ramp:
                fraction = (time - end) / self.cfg.depth_ramp
                return (1.0 - fraction) * deep + fraction * self.baseline(end + self.cfg.depth_ramp)
        return self.baseline(time)


class LayeredCurrent:
    def __init__(self, cfg: TriDomainConfig, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x435552]))
        count = cfg.sim.max_steps + 2
        self.ou = np.zeros((count, 2), dtype=np.float64)
        decay = math.exp(-cfg.ou_theta * cfg.sim.dt)
        noise_scale = cfg.ou_sigma * math.sqrt((1.0 - decay ** 2) / (2.0 * cfg.ou_theta))
        noise = rng.normal(size=(count - 1, 2))
        for index in range(1, count):
            self.ou[index] = decay * self.ou[index - 1] + noise_scale * noise[index - 1]
        self.ou.setflags(write=False)

    def _base(self, step: int, domain: DomainConfig) -> np.ndarray:
        t = step * self.cfg.sim.dt
        theta = domain.current_turn_rate * t
        rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        gust = domain.current_gust * np.array([math.sin(0.075 * t + 0.4), math.cos(0.061 * t - 0.7)])
        return rotation @ np.array([domain.current_x, domain.current_y]) + gust

    def _spatial(self, positions, step: int, domain: DomainConfig) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64)
        t = step * self.cfg.sim.dt
        return 0.10 * domain.current_gust * np.stack([
            np.sin(positions[..., 1] / 19.0 + 0.03 * t),
            np.cos(positions[..., 0] / 23.0 - 0.025 * t),
        ], axis=-1)

    def deep(self, positions, step: int, domain: DomainConfig) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64)
        center = self.cfg.sim.arena_size * 0.5
        shear = domain.current_shear * np.stack([
            (positions[..., 1] - center) / self.cfg.sim.arena_size,
            -(positions[..., 0] - center) / self.cfg.sim.arena_size,
        ], axis=-1)
        return self.cfg.kappa * self._base(step, domain) + self._spatial(positions, step, domain) + shear + self.ou[step]

    def surface(self, xy, step: int, domain: DomainConfig, wind=(0.0, 0.0)) -> np.ndarray:
        return self._base(step, domain) + np.asarray(wind, dtype=np.float64) + self._spatial(xy, step, domain)


class Sonar:
    def __init__(self, cfg: TriDomainConfig, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x534F4E]))
        shape = (cfg.sim.max_steps + 1, cfg.sim.n_auv)
        self.detection_draws = rng.random(shape)
        self.noise = rng.normal(size=(*shape, 2))
        self.detection_draws.setflags(write=False)
        self.noise.setflags(write=False)

    def sample(self, step: int, auv_positions, target_position, domain: DomainConfig,
               bias_fault=None, failed=None) -> dict:
        positions = np.asarray(auv_positions, dtype=np.float64)
        target = np.asarray(target_position, dtype=np.float64)
        distance = np.linalg.norm(positions - target, axis=1)
        c = self.cfg
        probability = c.sonar_p0 * np.clip(1.0 - (distance - c.sonar_r_full) / (c.sonar_r_max - c.sonar_r_full), 0.0, 1.0)
        if failed is not None:
            probability = np.where(failed, 0.0, probability)
        sigma = (0.25 + 0.02 * distance) * domain.localization_noise / 0.25
        bias = np.array([domain.localization_bias_x, domain.localization_bias_y])
        faults = np.zeros_like(positions) if bias_fault is None else np.asarray(bias_fault, dtype=np.float64)
        measurements = target + 0.55 * bias + faults + sigma[:, None] * self.noise[step]
        detected = self.detection_draws[step] < probability
        measurements[~detected] = np.nan
        return {"detected": detected.copy(), "measurements": measurements, "variance": sigma ** 2,
                "distance": distance, "probability": probability}


class UAVSensing:
    def __init__(self, cfg: TriDomainConfig, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x554653]))
        exposures = int(math.ceil(cfg.sim.max_steps * cfg.sim.dt / cfg.aerial.camera_period)) + 2
        self.fault_draws = rng.random((exposures, 3))
        self.fault_draws.setflags(write=False)

    def observe(self, uav, target_xy, usv_xy, surface_current, time, depth, *,
                p_fa=0.0, bias=(0.0, 0.0), occluded=False) -> tuple[dict, dict]:
        observation = uav.observe(target_xy, usv_xy, surface_current, time,
                                  target_depth=depth, occluded=occluded)
        exposure = observation["exposure"]
        draw, radial_draw, angle_draw = self.fault_draws[exposure]
        true_detected = observation["target"] is not None
        if true_detected:
            observation["target"] = observation["target"] + np.asarray(bias)
        false_alarm = bool(draw < p_fa)
        if false_alarm:
            radius = float(observation["effective_radius"]) * math.sqrt(radial_draw)
            angle = 2.0 * math.pi * angle_draw
            observation["target"] = observation["sensor_xy"] + radius * np.array([math.cos(angle), math.sin(angle)])
            observation["confidence"] = 0.6
        evaluation = copy.deepcopy(observation)
        evaluation.update(true_detected=true_detected, false_alarm=false_alarm)
        payload = {key: copy.deepcopy(value) for key, value in observation.items()
                   if key not in {"target_depth", "occluded", "detection_probability", "effective_radius"}}
        variance = (self.cfg.aerial.surface_noise * (1.0 + self.cfg.aerial.sea_state)) ** 2
        payload["surface_cov"] = np.eye(2) * variance
        return payload, evaluation
