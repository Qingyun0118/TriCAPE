"""Three-dimensional UAV motion and nadir-camera measurements.

The flight model is a bounded point mass. Camera projection assumes a flat sea
surface and accounts for refraction at the air-water interface. Energy is a
power-model estimate in joules, rather than a calibrated airframe model.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np


def _finite_vector(value: Sequence[float], size: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain {size} finite coordinates")
    return vector.copy()


def _limit_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    magnitude = float(np.linalg.norm(vector))
    return vector * min(1.0, limit / max(magnitude, 1e-12))


@dataclass(frozen=True)
class AerialConfig:
    altitude: float = 40.0
    min_altitude: float = 10.0
    max_altitude: float = 80.0
    speed: float = 8.0
    accel: float = 3.0
    substep: float = 0.05
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_fov: float = 90.0
    camera_period: float = 0.5
    target_depth: float = 5.0
    max_visible_depth: float = 8.0
    detection_base: float = 0.95
    attenuation: float = 0.12
    sea_state: float = 0.2
    camera_noise: float = 0.5
    surface_noise: float = 0.08

    def __post_init__(self) -> None:
        names = (
            "altitude", "min_altitude", "max_altitude", "speed", "accel",
            "substep", "camera_fov", "camera_period", "target_depth",
            "max_visible_depth", "detection_base", "attenuation", "sea_state",
            "camera_noise", "surface_noise",
        )
        if any(not math.isfinite(float(getattr(self, name))) for name in names):
            raise ValueError("aerial parameters must be finite")
        if not 0.0 < self.min_altitude <= self.altitude <= self.max_altitude:
            raise ValueError("altitude must lie within positive altitude limits")
        if min(self.speed, self.accel, self.substep, self.camera_period) <= 0.0:
            raise ValueError("speed, accel, substep and camera_period must be positive")
        if not 0.0 < self.camera_fov < 180.0:
            raise ValueError("camera_fov must lie between 0 and 180 degrees")
        if min(self.target_depth, self.max_visible_depth, self.attenuation,
               self.camera_noise, self.surface_noise) < 0.0:
            raise ValueError("depth, attenuation and noise parameters must be nonnegative")
        if not 0.0 <= self.detection_base <= 1.0 or not 0.0 <= self.sea_state <= 1.0:
            raise ValueError("detection_base and sea_state must lie in [0, 1]")
        _finite_vector(self.wind, 3, "wind")


class UAVModel:
    """A positive-up aerial vehicle above the simulator's horizontal arena.

    ``vel`` is air-relative velocity. Wind adds ground drift. A critically damped
    waypoint controller supplies acceleration, and all integration substeps obey
    the configured acceleration and airspeed bounds.
    """

    def __init__(
        self, config: AerialConfig, arena_size: float,
        initial_xy: Sequence[float], seed: int,
    ):
        if not math.isfinite(arena_size) or arena_size <= 0.0:
            raise ValueError("arena_size must be positive and finite")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        xy = _finite_vector(initial_xy, 2, "initial_xy")
        if np.any(xy < 0.0) or np.any(xy > arena_size):
            raise ValueError("initial_xy must lie inside the arena")
        self.config = config
        self.arena_size = float(arena_size)
        self.seed = int(seed)
        self.pos = np.r_[xy, config.altitude]
        self.vel = np.zeros(3, dtype=np.float64)
        self.waypoint = self.pos.copy()
        self.energy = 0.0
        self.distance = 0.0
        self.time = 0.0
        self._last_exposure = -1
        self._last_measurement: Optional[dict] = None
        self._last_observation_time = -math.inf

    def advance(
        self, dt: float, waypoint: Optional[Sequence[float]] = None,
        wind: Optional[Sequence[float]] = None,
    ) -> None:
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and nonnegative")
        c = self.config
        if waypoint is not None:
            desired = np.asarray(waypoint, dtype=np.float64)
            if desired.shape == (2,):
                desired = np.r_[desired, c.altitude]
            self.waypoint = _finite_vector(desired, 3, "waypoint")
            self.waypoint[:2] = np.clip(self.waypoint[:2], 0.0, self.arena_size)
            self.waypoint[2] = np.clip(self.waypoint[2], c.min_altitude, c.max_altitude)
        airflow = _finite_vector(c.wind if wind is None else wind, 3, "wind")
        steps = max(1, int(math.ceil(dt / c.substep)))
        step_dt = dt / steps
        for _ in range(steps):
            # Wind compensation is available to the local waypoint controller.
            acceleration = _limit_norm(self.waypoint - self.pos - 2.0 * (self.vel + airflow), c.accel)
            self.vel = _limit_norm(self.vel + step_dt * acceleration, c.speed)
            previous = self.pos.copy()
            self.pos += step_dt * (self.vel + airflow)
            lower = np.array([0.0, 0.0, c.min_altitude])
            upper = np.array([self.arena_size, self.arena_size, c.max_altitude])
            clipped = np.clip(self.pos, lower, upper)
            hit = self.pos != clipped
            self.pos = clipped
            self.vel[hit] = -airflow[hit]
            self.vel = _limit_norm(self.vel, c.speed)
            self.distance += float(np.linalg.norm(self.pos - previous))
            power = (80.0 + 3.0 * float(np.dot(self.vel, self.vel))
                     + 2.0 * float(np.dot(acceleration, acceleration))
                     + 12.0 * max(0.0, float(self.vel[2])))
            self.energy += step_dt * power
        self.time += dt

    def _footprint_radius(self, depth: float) -> float:
        air_angle = math.radians(self.config.camera_fov / 2.0)
        water_angle = math.asin(math.sin(air_angle) / 1.333)
        return self.pos[2] * math.tan(air_angle) + depth * math.tan(water_angle)

    def project(self, xy: Sequence[float], depth: float = 0.0) -> Optional[np.ndarray]:
        """Project to normalized circular image coordinates, without noise.

        A result has norm at most one. Points outside the field of view return
        ``None``. Depth is positive below the sea surface. Water visibility is
        evaluated separately by :meth:`observe`.
        """
        point = _finite_vector(xy, 2, "xy")
        if not math.isfinite(depth) or depth < 0.0:
            raise ValueError("depth must be finite and nonnegative")
        displacement = point - self.pos[:2]
        radius = float(np.linalg.norm(displacement))
        if radius > self._footprint_radius(depth) + 1e-10:
            return None
        if radius < 1e-12:
            return np.zeros(2, dtype=np.float64)
        half_fov = math.radians(self.config.camera_fov / 2.0)
        low, high = 0.0, half_fov
        # Solve Snell's-law ray geometry at a flat air-water interface.
        for _ in range(40):
            angle = 0.5 * (low + high)
            water_angle = math.asin(math.sin(angle) / 1.333)
            horizontal = self.pos[2] * math.tan(angle) + depth * math.tan(water_angle)
            if horizontal < radius:
                low = angle
            else:
                high = angle
        image_radius = math.tan(0.5 * (low + high)) / math.tan(half_fov)
        return displacement * min(1.0, image_radius) / radius

    def observe(
        self, target_xy: Sequence[float], usv_xy: Sequence[float],
        surface_current: Sequence[float], time: float, *,
        occluded: bool = False, target_depth: Optional[float] = None,
    ) -> dict:
        """Sample one exposure, returning a copy when queried within its period.

        Noise is indexed by exposure number, so skipping an exposure does not
        shift later samples. ``usv_visible`` indicates whether the returned
        noisy USV coordinate is available to a visual fusion consumer.
        """
        if not math.isfinite(time) or time < 0.0:
            raise ValueError("time must be finite and nonnegative")
        if time + 1e-12 < self._last_observation_time:
            raise ValueError("observation times must be nondecreasing")
        target = _finite_vector(target_xy, 2, "target_xy")
        usv = _finite_vector(usv_xy, 2, "usv_xy")
        current = _finite_vector(surface_current, 2, "surface_current")
        c = self.config
        depth = c.target_depth if target_depth is None else float(target_depth)
        if not math.isfinite(depth) or depth < 0.0:
            raise ValueError("target_depth must be finite and nonnegative")
        exposure = int(math.floor((time + 1e-12) / c.camera_period))
        self._last_observation_time = float(time)
        if exposure == self._last_exposure:
            return copy.deepcopy(self._last_measurement)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x554156, exposure]))
        detected_draw = float(rng.random())
        target_noise, usv_noise, current_noise = rng.normal(size=(3, 2))
        projected = self.project(target, depth)
        in_view = projected is not None
        image_radius = 1.0 if projected is None else float(np.linalg.norm(projected))
        detection_probability = float(np.clip(
            c.detection_base * math.exp(-c.attenuation * depth)
            * (1.0 - 0.55 * c.sea_state) * (1.0 - 0.25 * image_radius ** 2),
            0.0, 1.0,
        ))
        visible = in_view and depth <= c.max_visible_depth and not occluded
        if not visible:
            detection_probability = 0.0
        detected = detected_draw < detection_probability
        # Ground-plane localization uncertainty grows with height, depth, waves
        # and oblique viewing. This is reported to the USV fusion layer.
        sigma = (c.camera_noise * (self.pos[2] / 40.0)
                 * (1.0 + c.attenuation * depth + c.sea_state + image_radius ** 2))
        result = {
            "time": float(time),
            "target": target + sigma * target_noise if detected else None,
            "target_cov": np.eye(2, dtype=np.float64) * sigma ** 2,
            "confidence": detection_probability if detected else 0.0,
            "detection_probability": detection_probability,
            "usv_pos": usv + c.camera_noise * (self.pos[2] / 40.0) * usv_noise,
            "usv_visible": bool(not occluded and self.project(usv) is not None),
            "surface_current": current + c.surface_noise * (1.0 + c.sea_state) * current_noise,
            "sea_state": c.sea_state,
            "sensor_xy": self.pos[:2].copy(),
            "sensor_pos": self.pos.copy(),
            "effective_radius": self._footprint_radius(depth),
            "target_depth": depth,
            "occluded": bool(occluded),
            "exposure": exposure,
        }
        self._last_exposure = exposure
        self._last_measurement = copy.deepcopy(result)
        return result
