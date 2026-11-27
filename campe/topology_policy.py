"""Received-information topology policies, target fusion, and aerial sensing.

This module belongs to the explicit topology experiment. It does not change the
released pursuit environment or its frozen CAMPE controller. Node zero is the
USV; nodes one through four are the AUVs. PPO samples ten continuous edge scores
and records their joint Gaussian likelihood before deterministic forest decoding.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from itertools import combinations
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .aerial import AerialConfig, UAVModel
from .messaging import RadioConfig


EDGES = tuple(combinations(range(5), 2))
STAR_EDGES = tuple((0, node) for node in range(1, 5))
FEATURE_DIM = 85
TOPOLOGY_FEATURE_DIM = FEATURE_DIM
FEATURE_VERSION = 1


def make_star_edges(n_auv: int = 4) -> tuple[tuple[int, int], ...]:
    return tuple((0, node) for node in range(1, int(n_auv) + 1))


def _infer_n_nodes(n_edges: int) -> int:
    # Solve N*(N-1)/2 = n_edges
    n = int(round((1.0 + math.sqrt(1.0 + 8.0 * n_edges)) / 2.0))
    if n < 3 or n * (n - 1) // 2 != n_edges:
        raise ValueError(f"Invalid complete-graph edge count: {n_edges}")
    return n


def _edges_for_count(n_edges: int) -> tuple[tuple[int, int], ...]:
    if n_edges == 10:
        return EDGES
    n = _infer_n_nodes(n_edges)
    return tuple(combinations(range(n), 2))


def _array(state: Mapping[str, Any], key: str, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(state[key], dtype=np.float64)
    if value.shape != shape or not np.all(np.isfinite(value)):
        raise ValueError(f"{key} must be finite with shape {shape}")
    return value


def _seen(values: Sequence[float]) -> np.ndarray:
    value = np.asarray(values)
    if value.ndim != 1 or len(value) < 3:
        raise ValueError("edge_seen must be a 1D edge sequence")
    _infer_n_nodes(len(value))
    if value.dtype == np.bool_:
        return value.copy()
    timestamps = np.asarray(value, dtype=np.float64)
    return np.isfinite(timestamps) & (timestamps >= 0.0)


def observed_allowed(state: Mapping[str, Any]) -> np.ndarray:
    """The decoder has exactly the same received-information mask as policies."""
    seen = _seen(state["edge_seen"])
    return (_array(state, "allowed", seen.shape) > 0) & seen


def build_features(state: Mapping[str, Any]) -> np.ndarray:
    """Build 85 fixed features from received caches only; ignore extra fields.

    Positions use 200 m, velocities 3.2 m/s, AoI/delays 5 s, covariance 400,
    and the already-normalized remaining budget fraction. All policies share these
    observations; neither domain labels nor actual/next link states are read.
    """
    seen = _seen(state["edge_seen"])
    allowed = observed_allowed(state)
    success = _array(state, "edge_success", (10,))
    delay = _array(state, "edge_delay", (10,))
    positions = _array(state, "positions", (5, 2))
    aoi = _array(state, "aoi", (4,))
    target = _array(state, "target_mean", (4,))
    covariance = _array(state, "target_cov", (4, 4))
    previous = _array(state, "previous_edges", (10,))
    budget = float(state["budget"])
    if not math.isfinite(budget):
        raise ValueError("budget must be finite")
    feature = np.concatenate((
        np.where(seen, success, 0.0),
        np.where(seen, np.log1p(np.maximum(delay, 0.0)) / 5.0, 0.0),
        seen.astype(np.float64), allowed.astype(np.float64),
        positions.ravel() / 200.0, aoi / 5.0,
        target / np.array([200.0, 200.0, 3.2, 3.2]),
        covariance.ravel() / 400.0, previous, [budget],
    ))
    if feature.shape != (FEATURE_DIM,):
        raise AssertionError("topology feature layout changed")
    return np.clip(feature, -10.0, 10.0).astype(np.float32)


def maximum_spanning_forest(
    weights: Sequence[float], allowed: Sequence[bool],
    edge_seen: Sequence[bool] | None = None, max_edges: int | None = None,
) -> list[tuple[int, int]]:
    """Stable Kruskal decoding, without adding unavailable edges or cycles."""
    scores = np.asarray(weights, dtype=np.float64)
    mask = np.asarray(allowed, dtype=bool)
    if scores.ndim != 1 or mask.shape != scores.shape or not np.all(np.isfinite(scores)):
        raise ValueError("weights and allowed must be matching 1D finite edge arrays")
    n_edges = len(scores)
    n_nodes = _infer_n_nodes(n_edges)
    n_auv = n_nodes - 1
    edges_list = _edges_for_count(n_edges)
    limit = n_auv if max_edges is None else int(max_edges)
    if not 0 <= limit <= n_auv:
        raise ValueError(f"max_edges must be between zero and {n_auv}")
    if edge_seen is not None:
        mask = mask & _seen(edge_seen)
    parent = list(range(n_nodes))

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    selected = []
    for index in sorted(range(n_edges), key=lambda k: (-scores[k], k)):
        if len(selected) >= limit:
            break
        if not mask[index]:
            continue
        first, second = edges_list[index]
        a, b = root(first), root(second)
        if a != b:
            parent[a] = b
            selected.append((first, second))
    return selected


def decode_edges(weights: Sequence[float], state: Mapping[str, Any]) -> list[tuple[int, int]]:
    return maximum_spanning_forest(weights, observed_allowed(state))


class FixedTopology:
    """A strictly fixed initial star: failed star edges are never repaired."""

    def __init__(self, seed: int = 0, n_auv: int = 4):
        self.n_auv = int(n_auv)
        self.star_edges = make_star_edges(self.n_auv)
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.seed = int(seed)

    def decide(self, state: Mapping[str, Any]) -> list[tuple[int, int]]:
        if "aoi" in state and len(state["aoi"]) != self.n_auv:
            return list(make_star_edges(len(state["aoi"])))
        return list(self.star_edges)


class RandomTopology:
    def __init__(self, seed: int = 0, n_auv: int = 4):
        self.n_auv = int(n_auv)
        self.n_edges = (self.n_auv + 1) * self.n_auv // 2
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x52414E44]))

    def decide(self, state: Mapping[str, Any]) -> list[tuple[int, int]]:
        n_edges = len(state["edge_seen"]) if "edge_seen" in state else self.n_edges
        return decode_edges(self.rng.random(n_edges), state)


class HeuristicTopology(FixedTopology):
    def decide(self, state: Mapping[str, Any]) -> list[tuple[int, int]]:
        n_edges = len(state["edge_success"])
        success = np.clip(_array(state, "edge_success", (n_edges,)), 0.0, 1.0)
        delay = _array(state, "edge_delay", (n_edges,))
        return decode_edges(success / np.maximum(delay, 1e-3), state)


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    epochs: int = 10
    minibatch_size: int = 256
    max_grad_norm: float = 0.5

    def __post_init__(self):
        if not (0 < self.lr and 0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("invalid PPO learning rate or discount")
        if not (0 < self.clip_ratio < 1 and self.entropy_coef >= 0 and self.value_coef >= 0):
            raise ValueError("invalid PPO loss coefficients")
        if self.epochs < 1 or self.minibatch_size < 1 or self.max_grad_norm <= 0:
            raise ValueError("PPO epochs, minibatch size and gradient bound must be positive")


class _ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(FEATURE_DIM, 128), nn.Tanh(),
                                   nn.Linear(128, 128), nn.Tanh())
        self.actor = nn.Linear(128, 10)
        self.critic = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((10,), -0.5))

    def forward(self, feature):
        hidden = self.trunk(feature)
        mean = self.actor(hidden)
        std = self.log_std.clamp(-5.0, 2.0).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std), self.critic(hidden).squeeze(-1)


class PPOTopology:
    """Independent offline-trained topology policy; ``decide`` is frozen inference."""

    def __init__(self, seed: int = 0, device: str = "cpu", config: PPOConfig | Mapping | None = None):
        self.config = config if isinstance(config, PPOConfig) else PPOConfig(**(config or {}))
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA topology training was requested but is unavailable")
        # Seed only a private CPU generator: torch.manual_seed would also seed
        # CUDA, which a CPU-only fork_rng scope would not restore.
        with torch.random.fork_rng(devices=[]):
            initialization = torch.Generator(device="cpu").manual_seed(int(seed) + 0x50504F)
            torch.set_rng_state(initialization.get_state())
            self.model = _ActorCritic()
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)
        self.metadata: dict[str, Any] = {}
        self.update_count = 0
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        """Reset policy-side sampling streams, preserving all learned parameters."""
        self.seed = int(seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x50504F]))
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed + 0x504F4C)

    def act(self, state: Mapping[str, Any], deterministic: bool = False):
        feature = build_features(state)
        self.model.eval()
        with torch.no_grad():
            distribution, value = self.model(torch.as_tensor(feature, device=self.device))
            weights = distribution.mean if deterministic else (
                distribution.mean + distribution.stddev * torch.randn(
                    distribution.mean.shape, generator=self.generator, device=self.device)
            )
            log_prob = distribution.log_prob(weights).sum()
        action = weights.cpu().numpy().copy()
        record = {"features": feature.copy(), "action": action,
                  "log_prob": float(log_prob.cpu()), "value": float(value.cpu()),
                  "allowed": observed_allowed(state).copy()}
        return maximum_spanning_forest(action, record["allowed"]), record

    def decide(self, state: Mapping[str, Any]) -> list[tuple[int, int]]:
        return self.act(state, deterministic=True)[0]

    def value(self, state: Mapping[str, Any]) -> float:
        with torch.no_grad():
            return float(self.model(torch.as_tensor(build_features(state), device=self.device))[1].cpu())

    def update(self, rollout: Sequence[Mapping[str, Any]], last_value: float | None = None) -> dict[str, float]:
        """PPO/GAE over raw Gaussian scores; decoded trees have no fake likelihood.

        Each row contains an ``act`` record, reward and done. A nonterminal final
        row additionally needs next_value, or the caller must pass last_value.
        """
        if not rollout:
            raise ValueError("PPO update requires a nonempty rollout")
        count = len(rollout)
        values = np.asarray([row["value"] for row in rollout], dtype=np.float64)
        advantages = np.empty(count, dtype=np.float64)
        running = 0.0
        for index in range(count - 1, -1, -1):
            row = rollout[index]
            terminal = bool(row["done"])
            if terminal:
                next_value = 0.0
            elif "next_value" in row:
                next_value = float(row["next_value"])
            elif index + 1 < count:
                next_value = values[index + 1]
            elif last_value is not None:
                next_value = float(last_value)
            else:
                raise ValueError("nonterminal rollout tail requires next_value or last_value")
            delta = float(row["reward"]) + self.config.gamma * next_value - values[index]
            running = delta + self.config.gamma * self.config.gae_lambda * (not terminal) * running
            advantages[index] = running
        returns = advantages + values
        if count > 1:
            advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
        features = torch.as_tensor(np.stack([row["features"] for row in rollout]), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.stack([row["action"] for row in rollout]), dtype=torch.float32, device=self.device)
        old_log_prob = torch.as_tensor([row["log_prob"] for row in rollout], dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        advantage = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        totals = np.zeros(5, dtype=np.float64)
        samples = 0
        self.model.train()
        for _ in range(self.config.epochs):
            order = self.rng.permutation(count)
            for begin in range(0, count, self.config.minibatch_size):
                selected = order[begin:begin + self.config.minibatch_size]
                distribution, prediction = self.model(features[selected])
                log_prob = distribution.log_prob(actions[selected]).sum(-1)
                log_ratio = log_prob - old_log_prob[selected]
                ratio = log_ratio.exp()
                unclipped = ratio * advantage[selected]
                clipped = ratio.clamp(1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantage[selected]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = (prediction - targets[selected]).square().mean()
                entropy = distribution.entropy().sum(-1).mean()
                loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_ratio).float().mean()
                size = len(selected)
                totals += size * np.array([float(policy_loss.detach().cpu()), float(value_loss.detach().cpu()),
                                          float(entropy.detach().cpu()), float(kl.cpu()), float(clip_fraction.cpu())])
                samples += size
        self.model.eval()
        self.update_count += 1
        return {**dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"),
                           (totals / samples).tolist())), "samples": count, "updates": self.update_count}

    def save(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = {**self.metadata, **dict(metadata or {})}
        torch.save({"format_version": 1, "feature_version": FEATURE_VERSION, "feature_dim": FEATURE_DIM,
                    "edges": EDGES, "config": asdict(self.config), "seed": self.seed,
                    "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "generator_state": self.generator.get_state().cpu(), "numpy_state": self.rng.bit_generator.state,
                    "update_count": self.update_count, "metadata": self.metadata}, destination)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu", seed: int | None = None) -> "PPOTopology":
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        if (payload.get("format_version") != 1 or payload.get("feature_version") != FEATURE_VERSION
                or payload.get("feature_dim") != FEATURE_DIM or tuple(payload.get("edges", ())) != EDGES):
            raise ValueError("incompatible topology checkpoint")
        instance = cls(payload["seed"] if seed is None else seed, device, payload["config"])
        instance.model.load_state_dict(payload["model"])
        instance.optimizer.load_state_dict(payload["optimizer"])
        instance.update_count = int(payload["update_count"])
        instance.metadata = dict(payload.get("metadata", {}))
        if seed is None:
            instance.generator.set_state(payload["generator_state"].cpu())
            instance.rng.bit_generator.state = payload["numpy_state"]
        instance.model.eval()
        return instance


class TargetFilter:
    """Constant-velocity Kalman filter over arrived target measurements.

    Delayed measurements are propagated to the current epoch using the current
    velocity, with age-dependent covariance inflation. This is a conservative
    approximation to an out-of-sequence update, not a rewind of the filter.
    Equal sample times from independent sensors are allowed; source-specific
    duplicate/stale rejection belongs to the receiving network cache.
    """

    def __init__(self, mean: Sequence[float], covariance: np.ndarray | None = None,
                 time: float = 0.0, acceleration_variance: float = 0.5):
        initial = np.asarray(mean, dtype=np.float64)
        if initial.shape == (2,):
            initial = np.r_[initial, [0.0, 0.0]]
        if initial.shape != (4,) or not np.all(np.isfinite(initial)):
            raise ValueError("target mean must contain two or four finite values")
        self.mean = initial.copy()
        self.covariance = np.diag([25.0, 25.0, 4.0, 4.0]) if covariance is None else self._covariance(covariance, 4)
        if not math.isfinite(time) or time < 0 or not math.isfinite(acceleration_variance) or acceleration_variance < 0:
            raise ValueError("filter time and acceleration variance must be finite and nonnegative")
        self.time = float(time)
        self.acceleration_variance = float(acceleration_variance)
        self.last_sampled_at = -math.inf
        self.updates = 0
        self.stale_updates = 0

    @staticmethod
    def _covariance(value, size):
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (size, size) or not np.all(np.isfinite(array)):
            raise ValueError("invalid covariance shape or entries")
        if not np.allclose(array, array.T, atol=1e-9) or np.min(np.linalg.eigvalsh(array)) < -1e-9:
            raise ValueError("covariance must be symmetric positive semidefinite")
        return 0.5 * (array + array.T)

    def predict_to(self, time: float) -> np.ndarray:
        if not math.isfinite(time) or time + 1e-12 < self.time:
            raise ValueError("target filter time must move forward")
        dt = max(0.0, float(time) - self.time)
        transition = np.eye(4)
        transition[:2, 2:] = dt * np.eye(2)
        process = self.acceleration_variance * np.block([
            [np.eye(2) * dt ** 4 / 4, np.eye(2) * dt ** 3 / 2],
            [np.eye(2) * dt ** 3 / 2, np.eye(2) * dt ** 2],
        ])
        self.mean = transition @ self.mean
        self.covariance = transition @ self.covariance @ transition.T + process
        self.covariance = 0.5 * (self.covariance + self.covariance.T)
        self.time = max(self.time, float(time))
        return self.mean.copy()

    def update(self, position: Sequence[float], R: np.ndarray, sampled_at: float) -> bool:
        measurement = np.asarray(position, dtype=np.float64)
        if measurement.shape != (2,) or not np.all(np.isfinite(measurement)):
            raise ValueError("target measurement must contain two finite coordinates")
        noise = self._covariance(R, 2)
        if not math.isfinite(sampled_at) or sampled_at < 0:
            raise ValueError("measurement timestamp must be finite and nonnegative")
        if sampled_at + 1e-12 < self.last_sampled_at:
            self.stale_updates += 1
            return False
        if sampled_at > self.time + 1e-12:
            raise ValueError("sample timestamp exceeds current filter epoch; predict to arrival time first")
        age = max(0.0, self.time - sampled_at)
        measurement = measurement + age * self.mean[2:]
        noise = noise + age ** 2 * self.covariance[2:, 2:]
        noise = noise + np.eye(2) * (self.acceleration_variance * age ** 4 / 4 + 1e-9)
        observation = np.eye(4)[:2]
        innovation_covariance = observation @ self.covariance @ observation.T + noise
        gain = np.linalg.solve(innovation_covariance, observation @ self.covariance).T
        self.mean = self.mean + gain @ (measurement - observation @ self.mean)
        residual = np.eye(4) - gain @ observation
        self.covariance = residual @ self.covariance @ residual.T + gain @ noise @ gain.T
        self.covariance = 0.5 * (self.covariance + self.covariance.T)
        self.last_sampled_at = max(self.last_sampled_at, float(sampled_at))
        self.updates += 1
        return True


class ActiveSensingPlanner:
    """Common two-second sensing planner, with no target truth or fault labels."""

    def __init__(self, aerial: AerialConfig, radio: RadioConfig, horizon: float = 2.0):
        if not math.isfinite(horizon) or horizon <= 0:
            raise ValueError("sensing horizon must be finite and positive")
        self.aerial = aerial
        self.radio = radio
        self.horizon = float(horizon)

    def _predictions(self, uav: UAVModel, candidates: np.ndarray):
        """Batch the same bounded point-mass integration as ``UAVModel.advance``."""
        config = uav.config
        count = len(candidates)
        position = np.broadcast_to(uav.pos, (count, 3)).copy()
        velocity = np.broadcast_to(uav.vel, (count, 3)).copy()
        energy = np.full(count, uav.energy, dtype=np.float64)
        lower = np.array([0.0, 0.0, config.min_altitude])
        upper = np.array([uav.arena_size, uav.arena_size, config.max_altitude])
        waypoint = np.clip(candidates, lower, upper)
        wind = np.asarray(config.wind, dtype=np.float64)
        steps = max(1, int(math.ceil(self.horizon / config.substep)))
        dt = self.horizon / steps

        def limit(vectors, maximum):
            magnitude = np.linalg.norm(vectors, axis=1)
            return vectors * np.minimum(1.0, maximum / np.maximum(magnitude, 1e-12))[:, None]

        for _ in range(steps):
            acceleration = limit(waypoint - position - 2.0 * (velocity + wind), config.accel)
            velocity = limit(velocity + dt * acceleration, config.speed)
            position += dt * (velocity + wind)
            clipped = np.clip(position, lower, upper)
            velocity = np.where(position != clipped, -wind, velocity)
            position = clipped
            velocity = limit(velocity, config.speed)
            power = (80.0 + 3.0 * np.einsum("ij,ij->i", velocity, velocity)
                     + 2.0 * np.einsum("ij,ij->i", acceleration, acceleration)
                     + 12.0 * np.maximum(0.0, velocity[:, 2]))
            energy += dt * power
        return position, np.maximum(energy - uav.energy, 1e-9)

    def _scores(self, uav: UAVModel, surface: np.ndarray, center: np.ndarray,
                covariance: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        position, energy = self._predictions(uav, candidates)
        # The same flat-interface Snell geometry and forty bisection iterations
        # as UAVModel.project, evaluated for every candidate together.
        displacement = center - position[:, :2]
        distance_xy = np.linalg.norm(displacement, axis=1)
        half_fov = math.radians(uav.config.camera_fov / 2.0)
        depth = self.aerial.target_depth
        water_angle = math.asin(math.sin(half_fov) / 1.333)
        footprint = position[:, 2] * math.tan(half_fov) + depth * math.tan(water_angle)
        visible = ((distance_xy <= footprint + 1e-10)
                   & (depth <= self.aerial.max_visible_depth))
        low, high = np.zeros(len(position)), np.full(len(position), half_fov)
        for _ in range(40):
            angle = 0.5 * (low + high)
            refracted = np.arcsin(np.sin(angle) / 1.333)
            horizontal = position[:, 2] * np.tan(angle) + depth * np.tan(refracted)
            below = horizontal < distance_xy
            low = np.where(below, angle, low)
            high = np.where(below, high, angle)
        image_radius = np.tan(0.5 * (low + high)) / math.tan(half_fov)
        projected = displacement * (np.minimum(1.0, image_radius)
                                     / np.maximum(distance_xy, 1e-12))[:, None]
        projected[distance_xy < 1e-12] = 0.0
        radius = np.linalg.norm(projected, axis=1)
        detection = np.clip(
            self.aerial.detection_base * math.exp(-self.aerial.attenuation * depth)
            * (1.0 - 0.55 * self.aerial.sea_state) * (1.0 - 0.25 * radius ** 2), 0.0, 1.0)
        sigma = (self.aerial.camera_noise * position[:, 2] / 40.0
                 * (1.0 + self.aerial.attenuation * depth + self.aerial.sea_state + radius ** 2))
        noise = np.eye(2)[None, :, :] * (sigma ** 2 + 1e-9)[:, None, None]
        repeated_covariance = np.broadcast_to(covariance, noise.shape)
        reduction = covariance @ np.linalg.solve(repeated_covariance + noise, repeated_covariance)
        gain = np.maximum(0.0, np.trace(reduction, axis1=1, axis2=2))
        distance = np.linalg.norm(position - np.r_[surface, 0.0], axis=1)
        success = np.maximum(0.0, 1.0 - (self.radio.base_loss + (1.0 - self.radio.base_loss)
                                        * (distance / self.radio.range_m) ** 2))
        return np.where(visible, gain * detection * success / energy, 0.0)

    def waypoint(self, uav: UAVModel, usv_pos: Sequence[float],
                 target_filter: TargetFilter, mode: str) -> np.ndarray:
        surface = np.asarray(usv_pos, dtype=np.float64)
        if surface.shape != (2,) or not np.all(np.isfinite(surface)):
            raise ValueError("received USV position must contain two finite coordinates")
        follow = np.r_[np.clip(surface, 0.0, uav.arena_size), self.aerial.altitude]
        if mode == "follow":
            return follow
        if mode != "active":
            raise ValueError("UAV mode must be follow or active")
        forecast = copy.deepcopy(target_filter)
        forecast.predict_to(max(forecast.time, uav.time) + self.horizon)
        center = forecast.mean[:2]
        covariance = forecast.covariance[:2, :2]
        # Follow wins exact zero-information ties, including loss of the target.
        points = [follow, np.r_[uav.pos[:2], self.aerial.altitude]]
        points.extend(np.r_[np.clip(center + [dx, dy], 0.0, uav.arena_size), self.aerial.altitude]
                      for dx in (-20.0, 0.0, 20.0) for dy in (-20.0, 0.0, 20.0))
        candidates = np.asarray(points)
        scores = self._scores(uav, surface, center, covariance, candidates)
        return candidates[int(np.argmax(scores))].copy()
