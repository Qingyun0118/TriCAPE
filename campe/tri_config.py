"""Frozen definitions and environment-only schedules for the tri-domain study.

Schedules describe latent physical and sensor interventions.  They must never
be passed to a controller or either platform planner.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

from .aerial import AerialConfig
from .config import DomainConfig, SimConfig, scenario_at
from .messaging import RadioConfig


@dataclass(frozen=True)
class FeatureFlags:
    uav_mode: str
    fuse_uav: bool
    fusion: str
    evidence_gate: bool
    evidence_prior: bool
    need_feedback: bool
    joint_usv: bool
    learn_mapping: bool
    oracle: bool = False


CONFIGS = {
    "C0": FeatureFlags("none", False, "legacy", False, False, False, False, False),
    "C1": FeatureFlags("patrol", False, "legacy", False, False, False, False, False),
    "C2": FeatureFlags("follow", True, "naive", False, False, False, False, False),
    "C3": FeatureFlags("uniform", True, "imm_reliable", True, True, False, False, True),
    "C4": FeatureFlags("task", True, "imm_reliable", True, True, True, True, True),
    "Oracle": FeatureFlags("none", False, "oracle", True, True, False, False, False, True),
}
CONFIGS.update({
    "A_no_need": replace(CONFIGS["C4"], need_feedback=False),
    "A_no_reliab": replace(CONFIGS["C4"], fusion="imm_noreliab"),
    "A_no_gate": replace(CONFIGS["C4"], evidence_gate=False),
    "A_no_prior": replace(CONFIGS["C4"], evidence_prior=False),
    "A_no_joint": replace(CONFIGS["C4"], joint_usv=False),
    "A_no_taskw": replace(CONFIGS["C4"], uav_mode="uniform"),
    "A_no_mapping": replace(CONFIGS["C4"], learn_mapping=False),
})
# The registered P1 diagnostic has the C3 sensing path without reliability.
CONFIGS["imm_noreliab"] = replace(CONFIGS["C3"], fusion="imm_noreliab",
                                      evidence_gate=False, evidence_prior=False)
P0_CONFIGS = ("C0", "C1", "Oracle")

SCENARIOS = {
    "S1": "current_shift", "S2": "misleading_surface", "S3": "target_maneuver",
    "S4": "dive_reacquire", "S5": "acoustic_outage", "S6": "sonar_fault",
    "S7": "uav_degradation", "S8": "compound",
    "S9_gradual": "structured_gradual", "S9_sudden": "structured_sudden",
    "S9_joint": "structured_joint", "S9_recurrent": "structured_recurrent",
    "S10": "thruster_negative",
}


@dataclass(frozen=True)
class TriDomainConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    aerial: AerialConfig = field(default_factory=AerialConfig)
    radio: RadioConfig = field(default_factory=RadioConfig)
    kappa: float = 0.8
    depth_base: float = 4.0
    depth_amplitude: float = 1.5
    depth_period: float = 60.0
    depth_ramp: float = 5.0
    ou_theta: float = 0.05
    ou_sigma: float = 0.05
    sonar_p0: float = 0.95
    sonar_r_full: float = 25.0
    sonar_r_max: float = 60.0
    scenario_ramp: float = 3.0
    shift_current_x: float = 0.9
    shift_current_y: float = -0.5
    shift_current_gust: float = 0.3
    shift_current_turn: float = 0.015
    shift_current_shear: float = 0.2
    maneuver_speed: float = 1.8
    maneuver_evasion: float = 1.0
    maneuver_deception: float = 0.3
    dive_depth: float = 20.0
    dive_speed: float = 2.3
    dive_evasion: float = 0.8
    outage_duration: float = 30.0
    sonar_fault_bias: tuple[float, float] = (6.0, -4.0)
    uav_false_alarm: float = 0.3
    uav_bias_magnitude: float = 4.0
    need_packet_bytes: int = 12
    evidence_packet_bytes: int = 48
    patrol_radius: float = 50.0
    patrol_speed: float = 6.0
    patrol_altitude: float = 40.0
    gate_up_gain: float = 1.5
    gate_down_gain: float = 0.5
    prior_beta: float = 0.15
    gate_min: float = 0.3
    gate_max: float = 2.5

    def __post_init__(self):
        if self.sim.n_auv != 4 or not math.isclose(self.sim.dt, 0.5):
            raise ValueError("The tri-domain protocol requires four AUVs and dt=0.5 s")
        if not 0.0 <= self.sonar_p0 <= 1.0 or not 0 < self.sonar_r_full < self.sonar_r_max:
            raise ValueError("Invalid finite-sonar detection parameters")
        if min(self.depth_period, self.depth_ramp, self.scenario_ramp, self.ou_theta) <= 0:
            raise ValueError("Depth, schedule and OU time scales must be positive")
        if self.ou_sigma < 0 or not math.isfinite(self.kappa):
            raise ValueError("Invalid layered-current parameters")


@dataclass(frozen=True)
class ScenarioState:
    domain: DomainConfig = field(default_factory=DomainConfig)
    surface_wind: tuple[float, float] = (0.0, 0.0)
    sonar_bias: tuple[tuple[float, float], ...] = ((0.0, 0.0),) * 4
    sonar_failed: tuple[bool, ...] = (False,) * 4
    acoustic_outage: tuple[bool, ...] = (False,) * 4
    uav_false_alarm: float = 0.0
    uav_bias: tuple[float, float] = (0.0, 0.0)
    occluded: bool = False
    rf_blackout: bool = False


def scenario_key(name: str) -> str:
    if name in SCENARIOS:
        return name
    reverse = {value: key for key, value in SCENARIOS.items()}
    if name in reverse:
        return reverse[name]
    raise ValueError(f"Unknown tri-domain scenario: {name}")


def _ramp(time: float, start: float, duration: float) -> float:
    return min(1.0, max(0.0, (time - start) / duration))


def _pulse(time: float, start: float, end: float, duration: float) -> float:
    # Continuous interventions begin transitioning at each listed event time.
    return _ramp(time, start, duration) * (1.0 - _ramp(time, end, duration))


def scenario_state(name: str, step: int, cfg: TriDomainConfig) -> ScenarioState:
    key = scenario_key(name)
    if key.startswith("S9_"):
        return ScenarioState(domain=scenario_at(key[3:], step, 300, 1.0))
    t = step * cfg.sim.dt
    ramp = cfg.scenario_ramp
    domain = DomainConfig()
    values = {}
    if key in {"S1", "S8"}:
        fraction = _ramp(t, 45.0 if key == "S1" else 40.0, ramp)
        domain = replace(domain, current_x=cfg.shift_current_x * fraction,
                         current_y=cfg.shift_current_y * fraction,
                         current_gust=cfg.shift_current_gust * fraction,
                         current_turn_rate=cfg.shift_current_turn * fraction,
                         current_shear=cfg.shift_current_shear * fraction)
    if key == "S2":
        fraction = _ramp(t, 45.0, ramp)
        values["surface_wind"] = (0.9 * fraction, -0.5 * fraction)
    if key in {"S3", "S8"}:
        windows = ((45.0, 60.0), (95.0, 110.0)) if key == "S3" else ((70.0, 85.0),)
        fraction = max(_pulse(t, a, b, ramp) for a, b in windows)
        domain = replace(domain, target_speed=1.0 + (cfg.maneuver_speed - 1.0) * fraction,
                         target_evasion=0.25 + (cfg.maneuver_evasion - 0.25) * fraction,
                         target_deception=cfg.maneuver_deception * fraction)
    if key == "S4":
        fraction = max(_pulse(t, a, b, ramp) for a, b, _ in dive_events(key, cfg))
        domain = replace(domain, target_speed=1.0 + (cfg.dive_speed - 1.0) * fraction,
                         target_evasion=0.25 + (cfg.dive_evasion - 0.25) * fraction)
    if key in {"S5", "S8"}:
        start = 50.0 if key == "S5" else 90.0
        duration = cfg.outage_duration if key == "S5" else 25.0
        active = start <= t < start + duration
        values["acoustic_outage"] = (active, active, False, False)
        if key == "S5":
            domain = replace(domain, channel_shadow=0.3)
    if key == "S6":
        fraction = _ramp(t, 45.0, ramp)
        values["sonar_bias"] = (tuple(v * fraction for v in cfg.sonar_fault_bias),
                                  (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
        values["sonar_failed"] = (False, False, 70.0 <= t < 110.0, False)
    if key == "S7":
        fraction = _pulse(t, 45.0, 90.0, ramp)
        values.update(uav_false_alarm=cfg.uav_false_alarm * fraction,
                      uav_bias=(cfg.uav_bias_magnitude * fraction, 0.0),
                      occluded=90.0 <= t < 110.0, rf_blackout=110.0 <= t < 130.0)
    if key == "S8":
        values["occluded"] = 100.0 <= t < 120.0
    if key == "S10":
        domain = replace(domain, thruster_health=1.0 - 0.4 * _ramp(t, 45.0, ramp))
    return ScenarioState(domain=domain, **values)


def dive_events(name: str, cfg: TriDomainConfig) -> tuple[tuple[float, float, float], ...]:
    return ((40.0, 70.0, cfg.dive_depth), (105.0, 125.0, cfg.dive_depth)) if scenario_key(name) == "S4" else ()


def physical_change_times(name: str, cfg: TriDomainConfig | None = None) -> tuple[float, ...]:
    key = scenario_key(name)
    return {
        "S1": (45.0,), "S2": (), "S3": (45.0, 60.0, 95.0, 110.0),
        "S4": (40.0, 70.0, 105.0, 125.0), "S5": (), "S6": (), "S7": (),
        "S8": (40.0, 70.0, 85.0), "S9_gradual": (27.0,), "S9_sudden": (52.5,),
        "S9_joint": (30.0, 63.0, 99.0), "S9_recurrent": (27.0, 66.0, 90.0, 123.0),
        "S10": (45.0,),
    }[key]


def current_change_times(name: str, cfg: TriDomainConfig | None = None) -> tuple[float, ...]:
    key = scenario_key(name)
    if key == "S8":
        return (40.0,)
    return physical_change_times(key, cfg) if key == "S1" or key.startswith("S9_") else ()


def capture_scenario_name(name: str) -> str:
    key = scenario_key(name)
    return key[3:] if key.startswith("S9_") else SCENARIOS[key]
