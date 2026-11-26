"""Compact fixed-point binary codecs for causal cross-domain acoustic packets.

Every transmitted cross-domain message is genuinely packed into ``bytes`` via
``struct.pack`` and unpacked at the receiver via ``struct.unpack``, asserting
``len(wire_bytes) <= billed_packet_bytes`` so the acoustic channel never
carries unbilled precision or unserialized Python objects.

Supported evidence codecs:
  - ``"64b"`` (Scheme 1A, 60 B wire <= 64 B billed): full 6-step ``delta_traj``,
    compact 2x2 target covariance (principal axis + minor sigma), and 1-sigma
    intent half-spread vector alongside all 12 bounded scalar gates.
  - ``"48b"`` (Scheme 1B, 40 B wire <= 48 B billed): 3-keypoint ``delta_traj``
    (1s/2s/3s linearly interpolated to 6 steps), isotropic trace sigma, all 12
    bounded scalar gates, and zero intent-alternative arrays (target/intent
    action sensitivity stays local on the USV).
"""
from __future__ import annotations

import math
import struct
from typing import Optional, Sequence, Tuple

import numpy as np

from .tridomain_fusion import CausalEvidence, CrossDomainFusionHub


EVIDENCE_CODECS = ("64b", "48b")
EVIDENCE_BYTES_BY_CODEC = {
    "64b": 64,
    "48b": 48,
}
DEFAULT_EVIDENCE_CODEC = "48b"

NEED_PACKET_BYTES = 12
_NEEDS_FMT = "!10B"  # 10 bytes wire <= 12 B billed
_EV_64B_FMT = "!H6h12h12B4h2B"  # 60 bytes wire <= 64 B billed
_EV_48B_FMT = "!H6h6h12B2B"     # 40 bytes wire <= 48 B billed

assert struct.calcsize(_NEEDS_FMT) <= NEED_PACKET_BYTES
assert struct.calcsize(_EV_64B_FMT) <= EVIDENCE_BYTES_BY_CODEC["64b"]
assert struct.calcsize(_EV_48B_FMT) <= EVIDENCE_BYTES_BY_CODEC["48b"]


def evidence_packet_bytes(codec: str = DEFAULT_EVIDENCE_CODEC) -> int:
    if codec not in EVIDENCE_BYTES_BY_CODEC:
        raise ValueError(f"Unknown evidence codec: {codec!r}; expected one of {EVIDENCE_CODECS}")
    return EVIDENCE_BYTES_BY_CODEC[codec]


def _q_u8(val: float, hi: float) -> int:
    if not math.isfinite(val) or val <= 0.0:
        return 0
    if val >= hi:
        return 255
    return int(round((val / hi) * 255.0))


def _dq_u8(q: int, hi: float) -> float:
    return (float(q) / 255.0) * hi


def _q_u8_age(age: float) -> int:
    if not math.isfinite(age) or age >= 50.8:
        return 255
    if age <= 0.0:
        return 0
    return min(254, int(round(age / 0.2)))


def _dq_u8_age(q: int) -> float:
    return 1e6 if q >= 255 else float(q) * 0.2


def _q_i16(val: float, scale: float) -> int:
    if not math.isfinite(val):
        return 0
    return max(-32767, min(32767, int(round(val * scale))))


def _dq_i16(q: int, scale: float) -> float:
    return float(q) / scale


def _q_u16(val: float, scale: float) -> int:
    if not math.isfinite(val) or val <= 0.0:
        return 0
    return min(65535, int(round(val * scale)))


def _dq_u16(q: int, scale: float) -> float:
    return float(q) / scale


def _pack_common_scalars(ev: CausalEvidence) -> Tuple[int, ...]:
    return (
        _q_u8(ev.intent_confidence, 1.0),
        _q_u8(ev.current_trust, 1.0),
        _q_u8(ev.current_freshness, 1.0),
        _q_u8(ev.uav_maneuver_conf, 1.0),
        _q_u8(ev.uav_phys_shift, 1.0),
        _q_u8(ev.uav_recent_shift, 1.0),
        _q_u8(ev.uav_calm_conf, 1.0),
        _q_u8(ev.acoustic_bias_norm, 12.75),
        _q_u8_age(ev.uav_target_age),
        _q_u8_age(ev.uav_obs_age),
        _q_u8(ev.intent_innovation, 5.10),
        _q_u8(ev.current_cov_trace, 2.55),
    )


def _unpack_common_scalars(vals: Sequence[int]) -> dict[str, float]:
    return {
        "intent_confidence": _dq_u8(vals[0], 1.0),
        "current_trust": _dq_u8(vals[1], 1.0),
        "current_freshness": _dq_u8(vals[2], 1.0),
        "uav_maneuver_conf": _dq_u8(vals[3], 1.0),
        "uav_phys_shift": _dq_u8(vals[4], 1.0),
        "uav_recent_shift": _dq_u8(vals[5], 1.0),
        "uav_calm_conf": _dq_u8(vals[6], 1.0),
        "acoustic_bias_norm": _dq_u8(vals[7], 12.75),
        "uav_target_age": _dq_u8_age(vals[8]),
        "uav_obs_age": _dq_u8_age(vals[9]),
        "intent_innovation": _dq_u8(vals[10], 5.10),
        "current_cov_trace": _dq_u8(vals[11], 2.55),
    }


def encode_evidence(
    evidence: CausalEvidence,
    fusion: Optional[CrossDomainFusionHub] = None,
    team: Optional[np.ndarray] = None,
    *,
    include_needs: bool = False,
    codec: str = DEFAULT_EVIDENCE_CODEC,
) -> bytes:
    """Serialize CausalEvidence into a strict fixed-size wire ``bytes`` packet."""
    if codec not in EVIDENCE_BYTES_BY_CODEC:
        raise ValueError(f"Unknown evidence codec: {codec!r}")

    t_q = _q_u16(evidence.time_s, 100.0)
    kin = (
        _q_i16(float(evidence.target_pos[0]), 100.0),
        _q_i16(float(evidence.target_pos[1]), 100.0),
        _q_i16(float(evidence.target_vel[0]), 1000.0),
        _q_i16(float(evidence.target_vel[1]), 1000.0),
        _q_i16(float(evidence.current_est[0]), 1000.0),
        _q_i16(float(evidence.current_est[1]), 1000.0),
    )
    dt_arr = np.asarray(evidence.delta_traj, dtype=np.float64)
    if dt_arr.shape[0] < 7:
        padded = np.zeros((7, 2), dtype=np.float64)
        padded[: dt_arr.shape[0]] = dt_arr
        dt_arr = padded
    scalars = _pack_common_scalars(evidence)

    if codec == "64b":
        deltas = tuple(
            _q_i16(float(dt_arr[k, axis]), 100.0)
            for k in range(1, 7)
            for axis in range(2)
        )
        eigvals, eigvecs = np.linalg.eigh(np.asarray(evidence.target_cov, dtype=np.float64))
        sig_minor = math.sqrt(max(float(eigvals[0]), 0.0))
        sig_major = math.sqrt(max(float(eigvals[1]), 0.0))
        v_major = sig_major * eigvecs[:, 1]

        spread_h3 = np.zeros(2, dtype=np.float64)
        if include_needs:
            alts = evidence.intent_alternatives
            if alts is None and fusion is not None and team is not None:
                alts = fusion.target.predict_perturbed_deltas(team, np.zeros_like(team))
            if alts is not None:
                d_hi, d_lo = alts
                idx = min(3, len(d_hi) - 1, len(d_lo) - 1)
                spread_h3 = 0.5 * (np.asarray(d_hi[idx], dtype=np.float64) - np.asarray(d_lo[idx], dtype=np.float64))

        unc_vecs = (
            _q_i16(float(v_major[0]), 500.0),
            _q_i16(float(v_major[1]), 500.0),
            _q_i16(float(spread_h3[0]), 500.0),
            _q_i16(float(spread_h3[1]), 500.0),
        )
        tail = (
            _q_u8(sig_minor, 12.75),
            _q_u8(evidence.intent_trace_cov, 25.5),
        )
        wire = struct.pack(_EV_64B_FMT, t_q, *kin, *deltas, *scalars, *unc_vecs, *tail)
    else:  # "48b": 3 keypoints (k=2, 4, 6 -> 1s, 2s, 3s) + isotropic trace sigma
        deltas_kp = tuple(
            _q_i16(float(dt_arr[k, axis]), 100.0)
            for k in (2, 4, 6)
            for axis in range(2)
        )
        pos_sigma_tr = math.sqrt(max(float(np.trace(np.asarray(evidence.target_cov, dtype=np.float64))), 0.0))
        tail = (
            _q_u8(pos_sigma_tr, 12.75),
            _q_u8(evidence.intent_trace_cov, 25.5),
        )
        wire = struct.pack(_EV_48B_FMT, t_q, *kin, *deltas_kp, *scalars, *tail)

    limit = EVIDENCE_BYTES_BY_CODEC[codec]
    if len(wire) > limit:
        raise AssertionError(f"Encoded evidence ({len(wire)} B) exceeds billed limit ({limit} B)")
    return wire


def decode_evidence(wire: bytes, codec: str = DEFAULT_EVIDENCE_CODEC) -> CausalEvidence:
    """Reconstruct CausalEvidence strictly from transmitted ``bytes``."""
    if not isinstance(wire, (bytes, bytearray)):
        raise TypeError(f"Expected raw bytes wire payload, got {type(wire).__name__}")
    if codec not in EVIDENCE_BYTES_BY_CODEC:
        raise ValueError(f"Unknown evidence codec: {codec!r}")

    if codec == "64b":
        vals = struct.unpack(_EV_64B_FMT, wire)
        t_s = _dq_u16(vals[0], 100.0)
        t_pos = np.array([_dq_i16(vals[1], 100.0), _dq_i16(vals[2], 100.0)], dtype=np.float64)
        t_vel = np.array([_dq_i16(vals[3], 1000.0), _dq_i16(vals[4], 1000.0)], dtype=np.float64)
        c_est = np.array([_dq_i16(vals[5], 1000.0), _dq_i16(vals[6], 1000.0)], dtype=np.float64)
        delta_traj = np.zeros((7, 2), dtype=np.float64)
        for k in range(1, 7):
            off = 7 + 2 * (k - 1)
            delta_traj[k, 0] = _dq_i16(vals[off], 100.0)
            delta_traj[k, 1] = _dq_i16(vals[off + 1], 100.0)
        scalars = _unpack_common_scalars(vals[19:31])
        v_major = np.array([_dq_i16(vals[31], 500.0), _dq_i16(vals[32], 500.0)], dtype=np.float64)
        spread_h3 = np.array([_dq_i16(vals[33], 500.0), _dq_i16(vals[34], 500.0)], dtype=np.float64)
        sig_minor = _dq_u8(vals[35], 12.75)
        intent_trace_cov = _dq_u8(vals[36], 25.5)

        n_major = float(np.linalg.norm(v_major))
        if n_major > 1e-8:
            u1 = v_major / n_major
            u2 = np.array([-u1[1], u1[0]], dtype=np.float64)
            target_cov = np.outer(v_major, v_major) + (sig_minor ** 2) * np.outer(u2, u2)
        else:
            target_cov = np.eye(2, dtype=np.float64) * max(sig_minor ** 2, 1e-4)

        intent_alts: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if float(np.linalg.norm(spread_h3)) > 1e-6:
            scale_k = (np.arange(7, dtype=np.float64) / 3.0)[:, None]
            spread_traj = scale_k * spread_h3[None, :]
            intent_alts = (delta_traj + spread_traj, delta_traj - spread_traj)
    else:  # "48b"
        vals = struct.unpack(_EV_48B_FMT, wire)
        t_s = _dq_u16(vals[0], 100.0)
        t_pos = np.array([_dq_i16(vals[1], 100.0), _dq_i16(vals[2], 100.0)], dtype=np.float64)
        t_vel = np.array([_dq_i16(vals[3], 1000.0), _dq_i16(vals[4], 1000.0)], dtype=np.float64)
        c_est = np.array([_dq_i16(vals[5], 1000.0), _dq_i16(vals[6], 1000.0)], dtype=np.float64)
        kp2 = np.array([_dq_i16(vals[7], 100.0), _dq_i16(vals[8], 100.0)], dtype=np.float64)
        kp4 = np.array([_dq_i16(vals[9], 100.0), _dq_i16(vals[10], 100.0)], dtype=np.float64)
        kp6 = np.array([_dq_i16(vals[11], 100.0), _dq_i16(vals[12], 100.0)], dtype=np.float64)
        delta_traj = np.zeros((7, 2), dtype=np.float64)
        delta_traj[1] = 0.5 * kp2
        delta_traj[2] = kp2
        delta_traj[3] = 0.5 * (kp2 + kp4)
        delta_traj[4] = kp4
        delta_traj[5] = 0.5 * (kp4 + kp6)
        delta_traj[6] = kp6
        scalars = _unpack_common_scalars(vals[13:25])
        pos_sigma_tr = _dq_u8(vals[25], 12.75)
        intent_trace_cov = _dq_u8(vals[26], 25.5)
        target_cov = np.eye(2, dtype=np.float64) * max(0.5 * (pos_sigma_tr ** 2), 1e-4)
        intent_alts = None

    return CausalEvidence(
        time_s=t_s,
        target_pos=t_pos,
        target_vel=t_vel,
        target_cov=target_cov,
        delta_traj=delta_traj,
        intent_confidence=scalars["intent_confidence"],
        intent_trace_cov=intent_trace_cov,
        intent_innovation=scalars["intent_innovation"],
        current_est=c_est,
        current_cov_trace=scalars["current_cov_trace"],
        current_trust=scalars["current_trust"],
        current_freshness=scalars["current_freshness"],
        uav_maneuver_conf=scalars["uav_maneuver_conf"],
        uav_phys_shift=scalars["uav_phys_shift"],
        uav_recent_shift=scalars["uav_recent_shift"],
        uav_calm_conf=scalars["uav_calm_conf"],
        acoustic_bias_norm=scalars["acoustic_bias_norm"],
        uav_target_age=scalars["uav_target_age"],
        uav_obs_age=scalars["uav_obs_age"],
        intent_alternatives=intent_alts,
    )


def encode_needs_bytes(
    n_target: float,
    n_intent: float,
    n_current: float,
    regret_target: float,
    regret_intent: float,
    regret_current: float,
    auv_needs: Sequence[float],
    *,
    n_auv: Optional[int] = None,
) -> bytes:
    """Pack DecisionNeeds scalars into (6 + n_auv) bytes (<= 12 B NEED_PACKET_BYTES).

    Defaults to ``n_auv=4`` (10 B wire, bit-for-bit identical to the legacy fixed
    4-AUV format) and supports variable team sizes ``1 <= n_auv <= 6``.
    """
    k = 4 if n_auv is None else int(n_auv)
    if k < 1 or 6 + k > NEED_PACKET_BYTES:
        raise ValueError(
            f"Unsupported n_auv={k} for {NEED_PACKET_BYTES} B need packet "
            f"(must satisfy 1 <= n_auv <= {NEED_PACKET_BYTES - 6})"
        )
    auv_vals = [float(auv_needs[i]) if i < len(auv_needs) else 0.0 for i in range(k)]
    wire = struct.pack(
        f"!{6 + k}B",
        _q_u8(n_target, 1.0),
        _q_u8(n_intent, 1.0),
        _q_u8(n_current, 1.0),
        _q_u8(regret_target, 1.0),
        _q_u8(regret_intent, 1.0),
        _q_u8(regret_current, 1.0),
        *(_q_u8(v, 1.0) for v in auv_vals),
    )
    if len(wire) > NEED_PACKET_BYTES:
        raise AssertionError(f"Encoded needs ({len(wire)} B) exceeds NEED_PACKET_BYTES ({NEED_PACKET_BYTES} B)")
    return wire


def decode_needs_bytes(
    wire: bytes,
    *,
    n_auv: Optional[int] = None,
) -> Tuple[float, float, float, float, float, float, Tuple[float, ...]]:
    """Unpack a (6 + n_auv)-byte wire DecisionNeeds payload (defaults to inferring n_auv from len(wire))."""
    if not isinstance(wire, (bytes, bytearray)):
        raise TypeError(f"Expected raw bytes needs payload, got {type(wire).__name__}")
    k = (len(wire) - 6) if n_auv is None else int(n_auv)
    if k < 1 or 6 + k > NEED_PACKET_BYTES or len(wire) != 6 + k:
        raise ValueError(
            f"Invalid needs wire length {len(wire)} B for n_auv={n_auv!r} "
            f"(expected 7..{NEED_PACKET_BYTES} B)"
        )
    vals = struct.unpack(f"!{6 + k}B", wire)
    return (
        _dq_u8(vals[0], 1.0),
        _dq_u8(vals[1], 1.0),
        _dq_u8(vals[2], 1.0),
        _dq_u8(vals[3], 1.0),
        _dq_u8(vals[4], 1.0),
        _dq_u8(vals[5], 1.0),
        tuple(_dq_u8(v, 1.0) for v in vals[6 : 6 + k]),
    )
