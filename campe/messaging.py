"""Timestamped messages and a capacity-limited bidirectional aerial radio."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import heapq
import math
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class RadioConfig:
    range_m: float = 300.0
    bandwidth: float = 100_000.0
    processing_delay: float = 0.02
    jitter: float = 0.01
    base_loss: float = 0.01
    packet_bytes: int = 256
    propagation_speed: float = 3e8

    def __post_init__(self) -> None:
        fields = (self.range_m, self.bandwidth, self.processing_delay,
                  self.jitter, self.base_loss, self.propagation_speed)
        if not all(math.isfinite(float(value)) for value in fields):
            raise ValueError("radio parameters must be finite")
        if min(self.range_m, self.bandwidth, self.propagation_speed) <= 0.0:
            raise ValueError("range_m, bandwidth and propagation_speed must be positive")
        if self.processing_delay < 0.0 or self.jitter < 0.0:
            raise ValueError("radio delays must be nonnegative")
        if not 0.0 <= self.base_loss <= 1.0:
            raise ValueError("base_loss must lie in [0, 1]")
        if not isinstance(self.packet_bytes, (int, np.integer)) or self.packet_bytes <= 0:
            raise ValueError("packet_bytes must be a positive integer")


@dataclass(frozen=True)
class Packet:
    seq: int
    kind: str
    source: str
    receiver: str
    sampled_at: float
    sent_at: float
    arrived_at: float
    bytes: int
    payload: Any

    def __post_init__(self) -> None:
        if not isinstance(self.seq, (int, np.integer)) or self.seq < 0:
            raise ValueError("packet sequence must be a nonnegative integer")
        if not self.kind or not self.source or not self.receiver:
            raise ValueError("packet kind, source and receiver must be nonempty")
        if not all(math.isfinite(float(value)) for value in
                   (self.sampled_at, self.sent_at, self.arrived_at)):
            raise ValueError("packet timestamps must be finite")
        if not 0.0 <= self.sampled_at <= self.sent_at <= self.arrived_at:
            raise ValueError("packet timestamps must satisfy sample <= send <= arrival")
        if not isinstance(self.bytes, (int, np.integer)) or self.bytes <= 0:
            raise ValueError("packet bytes must be a positive integer")


class MessageQueue:
    """Arrival-ordered queue shared by radio and acoustic message producers."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self._pending: list[tuple[float, int, Packet]] = []
        self._insertion = 0

    def __len__(self) -> int:
        return len(self._pending)

    def record(self, event: str, packet: Packet, time: float, **details: Any) -> dict:
        if not math.isfinite(time) or time < 0.0:
            raise ValueError("event time must be finite and nonnegative")
        entry = {
            "event": event,
            "time": float(time),
            "seq": packet.seq,
            "kind": packet.kind,
            "source": packet.source,
            "receiver": packet.receiver,
            "sampled_at": packet.sampled_at,
            "sent_at": packet.sent_at,
            "arrived_at": packet.arrived_at,
            "consumed_at": float(time) if event == "consume" else None,
            "bytes": packet.bytes,
        }
        entry.update(copy.deepcopy(details))
        self.events.append(entry)
        return copy.deepcopy(entry)

    def enqueue(self, packet: Packet) -> Packet:
        queued = copy.deepcopy(packet)
        heapq.heappush(self._pending, (queued.arrived_at, self._insertion, queued))
        self._insertion += 1
        self.record("send", queued, queued.sent_at)
        return copy.deepcopy(queued)

    def pop_due(
        self, time: float, receiver: Optional[str] = None,
        kind: Optional[str] = None,
    ) -> list[Packet]:
        if not math.isfinite(time) or time < 0.0:
            raise ValueError("queue time must be finite and nonnegative")
        due = []
        retained = []
        while self._pending and self._pending[0][0] <= time + 1e-12:
            item = heapq.heappop(self._pending)
            packet = item[2]
            if ((receiver is None or packet.receiver == receiver)
                    and (kind is None or packet.kind == kind)):
                self.record("arrive", packet, packet.arrived_at)
                due.append(copy.deepcopy(packet))
            else:
                retained.append(item)
        for item in retained:
            heapq.heappush(self._pending, item)
        return due


class RadioLink:
    """A half-duplex link whose two directions share airtime and slot capacity.

    Bandwidth is measured in bytes per second. A packet is rejected when it
    cannot finish transmission inside its requested simulation slot. Transmitted
    packets consume capacity even when propagation subsequently loses them.
    """

    def __init__(
        self, config: RadioConfig, seed: int, queue: MessageQueue,
        slot_duration: float = 0.5,
    ):
        if not math.isfinite(slot_duration) or slot_duration <= 0.0:
            raise ValueError("slot_duration must be positive and finite")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.config = config
        self.seed = int(seed)
        self.queue = queue
        self.slot_duration = float(slot_duration)
        self.slot_bytes: dict[int, int] = {}
        self.next_available_at = 0.0
        self.bytes_sent = 0
        self.bytes_dropped = 0
        self.packets_sent = 0
        self.packets_dropped = 0
        self._sequence = 0
        self._last_send_time = -math.inf

    def send(
        self, *, distance: float, time: float, payload: Any,
        sampled_at: float, kind: str, source: str, receiver: str,
        blackout: bool = False,
    ) -> Optional[Packet]:
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("distance must be finite and nonnegative")
        if not math.isfinite(time) or not math.isfinite(sampled_at) or not 0.0 <= sampled_at <= time:
            raise ValueError("radio timestamps must satisfy 0 <= sampled_at <= time")
        if time + 1e-12 < self._last_send_time:
            raise ValueError("radio send requests must be chronological")
        self._last_send_time = float(time)
        c = self.config
        seq = self._sequence
        self._sequence += 1
        # Indexing noise by the attempted packet keeps a fixed draw count for
        # delivery and jitter, including blackout and capacity-rejection cases.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x5246, seq]))
        loss_draw, jitter_draw = rng.random(2)
        slot = int(math.floor((time + 1e-12) / self.slot_duration))
        slot_end = (slot + 1) * self.slot_duration
        start = max(float(time), self.next_available_at)
        finish = start + c.packet_bytes / c.bandwidth
        arrival = finish + c.processing_delay + distance / c.propagation_speed + c.jitter * jitter_draw
        packet = Packet(seq, kind, source, receiver, float(sampled_at), start,
                        float(arrival), c.packet_bytes, copy.deepcopy(payload))
        capacity = c.bandwidth * self.slot_duration
        used = self.slot_bytes.get(slot, 0)
        if used + c.packet_bytes > capacity + 1e-9 or finish > slot_end + 1e-12:
            self.queue.record("drop", packet, time, reason="capacity", transmitted=False, slot=slot)
            self.packets_dropped += 1
            self.bytes_dropped += c.packet_bytes
            return None
        self.slot_bytes[slot] = used + c.packet_bytes
        self.next_available_at = finish
        self.bytes_sent += c.packet_bytes
        self.packets_sent += 1
        loss_probability = min(1.0, c.base_loss + (1.0 - c.base_loss) * (distance / c.range_m) ** 2)
        reason = None
        if blackout:
            reason = "blackout"
        elif distance >= c.range_m:
            reason = "range"
        elif loss_draw < loss_probability:
            reason = "channel"
        if reason is not None:
            self.queue.record("send", packet, packet.sent_at, slot=slot)
            self.queue.record("drop", packet, finish, reason=reason, transmitted=True,
                              loss_probability=loss_probability, slot=slot)
            self.packets_dropped += 1
            self.bytes_dropped += c.packet_bytes
            return None
        return self.queue.enqueue(packet)
