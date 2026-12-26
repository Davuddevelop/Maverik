"""Thread-safe telemetry bus: the control thread publishes, the dashboard reads.

Mirrors the SharedDetection "latest value" pattern — the dashboard only ever
wants the newest snapshot, never a backlog.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Telemetry:
    t: float
    state: str
    yaw_rate_deg_s: float
    fwd_m_s: float
    error_x: float | None
    error_y: float | None
    age: float
    vision_fps: float
    ctrl_hz: float
    link_ok: bool
    override: bool

    def to_json(self) -> dict:
        d = asdict(self)
        # JSON has no Infinity/NaN; emit null so browser JSON.parse accepts it.
        for k, v in d.items():
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = None
        return d


class TelemetrySlot:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Telemetry | None = None

    def update(self, t: Telemetry) -> None:
        with self._lock:
            self._latest = t

    def get(self) -> Telemetry | None:
        with self._lock:
            return self._latest


class Override:
    """Operator kill switch shared between the dashboard and the control loop.

    When engaged, the control thread commands FAILSAFE neutral and ignores
    vision until the operator releases it. The radio remains the authoritative
    hardware override regardless of this software switch.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def engage(self) -> None:
        self._event.set()

    def release(self) -> None:
        self._event.clear()

    @property
    def engaged(self) -> bool:
        return self._event.is_set()
