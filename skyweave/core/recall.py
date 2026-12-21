"""Flight-local recall of a single visual report, independent of order changes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import wrap_angle


@dataclass(frozen=True)
class VisualFrame:
    """Only current information. Missing measurements never carry a cached bearing."""

    time_s: float
    order_version: int
    heading_rad: float
    relative_bearing_rad: float | None


@dataclass(frozen=True)
class Sighting:
    """The time and measured direction at the last sighting, without prediction."""

    time_s: float
    bearing_rad: float


class VisualRecall:
    """Keep the last sighting through an inclusive, elapsed-time window."""

    def __init__(self, window_s: float, *, clear_on_change: bool = False):
        if not 0 <= window_s < math.inf:
            raise ValueError("Recall window must be finite and nonnegative")
        self.window_s = window_s
        self.clear_on_change = clear_on_change
        self.reset()

    def reset(self) -> None:
        self._time_s = -1.0
        self._version: int | None = None
        self._last: Sighting | None = None

    def observe(self, frame: VisualFrame) -> Sighting | None:
        if not (0 <= frame.time_s < math.inf and frame.time_s > self._time_s):
            raise ValueError("Expected increasing finite nonnegative sample times")
        relative = frame.relative_bearing_rad
        if not math.isfinite(frame.heading_rad) or (relative is not None and not math.isfinite(relative)):
            raise ValueError("Expected finite angles")
        if self.clear_on_change and frame.order_version != self._version:
            self._last = None
        self._version = frame.order_version
        self._time_s = frame.time_s
        if relative is not None:
            self._last = Sighting(frame.time_s, wrap_angle(frame.heading_rad + relative))
        elif self._last and frame.time_s - self._last.time_s > self.window_s:
            self._last = None
        return self._last
