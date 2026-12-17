"""Flight-dynamics backend contract."""

from __future__ import annotations

from typing import Protocol

from ..decision import FlightTarget
from ..state import AircraftState


class FlightDynamicsBackend(Protocol):
    fidelity: str

    def reset(self, state: AircraftState) -> AircraftState: ...

    def step(self, state: AircraftState, target: FlightTarget, dt: float) -> AircraftState: ...

