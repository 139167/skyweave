"""Observation-only interface for one pilot's decisions during a flight."""

from typing import Protocol

from numpy import float32
from numpy.typing import NDArray


class Pilot(Protocol):
    """One instance per seat. A change of task does not start a new episode."""

    def reset(self) -> None:
        """Clear flight-local state before the first observation."""

    def decide(self, observation: NDArray[float32], *, time_s: float) -> int:
        """Request an option. The environment records what actually executed."""
