"""Time-stamped flight targets for a single simulated seat and issuer."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from .decision import FlightTarget
from .state import AircraftState


@dataclass(frozen=True)
class FlightOrder:
    """One delivery. Retransmissions keep the original version and issue time."""

    version: int
    issued_s: float
    received_s: float
    target: FlightTarget | None  # None cancels the current assignment.

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Order version must be a positive integer")
        if not (0 <= self.issued_s <= self.received_s < math.inf):
            raise ValueError("Expected finite 0 <= issued_s <= received_s")
        if self.target is not None:
            t = self.target
            values = (t.heading_rad, t.altitude_m, t.speed_mps)
            if t.flight_path_angle_rad is not None:
                values += (t.flight_path_angle_rad,)
            if not all(math.isfinite(x) for x in values) or t.speed_mps <= 0:
                raise ValueError("Expected a finite target with positive speed")


@dataclass(frozen=True)
class Receipt:
    order: FlightOrder
    outcome: Literal["applied", "cancelled", "stale", "duplicate", "superseded"]


@dataclass(frozen=True)
class OrderDecision:
    """The target sent to the backend and the receipts processed at this tick."""

    time_s: float
    version: int
    applied_s: float
    holding: bool
    target: FlightTarget
    receipts: tuple[Receipt, ...]


class FlightOrders:
    """Resolve deliveries once per decision tick, without advancing the aircraft."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._pending: list[FlightOrder] = []
        self._issued: dict[int, tuple[float, FlightTarget | None]] = {}
        self._last: OrderDecision | None = None

    def submit(self, order: FlightOrder) -> None:
        if self._last is not None and order.received_s <= self._last.time_s:
            raise ValueError("Cannot insert a delivery into an already processed tick")
        identity = (order.issued_s, order.target)
        if self._issued.setdefault(order.version, identity) != identity:
            raise ValueError("Conflicting order for the same version")
        self._pending.append(order)

    def advance(self, time_s: float, own: AircraftState) -> OrderDecision:
        if not 0 <= time_s < math.inf or (self._last is not None and time_s <= self._last.time_s):
            raise ValueError("Decision times must be finite, nonnegative and strictly increasing")
        due = sorted(
            (o for o in self._pending if o.received_s <= time_s),
            key=lambda o: (o.received_s, o.version),
        )
        self._pending = [o for o in self._pending if o.received_s > time_s]
        previous = self._last.version if self._last else 0
        latest = max((o.version for o in due), default=0)
        receipts = []
        winner = None
        for order in due:
            if order.version < previous:
                outcome = "stale"
            elif order.version == previous or (winner is not None and order.version == latest):
                outcome = "duplicate"
            elif order.version < latest:
                outcome = "superseded"
            else:
                winner = order
                outcome = "cancelled" if order.target is None else "applied"
            receipts.append(Receipt(order, outcome))

        if winner is None and self._last is not None:
            self._last = replace(self._last, time_s=time_s, receipts=tuple(receipts))
        else:
            # Capture a fixed hold once, even if the aircraft continues drifting.
            target = winner.target if winner else None
            self._last = OrderDecision(
                time_s, winner.version if winner else 0, time_s, target is None,
                target or FlightTarget(own.yaw_rad, own.altitude_m, own.speed_mps),
                tuple(receipts),
            )
        return self._last
