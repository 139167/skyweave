"""0030: compare timed deliveries on continuous, single-aircraft flights."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, replace
from importlib.metadata import version

import numpy as np

from ..core.decision import FlightTarget
from ..core.fdm import make_backend
from ..core.geometry import wrap_angle
from ..core.orders import FlightOrder, FlightOrders, OrderDecision
from ..core.state import AircraftState

DT = 0.5
STEPS = 24

# One issuer. V3 arrives after cancellation, v4 is retransmitted, and v5
# arrives after v6 but in the same control interval.
DELAYED = (
    FlightOrder(1, 0.0, 0.0, FlightTarget(math.radians(30), 4100, 225)),
    FlightOrder(2, 2.1, 2.65, FlightTarget(math.radians(-15), 3950, 210)),
    FlightOrder(3, 4.0, 6.45, FlightTarget(math.radians(45), 4200, 235)),
    FlightOrder(4, 4.25, 4.6, None),
    FlightOrder(4, 4.25, 5.8, None),
    FlightOrder(5, 7.1, 7.8, FlightTarget(math.radians(-30), 3900, 215)),
    FlightOrder(6, 7.4, 7.6, FlightTarget(0.0, 4000, 220)),
)
# Hand-specified reference: only messages that should affect delayed flight.
CLEAN = (DELAYED[0], DELAYED[1], DELAYED[3], DELAYED[6])
IMMEDIATE = tuple(replace(o, received_s=o.issued_s) for o in DELAYED)


def _state(own: AircraftState) -> dict:
    return {
        "position_ned_m": own.position_ned_m.tolist(),
        "velocity_ned_mps": own.velocity_ned_mps.tolist(),
        "heading_rad": own.yaw_rad, "bank_rad": own.roll_rad, "pitch_rad": own.pitch_rad,
        "altitude_m": own.altitude_m, "speed_mps": own.speed_mps,
    }


def _error(target: dict, actual: dict) -> dict:
    return {
        "heading_deg": math.degrees(wrap_angle(target["heading_rad"] - actual["heading_rad"])),
        "altitude_m": target["altitude_m"] - actual["altitude_m"],
        "speed_mps": target["speed_mps"] - actual["speed_mps"],
    }


def _mae(errors: list[dict]) -> dict:
    return {key: sum(abs(e[key]) for e in errors) / len(errors) for key in errors[0]}


def order_flight(
    backend: str, schedule: tuple[FlightOrder, ...]
) -> Iterator[tuple[OrderDecision, AircraftState, AircraftState]]:
    """Run one uninterrupted flight. Yield the decision and both ends of each step."""
    model = make_backend(backend)
    own = model.reset(AircraftState(
        entity_id="single", team="solo",
        position_ned_m=np.array([0.0, 0.0, -4000.0]),
        velocity_ned_mps=np.array([220.0, 0.0, 0.0]),
        missiles=0, flares=0,
    ))
    stream = FlightOrders()
    for delivery in schedule:
        stream.submit(delivery)

    for tick in range(STEPS):
        decision = stream.advance(tick * DT, own)
        before = own
        own = model.step(own, decision.target, DT)
        if not own.alive:
            raise RuntimeError("Flight ended before the order schedule completed")
        yield decision, before, own.copy()


def _flight(backend: str, schedule: tuple[FlightOrder, ...]) -> dict:
    events, steps = [], []
    for decision, before, own in order_flight(backend, schedule):
        row = asdict(decision)
        for receipt in row.pop("receipts"):
            order = receipt["order"]
            events.append({
                **order, "outcome": receipt["outcome"], "processed_s": decision.time_s,
                "transit_s": order["received_s"] - order["issued_s"],
                "wait_for_tick_s": decision.time_s - order["received_s"],
            })
        row["before"] = _state(before)
        row["after"] = _state(own)
        row["tracking_error"] = _error(row["target"], row["after"])
        steps.append(row)

    summary = {
        "changes": [
            [e["version"], e["processed_s"]] for e in events
            if e["outcome"] in {"applied", "cancelled"}
        ],
        "outcomes": dict(Counter(e["outcome"] for e in events)),
        "tracking_mae": _mae([step["tracking_error"] for step in steps]),
    }
    return {"summary": summary, "events": events, "steps": steps}


def _score_issuer(flight: dict, immediate: dict) -> None:
    # Score only after the flight. The receiver must never see undelivered targets.
    errors, tracking = [], []
    mismatches = 0
    for row, ref in zip(flight["steps"], immediate["steps"], strict=True):
        mismatches += int(row["version"] != ref["version"])
        # Cancellation gives no common external setpoint. Each aircraft holds its own state.
        row["issuer_error"] = None
        if not ref["holding"]:
            row["issuer_error"] = _error(ref["target"], row["after"])
            errors.append(row["issuer_error"])
            tracking.append(row["tracking_error"])
    flight["summary"].update(
        version_mismatch_steps=mismatches, issuer_scored_steps=len(errors),
        issuer_mae=_mae(errors), matched_tracking_mae=_mae(tracking),
    )


def validate_orders(backend: str) -> dict:
    names = ("kinematic", "jsbsim") if backend == "both" else (backend,)
    summaries, trials = {}, {}
    for name in names:
        delayed = _flight(name, DELAYED)
        clean = _flight(name, CLEAN)
        immediate = _flight(name, IMMEDIATE)
        for flight in (immediate, delayed, clean):
            _score_issuer(flight, immediate)
        if delayed["steps"] != clean["steps"]:
            raise RuntimeError(f"Ignored deliveries changed the {name} flight")
        trials[name] = {"immediate": immediate, "delayed": delayed, "clean": clean}
        summaries[name] = {
            "ignored_deliveries_match_clean": True,
            "immediate": immediate["summary"], "delayed": delayed["summary"],
        }
    return {
        "protocol": "flight_orders_v1", "dt_s": DT, "steps_per_flight": STEPS,
        "jsbsim": version("jsbsim") if "jsbsim" in names else None,
        "backends": summaries, "trials": trials,
    }
