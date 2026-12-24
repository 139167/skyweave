"""0041: held-out order tracking and timing targets not used to tune controller v2."""

from __future__ import annotations

import math
import platform
from dataclasses import replace
from importlib.metadata import version

import numpy as np

from ..core.decision import FlightTarget
from ..core.orders import FlightOrder
from .tracking import (
    ALL_AXES,
    BACKENDS,
    DT,
    DWELL_SAMPLES,
    HOLD_WINDOW_S,
    HORIZON_S,
    STEPS,
    TOLERANCES,
    Maneuver,
    _flight,
    _maneuver,
    _score_issuer,
)

PROTOCOL = "order_generalization_v1"

MANEUVERS = (
    _maneuver("heading_left", ("heading_deg",), 270, 4000, 220),
    _maneuver("climb_only", ("altitude_m",), 0, 4600, 220),
    _maneuver("decel_only", ("speed_mps",), 0, 4000, 205),
    _maneuver("heading_altitude_climb", ("heading_deg", "altitude_m"), 90, 4400, 220),
    _maneuver("heading_speed_left", ("heading_deg", "speed_mps"), 270, 4000, 210),
    _maneuver("descent_accel", ("altitude_m", "speed_mps"), 0, 3600, 235),
    _maneuver("heading_climb_decel", ALL_AXES, 90, 4400, 205),
)

DELAYED = (
    FlightOrder(1, 0.0, 0.0, FlightTarget(math.radians(90), 4500, 230)),
    FlightOrder(2, 12.0, 58.0, FlightTarget(math.radians(270), 3600, 220)),
    FlightOrder(3, 28.0, 28.2, FlightTarget(math.radians(270), 4300, 230)),
    FlightOrder(4, 54.0, 54.25, None),
    FlightOrder(5, 64.0, 64.2, FlightTarget(0.0, 4000, 220)),
    FlightOrder(5, 64.0, 74.2, FlightTarget(0.0, 4000, 220)),
    FlightOrder(6, 84.0, 84.2, None),
    FlightOrder(7, 94.0, 94.2, FlightTarget(math.radians(270), 3600, 210)),
)
IMMEDIATE = tuple(replace(order, received_s=order.issued_s) for order in DELAYED)
CLEAN = (
    DELAYED[0],
    DELAYED[2],
    DELAYED[3],
    DELAYED[4],
    DELAYED[6],
    DELAYED[7],
)
RELAY_AXES = {version: ALL_AXES for version in (1, 2, 3, 5, 7)}
def validate_generalization(backend: str = "jsbsim", *, jsbsim_controller: str = "v2") -> dict:
    names = BACKENDS if backend == "both" else (backend,)
    if any(name not in BACKENDS for name in names):
        raise ValueError(f"Unknown backend: {backend}")
    if jsbsim_controller not in {"legacy", "v2", "v3"}:
        raise ValueError(f"Unknown JSBSim controller: {jsbsim_controller}")
    summaries, trials = {}, {}
    for name in names:
        maneuvers = {}
        maneuver_summary = {}
        for maneuver in MANEUVERS:
            flight = _flight(
                name,
                (FlightOrder(1, 0.0, 0.0, maneuver.target),),
                {1: maneuver.axes},
                jsbsim_controller,
            )
            maneuvers[maneuver.name] = flight
            command = flight["commands"][0]
            maneuver_summary[maneuver.name] = {
                "axes": list(maneuver.axes),
                "target": {
                    "heading_deg": float(math.degrees(maneuver.target.heading_rad)),
                    "altitude_m": maneuver.target.altitude_m,
                    "speed_mps": maneuver.target.speed_mps,
                },
                "status": command["status"],
                "stable_s": command["stable_s"],
                "execution_to_stable_s": command["execution_to_stable_s"],
                "max_inside_samples": command["max_inside_samples"],
                "final_error": command["final_error"],
            }

        immediate = _flight(name, IMMEDIATE, RELAY_AXES, jsbsim_controller)
        delayed = _flight(name, DELAYED, RELAY_AXES, jsbsim_controller)
        clean = _flight(name, CLEAN, RELAY_AXES, jsbsim_controller)
        ignored_match = delayed["steps"] == clean["steps"]
        if not ignored_match:
            raise RuntimeError(f"Ignored deliveries changed the {name} held-out relay flight")
        repeated = _flight(name, DELAYED, RELAY_AXES, jsbsim_controller)
        reset_match = delayed["steps"] == repeated["steps"] and delayed["events"] == repeated["events"]
        if not reset_match:
            raise RuntimeError(f"Reset did not reproduce the {name} held-out relay flight")
        for flight in (immediate, delayed, clean):
            _score_issuer(flight, immediate)

        trials[name] = {
            "maneuvers": maneuvers,
            "relay": {"immediate": immediate, "delayed": delayed, "clean": clean},
        }
        summaries[name] = {
            "maneuvers": maneuver_summary,
            "relay": {
                "ignored_deliveries_match_clean": ignored_match,
                "reset_replay_match": reset_match,
                "immediate": immediate["summary"],
                "delayed": delayed["summary"],
                "clean": clean["summary"],
                "commands": [
                    {
                        key: command[key]
                        for key in (
                            "version",
                            "issued_s",
                            "received_s",
                            "applied_s",
                            "status",
                            "stable_s",
                            "receive_to_applied_s",
                            "execution_to_stable_s",
                            "issue_to_stable_s",
                        )
                    }
                    for command in delayed["commands"]
                ],
                "holds": delayed["holds"],
            },
        }
    return {
        "protocol": PROTOCOL,
        "dt_s": DT,
        "steps_per_flight": STEPS,
        "horizon_s": HORIZON_S,
        "tolerances": TOLERANCES,
        "dwell_samples": DWELL_SAMPLES,
        "hold_window_s": HOLD_WINDOW_S,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "jsbsim": version("jsbsim") if "jsbsim" in names else None,
        },
        "backends": summaries,
        "trials": trials,
    }
