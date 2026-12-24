"""0039: closed-loop tracking of single, combined and continuously changed orders."""

from __future__ import annotations

import math
import platform
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version

import numpy as np

from ..core.decision import FlightTarget
from ..core.fdm import make_backend
from ..core.geometry import wrap_angle
from ..core.orders import FlightOrder, FlightOrders
from ..core.state import AircraftState

PROTOCOL = "order_tracking_v1"
BACKENDS = ("kinematic", "jsbsim")
DT = 0.5
HORIZON_S = 120.0
STEPS = int(round(HORIZON_S / DT))
DWELL_SAMPLES = 4
HOLD_WINDOW_S = 10.0
TOLERANCES = {"heading_deg": 2.0, "altitude_m": 50.0, "speed_mps": 5.0}
ALL_AXES = tuple(TOLERANCES)


@dataclass(frozen=True)
class Maneuver:
    name: str
    axes: tuple[str, ...]
    target: FlightTarget


def _maneuver(name: str, axes: tuple[str, ...], heading: float, altitude: float, speed: float) -> Maneuver:
    return Maneuver(name, axes, FlightTarget(math.radians(heading), altitude, speed))


MANEUVERS = (
    _maneuver("heading", ("heading_deg",), 60, 4000, 220),
    _maneuver("altitude", ("altitude_m",), 0, 4400, 220),
    _maneuver("speed", ("speed_mps",), 0, 4000, 240),
    _maneuver("heading_altitude", ("heading_deg", "altitude_m"), 300, 4400, 220),
    _maneuver("heading_speed", ("heading_deg", "speed_mps"), 300, 4000, 240),
    _maneuver("altitude_speed", ("altitude_m", "speed_mps"), 0, 4400, 240),
    _maneuver("heading_altitude_speed", ALL_AXES, 300, 4400, 240),
)

# One relay schedule. In the delayed group version 2 arrives after version 5
# and is ignored; the last row is a retransmission of version 5.
DELAYED = (
    FlightOrder(1, 0.0, 0.0, FlightTarget(math.radians(60), 4400, 240)),
    FlightOrder(2, 10.0, 58.0, FlightTarget(math.radians(330), 4200, 235)),
    FlightOrder(3, 24.0, 24.35, FlightTarget(math.radians(300), 4200, 230)),
    FlightOrder(4, 42.0, 42.25, None),
    FlightOrder(5, 52.0, 52.3, FlightTarget(0.0, 4000, 220)),
    FlightOrder(5, 52.0, 60.2, FlightTarget(0.0, 4000, 220)),
    FlightOrder(7, 68.0, 68.2, None),
    FlightOrder(8, 78.0, 78.45, FlightTarget(math.radians(330), 3800, 230)),
)
IMMEDIATE = tuple(replace(order, received_s=order.issued_s) for order in DELAYED)
CLEAN = (
    DELAYED[0],  # version 1
    DELAYED[2],  # version 3
    DELAYED[3],  # version 4 cancel
    DELAYED[4],  # first delivery of version 5
    DELAYED[6],  # version 7 cancel
    DELAYED[7],  # version 8
)
RELAY_AXES = {version: ALL_AXES for version in (1, 2, 3, 5, 8)}


def _initial_state() -> AircraftState:
    return AircraftState(
        entity_id="single",
        team="solo",
        position_ned_m=np.array([0.0, 0.0, -4000.0]),
        velocity_ned_mps=np.array([220.0, 0.0, 0.0]),
        missiles=0,
        flares=0,
    )


def _state(state: AircraftState) -> dict:
    return {
        "position_ned_m": state.position_ned_m.tolist(),
        "velocity_ned_mps": state.velocity_ned_mps.tolist(),
        "heading_rad": state.yaw_rad,
        "bank_rad": state.roll_rad,
        "pitch_rad": state.pitch_rad,
        "altitude_m": state.altitude_m,
        "speed_mps": state.speed_mps,
        "alive": state.alive,
    }


def _target(target: FlightTarget | None) -> dict | None:
    return None if target is None else asdict(target)


def _error(target: dict, actual: dict) -> dict:
    return {
        "heading_deg": math.degrees(wrap_angle(target["heading_rad"] - actual["heading_rad"])),
        "altitude_m": target["altitude_m"] - actual["altitude_m"],
        "speed_mps": target["speed_mps"] - actual["speed_mps"],
    }


def _mae(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Expected at least one scored row")
    return {key: sum(abs(row[key]) for row in rows) / len(rows) for key in rows[0]}


def _raw_flight(
    backend: str,
    schedule: tuple[FlightOrder, ...],
    jsbsim_controller: str = "legacy",
) -> list[tuple[int, object, AircraftState, AircraftState]]:
    if backend == "jsbsim":
        from ..core.fdm.jsbsim_f16 import JSBSimF16FDM

        model = JSBSimF16FDM(controller=jsbsim_controller)
    else:
        model = make_backend(backend)
    own = model.reset(_initial_state())
    stream = FlightOrders()
    for delivery in schedule:
        stream.submit(delivery)
    raw = []
    for tick in range(STEPS):
        decision = stream.advance(tick * DT, own)
        before = own
        own = model.step(own, decision.target, DT)
        if not own.alive:
            raise RuntimeError(f"Flight ended before the {backend} order schedule completed")
        raw.append((tick, decision, before, own.copy()))
    return raw


def _timing(order: dict, processed_s: float, outcome: str) -> dict:
    return {
        "version": order["version"],
        "issued_s": order["issued_s"],
        "received_s": order["received_s"],
        "processed_s": processed_s,
        "outcome": outcome,
        "target": order["target"],
        "delivery_s": order["received_s"] - order["issued_s"],
        "wait_for_tick_s": processed_s - order["received_s"],
    }


def _effective_changes(raw: list[tuple[int, object, AircraftState, AircraftState]]) -> list[dict]:
    changes = []
    for _, decision, _, _ in raw:
        for receipt in decision.receipts:
            if receipt.outcome in {"applied", "cancelled"}:
                changes.append(
                    {
                        "version": receipt.order.version,
                        "outcome": receipt.outcome,
                        "issued_s": receipt.order.issued_s,
                        "received_s": receipt.order.received_s,
                        "applied_s": decision.time_s,
                        "target": _target(decision.target),
                    }
                )
    return changes


def _inside(error: dict, axes: tuple[str, ...]) -> bool:
    return all(abs(error[axis]) <= TOLERANCES[axis] for axis in axes)


def _command_stats(
    raw: list[tuple[int, object, AircraftState, AircraftState]],
    changes: list[dict],
    axes_by_version: dict[int, tuple[str, ...]],
) -> list[dict]:
    results = []
    for index, change in enumerate(changes):
        if change["outcome"] != "applied":
            continue
        version = change["version"]
        axes = axes_by_version[version]
        applied_s = change["applied_s"]
        next_s = (
            changes[index + 1]["applied_s"] if index + 1 < len(changes) else HORIZON_S
        )
        samples = []
        for _, decision, _, after in raw:
            time_s = decision.time_s
            if applied_s <= time_s < next_s:
                samples.append((time_s + DT, _error(change["target"], _state(after))))

        run = 0
        max_run = 0
        entered_s = None
        stable_s = None
        for time_s, error in samples:
            if _inside(error, axes):
                run += 1
                max_run = max(max_run, run)
                if entered_s is None:
                    entered_s = time_s
                if run >= DWELL_SAMPLES and stable_s is None:
                    stable_s = time_s
            else:
                run = 0

        if stable_s is not None:
            status = "stable"
        elif next_s < HORIZON_S:
            status = "interrupted"
        else:
            status = "unsettled"

        results.append(
            {
                **change,
                "axes": list(axes),
                "status": status,
                "entered_s": entered_s,
                "stable_s": stable_s,
                "max_inside_samples": max_run,
                "receive_to_applied_s": applied_s - change["received_s"],
                "execution_to_stable_s": None if stable_s is None else stable_s - applied_s,
                "issue_to_stable_s": None if stable_s is None else stable_s - change["issued_s"],
                "final_error": None if not samples else samples[-1][1],
            }
        )
    return results


def _hold_stats(
    raw: list[tuple[int, object, AircraftState, AircraftState]], changes: list[dict]
) -> list[dict]:
    results = []
    for index, change in enumerate(changes):
        if change["outcome"] != "cancelled":
            continue
        applied_s = change["applied_s"]
        next_s = (
            changes[index + 1]["applied_s"] if index + 1 < len(changes) else HORIZON_S
        )
        samples = []
        hold_target = change["target"]
        for _, decision, _, after in raw:
            time_s = decision.time_s
            if applied_s <= time_s < next_s:
                actual = _state(after)
                hold_target = _target(decision.target) if hold_target is None else hold_target
                samples.append(_error(hold_target, actual))
        window_s = len(samples) * DT
        results.append(
            {
                **change,
                "target": hold_target,
                "window_s": window_s,
                "complete_window": window_s >= HOLD_WINDOW_S - 1e-9,
                "samples": len(samples),
                "within_tolerance": bool(samples)
                and all(_inside(error, ALL_AXES) for error in samples),
                "max_abs_error": (
                    None
                    if not samples
                    else {
                        key: max(abs(error[key]) for error in samples)
                        for key in ALL_AXES
                    }
                ),
            }
        )
    return results


def _flight(
    backend: str,
    schedule: tuple[FlightOrder, ...],
    axes_by_version: dict[int, tuple[str, ...]],
    jsbsim_controller: str = "legacy",
) -> dict:
    raw = _raw_flight(backend, schedule, jsbsim_controller)
    steps, events = [], []
    for _, decision, before, after in raw:
        row = asdict(decision)
        for receipt in row.pop("receipts"):
            order = receipt["order"]
            events.append(
                _timing(order, decision.time_s, receipt["outcome"])
            )
        row["before"] = _state(before)
        row["after"] = _state(after)
        row["tracking_error"] = _error(row["target"], row["after"])
        steps.append(row)

    changes = _effective_changes(raw)
    commands = _command_stats(raw, changes, axes_by_version)
    holds = _hold_stats(raw, changes)
    for command in commands:
        for event in events:
            if (
                event["version"] == command["version"]
                and event["processed_s"] == command["applied_s"]
                and event["outcome"] == "applied"
            ):
                event["execution"] = {
                    key: command[key]
                    for key in (
                        "axes",
                        "status",
                        "entered_s",
                        "stable_s",
                        "max_inside_samples",
                        "receive_to_applied_s",
                        "execution_to_stable_s",
                        "issue_to_stable_s",
                        "final_error",
                    )
                }
    for hold in holds:
        for event in events:
            if (
                event["version"] == hold["version"]
                and event["processed_s"] == hold["applied_s"]
                and event["outcome"] == "cancelled"
            ):
                event["hold"] = {
                    key: hold[key]
                    for key in (
                        "target",
                        "window_s",
                        "complete_window",
                        "samples",
                        "within_tolerance",
                        "max_abs_error",
                    )
                }
    summary = {
        "steps": STEPS,
        "horizon_s": HORIZON_S,
        "outcomes": dict(Counter(event["outcome"] for event in events)),
        "tracking_mae": _mae([row["tracking_error"] for row in steps]),
        "command_statuses": dict(Counter(command["status"] for command in commands)),
        "holds_within_tolerance": sum(hold["within_tolerance"] for hold in holds),
    }
    return {
        "summary": summary,
        "events": events,
        "commands": commands,
        "holds": holds,
        "steps": steps,
    }


def _score_issuer(flight: dict, immediate: dict) -> None:
    issuer_errors, matched_onboard = [], []
    mismatches = 0
    for row, reference in zip(flight["steps"], immediate["steps"], strict=True):
        mismatches += int(row["version"] != reference["version"])
        row["issuer_error"] = None
        row["matched_onboard_error"] = None
        if not reference["holding"]:
            row["issuer_error"] = _error(reference["target"], row["after"])
            row["matched_onboard_error"] = dict(row["tracking_error"])
            issuer_errors.append(row["issuer_error"])
            matched_onboard.append(row["matched_onboard_error"])
    flight["summary"].update(
        version_mismatch_steps=mismatches,
        issuer_scored_steps=len(issuer_errors),
        issuer_mae=_mae(issuer_errors),
        matched_tracking_mae=_mae(matched_onboard),
    )


def validate_tracking(backend: str = "kinematic", *, jsbsim_controller: str = "legacy") -> dict:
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
            raise RuntimeError(f"Ignored deliveries changed the {name} relay flight")

        # Maneuvers and the relay flights above have already run on this backend.
        # A fresh run must reproduce every decision and state from the initial condition.
        repeated = _flight(name, DELAYED, RELAY_AXES, jsbsim_controller)
        reset_match = delayed["steps"] == repeated["steps"] and delayed["events"] == repeated["events"]
        if not reset_match:
            raise RuntimeError(f"Reset did not reproduce the {name} relay flight")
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
