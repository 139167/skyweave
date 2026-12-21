"""0031: replay identical current measurements across order changes."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from importlib.metadata import version

import numpy as np

from ..core.geometry import bearing_to_points, wrap_angle
from ..core.orders import OrderDecision
from ..core.recall import Sighting, VisualFrame, VisualRecall
from ..core.sensors import SensorConfig, VisualSensor, target_in_forward_visual_cone
from ..core.state import AircraftState
from .orders import DELAYED, DT, order_flight

ANGLES = tuple(range(-90, 91, 5))
SPEEDS = (120, 220, 320)
WINDOWS = (1, 2, 4)
Flight = Sequence[tuple[OrderDecision, AircraftState, AircraftState]]


def _samples(
    flight: Flight, angle_deg: int, speed_mps: int, seed: int
) -> Iterator[tuple[VisualFrame, Sighting | None]]:
    """Give each baseline only a current relative measurement, never sensor history."""
    config = SensorConfig()
    sensor = VisualSensor(config)
    rng = np.random.default_rng(seed)
    angle = math.radians(angle_deg)
    initial = np.array([4000 * math.cos(angle), 4000 * math.sin(angle), -4000.0])
    reference = AircraftState(
        entity_id="reference", team="solo", position_ned_m=initial,
        velocity_ned_mps=np.array([float(speed_mps), 0.0, 0.0]), missiles=0, flares=0,
    )
    for decision, own, _ in flight:
        reference.position_ned_m = initial + decision.time_s * reference.velocity_ned_mps
        measurement = sensor.update(
            observer=own, target=reference, time_s=decision.time_s,
            geometric_visibility=target_in_forward_visual_cone(own, reference, config),
            rng=rng,
        )
        relative = None
        if measurement.detected:
            absolute = bearing_to_points(own.position_ned_m, measurement.track_position_ned_m)
            relative = wrap_angle(absolute - own.heading_rad)
        frame = VisualFrame(decision.time_s, decision.version, own.heading_rad, relative)
        # Keep the sensor's own measurement log on the scoring side of the boundary.
        expected = None
        if sensor.last_seen_s is not None:
            expected = Sighting(sensor.last_seen_s, sensor.last_seen_bearing_rad)
        yield frame, expected


def _matches(answer: Sighting, expected: Sighting | None) -> bool:
    return (
        expected is not None and answer.time_s == expected.time_s
        and abs(wrap_angle(answer.bearing_rad - expected.bearing_rad)) < 1e-10
    )


def _trial(flight: Flight, angle: int, speed: int, seed: int) -> dict:
    observers = {"current_only": VisualRecall(0)}
    for window in WINDOWS:
        observers[f"keep_{window}s"] = VisualRecall(window)
        observers[f"clear_{window}s"] = VisualRecall(window, clear_on_change=True)
    rows = []
    previous = None
    for frame, expected in _samples(flight, angle, speed, seed):
        visible = frame.relative_bearing_rad is not None
        age = None if expected is None else frame.time_s - expected.time_s
        answers = {}
        for name, observer in observers.items():
            answer = observer.observe(frame)
            if answer is not None:
                if not _matches(answer, expected) or age > observer.window_s:
                    raise RuntimeError(f"Invalid recall from {name} at {frame.time_s}s, seed {seed}")
                answers[name] = answer.time_s
            elif visible:
                raise RuntimeError(f"Missed current sample in {name} at seed {seed}")
        rows.append({
            **asdict(frame), "change": previous is not None and previous != frame.order_version,
            "last_seen_age_s": age, "recalled_sample_s": answers,
        })
        previous = frame.order_version
    return {"angle_deg": angle, "speed_mps": speed, "seed": seed, "steps": rows}


def _summarize(trials: list[dict]) -> dict:
    rows = [row for trial in trials for row in trial["steps"]]
    gaps = [row for row in rows if row["last_seen_age_s"] not in (None, 0)]
    changes = [row for row in gaps if row["change"]]

    def scores(group: list[dict]) -> dict:
        result = {
            "frames": len(group),
            "current_only": sum("current_only" in row["recalled_sample_s"] for row in group),
        }
        for window in WINDOWS:
            result[f"within_{window}s"] = sum(row["last_seen_age_s"] <= window for row in group)
            for kind in ("keep", "clear"):
                key = f"{kind}_{window}s"
                result[key] = sum(key in row["recalled_sample_s"] for row in group)
        return result

    return {
        "scenarios": len(trials), "frames": len(rows),
        "visible": sum(row["relative_bearing_rad"] is not None for row in rows),
        "never_seen": sum(row["last_seen_age_s"] is None for row in rows),
        "gaps": scores(gaps), "changes_in_gaps": scores(changes),
        "changes_by_version": {
            str(version): scores([row for row in changes if row["order_version"] == version])
            for version in sorted({row["order_version"] for row in rows if row["change"]})
        },
    }


def validate_recall(backend: str, seed: int = 103100) -> dict:
    if seed < 0:
        raise ValueError("Expected a nonnegative seed")
    names = ("kinematic", "jsbsim") if backend == "both" else (backend,)
    summaries, trials = {}, {}
    for name in names:
        # The passive reference cannot affect the flight. Reuse the continuous trajectory.
        flight = tuple(order_flight(name, DELAYED))
        cases = [
            _trial(flight, angle, speed, seed + i * len(SPEEDS) + j)
            for i, angle in enumerate(ANGLES) for j, speed in enumerate(SPEEDS)
        ]
        summaries[name] = _summarize(cases)
        orders = []
        for decision, _, _ in flight:
            row = asdict(decision)
            row["receipts"] = list(row["receipts"])
            orders.append(row)
        trials[name] = {"orders": orders, "scenarios": cases}
    return {
        "protocol": "visual_order_recall_v1", "seed": seed, "dt_s": DT,
        "jsbsim": version("jsbsim") if "jsbsim" in names else None,
        "angles_deg": list(ANGLES), "speeds_mps": list(SPEEDS), "windows_s": list(WINDOWS),
        "backends": summaries, "trials": trials,
    }
