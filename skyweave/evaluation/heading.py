"""Experiment 0026: equal relative heading changes after different histories."""

from __future__ import annotations

import csv
import itertools
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..core.decision import FlightTarget
from ..core.fdm import make_backend
from ..core.geometry import wrap_angle
from ..core.state import AircraftState

GRID = {
    "altitude_m": (3000, 4000, 5000),
    "speed_mps": (180, 220, 260),
    "prefix_s": (1, 2, 3),
    "sign": (-1, 1),
    "change_deg": (5, 10, 20),
}
HISTORIES = {"level": 0, "continue": 1, "reverse": -1}
DT = 0.5
SAMPLES = tuple(f"abs_error_{i * 500}ms_deg" for i in range(1, 9))
TIE_DEG = 1e-8


def _trial(backend: str, history: str, cell: tuple[int, ...]) -> dict:
    altitude, speed, duration, sign, magnitude = cell
    model = make_backend(backend)
    state = model.reset(AircraftState(
        entity_id="single",
        team="solo",
        position_ned_m=np.array([0.0, 0.0, -float(altitude)]),
        velocity_ned_mps=np.array([float(speed), 0.0, 0.0]),
        missiles=0,
        flares=0,
    ))

    def advance(target: FlightTarget) -> AircraftState:
        updated = model.step(state, target, DT)
        if not updated.alive or not all(math.isfinite(x) for x in (
            updated.yaw_rad, updated.roll_rad, updated.altitude_m, updated.speed_mps
        )):
            raise RuntimeError(f"Invalid flight state for {backend} {history} {cell}")
        return updated

    initial = FlightTarget(math.radians(60 * sign * HISTORIES[history]), altitude, speed)
    for _ in range(round(duration / DT)):
        state = advance(initial)

    heading = wrap_angle(state.yaw_rad + math.radians(sign * magnitude))
    revised = FlightTarget(heading, altitude, speed)
    row = {
        "backend": backend,
        "history": history,
        **dict(zip(GRID, cell, strict=True)),
        "prior_bank_deg": math.degrees(state.roll_rad),
        "prior_speed_mps": state.speed_mps,
        "prior_altitude_m": state.altitude_m,
        "prior_heading_deg": math.degrees(state.yaw_rad),
    }
    for field in SAMPLES:
        state = advance(revised)
        row[field] = abs(math.degrees(wrap_angle(heading - state.yaw_rad)))
    return row


def _summarize(groups: dict[str, np.ndarray], cells: list[tuple[int, ...]]) -> dict:
    # All histories use the same ordered grid. Contrast within each cell first.
    diff = groups["reverse"] - groups["continue"]
    delta = diff.mean(axis=1)
    endpoint = diff[:, -1]
    by_field = {}
    for index, (field, values) in enumerate(GRID.items()):
        by_field[field] = {}
        for value in values:
            mask = [cell[index] == value for cell in cells]
            by_field[field][str(value)] = {
                "mean_deg": float(delta[mask].mean()),
                "endpoint_deg": float(endpoint[mask].mean()),
            }
    return {
        "cells": len(cells),
        "histories": {
            name: {
                "mean_deg": float(errors.mean()),
                "endpoint_deg": float(errors[:, -1].mean()),
                "mean_by_sample_deg": errors.mean(axis=0).tolist(),
                "within_2deg_endpoint": int((errors[:, -1] <= 2).sum()),
                "within_2deg_last_three": int((errors[:, -3:] <= 2).all(axis=1).sum()),
            }
            for name, errors in groups.items()
        },
        "reverse_minus_continue": {
            "mean_deg": float(delta.mean()),
            "endpoint_deg": float(endpoint.mean()),
            "positive": int((delta > TIE_DEG).sum()),
            "tied": int((abs(delta) <= TIE_DEG).sum()),
            "negative": int((delta < -TIE_DEG).sum()),
            "mean_worse_endpoint_better": int(((delta > TIE_DEG) & (endpoint < -TIE_DEG)).sum()),
            "by_field": by_field,
        },
    }


def run_benchmark(backend: str, output: str | Path) -> dict:
    """Generate a complete grid and keep generated files outside the research snapshot."""
    names = ("kinematic", "jsbsim") if backend == "both" else (backend,)
    cells = list(itertools.product(*GRID.values()))
    rows = []
    results = {}
    for name in names:
        groups = {}
        for history in HISTORIES:
            trials = [_trial(name, history, cell) for cell in cells]
            groups[history] = np.array([[row[k] for k in SAMPLES] for row in trials])
            rows.extend(trials)
        results[name] = _summarize(groups, cells)
    report = {
        "protocol": "heading_revisions_v1",
        "trials": len(rows),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "jsbsim": version("jsbsim") if "jsbsim" in names else None,
        "grid": {key: list(values) for key, values in GRID.items()},
        "dt_s": DT,
        "tie_deg": TIE_DEG,
        "backends": results,
    }
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "trials.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (directory / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
