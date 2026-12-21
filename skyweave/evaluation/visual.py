"""0029: distinguish visual measurement noise from the lag of a noiseless filter."""

from __future__ import annotations

import math

import numpy as np

from ..core.wvr_tactics import WvrTactics
from ..core.wvr_versus import WvrVersusEnv
from .rotation import QUIET


def _errors(samples: list[np.ndarray]) -> dict:
    """Vectors are in the horizontal heading frame with a positive down axis."""
    if not samples:
        return {"count": 0, "mean": None, "std": None, "rms_norm": None, "p95_norm": None}
    values = np.asarray(samples)
    norms = np.linalg.norm(values, axis=1)
    return {
        "count": len(samples),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "rms_norm": float(np.sqrt(np.mean(norms**2))),
        "p95_norm": float(np.percentile(norms, 95)),
    }


def _trial(seed: int, rotated: bool, max_time_s: float, errors: dict) -> dict:
    noisy = WvrVersusEnv(observation_schema="v4", max_time_s=max_time_s)
    quiet = WvrVersusEnv(observation_schema="v4", sensor_config=QUIET, max_time_s=max_time_s)
    for env in (noisy, quiet):
        env.reset(seed=seed, rotate_180=rotated)

    # Same scenario and controls, independent noise across orientations and seats.
    streams = np.random.SeedSequence([seed, int(rotated), 29]).spawn(2)
    seats = []
    for station, reference, view, stream in zip(
        (noisy.blue, noisy.red), (quiet.blue, quiet.red),
        (noisy.wt_blue, noisy.wt_red), streams, strict=True,
    ):
        station.reset_station(int(stream.generate_state(1)[0]))
        view.reset_tactics()
        sparse = WvrTactics(station, observation_schema="v4")
        sparse.reset_tactics()
        seats.append((station, reference, view, sparse))

    controls = np.random.default_rng(seed ^ 0x29)
    counts = dict(
        current=0, memory=0, unknown=0, read_checks=0, read_mismatches=0,
        state_mismatches=0, contact_duration_mismatches=0,
        last_seen_age_mismatches=0, own_state_mismatches=0,
    )
    last_seen = [None, None]
    started = [None, None]
    index = {name: i for i, name in enumerate(noisy.observation_names)}
    while not noisy.done:
        for side, (station, reference, view, sparse) in enumerate(seats):
            obs = view._observation()
            if not np.isfinite(obs).all():
                raise ValueError(f"Nonfinite observation at seed {seed}")
            # Only read the sparse view on every fifth frame and during gaps.
            if noisy.world.step_count % 5 == 0 or not station.visual_sensor.valid:
                counts["read_checks"] += 1
                counts["read_mismatches"] += int(not np.array_equal(obs, sparse._observation()))
            sensor, clean = station.visual_sensor, reference.visual_sensor
            if not (
                np.array_equal(station.own.position_ned_m, reference.own.position_ned_m)
                and np.array_equal(station.own.velocity_ned_mps, reference.own.velocity_ned_mps)
            ):
                raise RuntimeError(f"Controls failed to match trajectories at seed {seed}")
            if sensor.valid != clean.valid:
                raise RuntimeError(f"Visibility mismatch at seed {seed}")
            if sensor.valid:
                last_seen[side] = noisy.time_s
                if started[side] is None:
                    started[side] = noisy.time_s
            else:
                started[side] = None
            prior = last_seen[side]
            flags = (
                obs[index["target_detected"]], obs[index["tactic_memory_only"]],
                obs[index["tactic_last_seen_bearing_valid"]],
            )
            counts["state_mismatches"] += int(
                flags != (sensor.valid, not sensor.valid and prior is not None, prior is not None)
            )
            start = started[side]
            duration = 0.0 if start is None else min((noisy.time_s - start) / 15.0, 1.0)
            counts["contact_duration_mismatches"] += int(
                abs(float(obs[index["tactic_continuous_contact_norm"]]) - duration) > 1e-5
            )
            age = 0.0 if prior is None else min((noisy.time_s - prior) / 30.0, 1.0)
            counts["last_seen_age_mismatches"] += int(
                abs(float(obs[index["tactic_time_since_contact_norm"]]) - age) > 1e-5
            )
            if not sensor.valid:
                counts["memory" if prior is not None else "unknown"] += 1
                counts["own_state_mismatches"] += int(
                    abs(float(obs[index["altitude_norm"]]) - station.own.altitude_m / 15000)
                    > 1e-5
                )
                continue
            counts["current"] += 1
            c, s = math.cos(station.own.yaw_rad), math.sin(station.own.yaw_rad)
            local = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            for field, unit in (("position_ned_m", "m"), ("velocity_ned_mps", "mps")):
                measured, baseline = getattr(sensor, field), getattr(clean, field)
                truth = getattr(station.target, field)
                errors[f"noise_{unit}"].append(local @ (measured - baseline))
                errors[f"filter_{unit}"].append(local @ (baseline - truth))
                errors[f"total_{unit}"].append(local @ (measured - truth))
        actions = controls.uniform(-0.25, 0.25, size=(2, 3))
        noisy.step(*actions)
        quiet.step(*actions)
        if noisy.done != quiet.done or noisy.termination_reason != quiet.termination_reason:
            raise RuntimeError(f"Fixed controls produced different endings at seed {seed}")
    return {"seed": seed, "rotation_deg": 180 if rotated else 0, **counts}


def audit_visual(*, seed: int, episodes: int, max_time_s: float) -> dict:
    if seed < 0 or episodes < 1 or not math.isfinite(max_time_s) or max_time_s <= 0:
        raise ValueError("Expected nonnegative seed, positive episodes and finite positive duration")
    trials, summary = [], {}
    for rotation in (0, 180):
        errors = {
            f"{source}_{unit}": []
            for source in ("noise", "filter", "total") for unit in ("m", "mps")
        }
        rows = [_trial(seed + i, bool(rotation), max_time_s, errors) for i in range(episodes)]
        trials.extend(rows)
        summary[str(rotation)] = {
            "counts": {
                key: sum(row[key] for row in rows)
                for key in rows[0] if key not in {"seed", "rotation_deg"}
            },
            "errors": {key: _errors(values) for key, values in errors.items()},
        }
    return {
        "protocol": "wvr_visual_history_v1", "schema": "v4", "seed": seed,
        "episodes_per_orientation": episodes, "max_time_s": max_time_s,
        "axes": ["forward_horizontal", "right_horizontal", "down"],
        "orientations": summary, "trials": trials,
    }
