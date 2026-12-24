"""Recompute 0039 tracking and timing from archived observations with stdlib only."""

from __future__ import annotations

import csv
import json
import lzma
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
BACKENDS = ("kinematic", "jsbsim")
DT = 0.5
HORIZON_S = 120.0
DWELL = 4
HOLD_WINDOW_S = 10.0
TOL = {"heading_deg": 2.0, "altitude_m": 50.0, "speed_mps": 5.0}
AXES = {
    "heading": ("heading_deg",),
    "altitude": ("altitude_m",),
    "speed": ("speed_mps",),
    "heading_altitude": ("heading_deg", "altitude_m"),
    "heading_speed": ("heading_deg", "speed_mps"),
    "altitude_speed": ("altitude_m", "speed_mps"),
    "heading_altitude_speed": ("heading_deg", "altitude_m", "speed_mps"),
}
RELAY_AXES = {
    version: ("heading_deg", "altitude_m", "speed_mps")
    for version in range(1, 10)
}


def close(actual: float, expected: float, *, scale: float = 1.0) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-8 * scale)


def close_error(actual: dict, expected: dict) -> bool:
    return all(close(actual[key], expected[key], scale=10.0) for key in TOL)


def wrap_degrees(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def errors(target: tuple[float, float, float], actual: tuple[float, float, float]) -> dict:
    return {
        "heading_deg": wrap_degrees(target[0] - actual[0]),
        "altitude_m": target[1] - actual[1],
        "speed_mps": target[2] - actual[2],
    }


def mae(rows: list[dict]) -> dict:
    assert rows
    return {key: fmean(abs(row[key]) for row in rows) for key in TOL}


def inside(error: dict, axes: tuple[str, ...]) -> bool:
    return all(abs(error[axis]) <= TOL[axis] for axis in axes)


def parse_rows() -> dict[tuple[str, str, str], list[dict]]:
    groups = defaultdict(list)
    with lzma.open(HERE / "observations.csv.xz", "rt", newline="") as fp:
        reader = csv.DictReader(fp)
        assert reader.fieldnames == [
            "backend",
            "trial",
            "group",
            "decision_s",
            "sample_s",
            "version",
            "holding",
            "target_heading_deg",
            "target_altitude_m",
            "target_speed_mps",
            "heading_deg",
            "altitude_m",
            "speed_mps",
        ]
        for raw in reader:
            target = tuple(
                float(raw[key])
                for key in ("target_heading_deg", "target_altitude_m", "target_speed_mps")
            )
            actual = tuple(
                float(raw[key])
                for key in ("heading_deg", "altitude_m", "speed_mps")
            )
            key = (raw["backend"], raw["group"], raw["trial"])
            groups[key].append(
                {
                    "decision_s": float(raw["decision_s"]),
                    "sample_s": float(raw["sample_s"]),
                    "version": int(raw["version"]),
                    "holding": bool(int(raw["holding"])),
                    "target": target,
                    "actual": actual,
                    "error": errors(target, actual),
                }
            )
    for key, rows in groups.items():
        assert len(rows) == round(HORIZON_S / DT), key
        for index, row in enumerate(rows):
            assert close(row["decision_s"], index * DT)
            assert close(row["sample_s"], row["decision_s"] + DT)
    return groups


def parse_events() -> dict[tuple[str, str, str], list[dict]]:
    groups = defaultdict(list)
    with (HERE / "events.csv").open(newline="") as fp:
        reader = csv.DictReader(fp)
        assert reader.fieldnames == [
            "backend",
            "trial",
            "group",
            "version",
            "issued_s",
            "received_s",
            "processed_s",
            "outcome",
            "delivery_s",
            "wait_for_tick_s",
            "target_heading_deg",
            "target_altitude_m",
            "target_speed_mps",
        ]
        for raw in reader:
            issued = float(raw["issued_s"])
            received = float(raw["received_s"])
            processed = float(raw["processed_s"])
            delivery = float(raw["delivery_s"])
            wait = float(raw["wait_for_tick_s"])
            assert close(delivery, received - issued)
            assert close(wait, processed - received)
            assert issued <= received <= processed
            expected_processed = math.ceil((received - 1e-9) / DT) * DT
            assert close(processed, expected_processed)
            target = None
            if raw["target_heading_deg"]:
                target = tuple(
                    float(raw[key])
                    for key in ("target_heading_deg", "target_altitude_m", "target_speed_mps")
                )
            groups[(raw["backend"], raw["group"], raw["trial"])].append(
                {
                    "version": int(raw["version"]),
                    "issued_s": issued,
                    "received_s": received,
                    "processed_s": processed,
                    "outcome": raw["outcome"],
                    "delivery_s": delivery,
                    "wait_for_tick_s": wait,
                    "target": target,
                }
            )
    return groups


def changes_from_events(events: list[dict]) -> list[dict]:
    return sorted(
        (
            event
            for event in events
            if event["outcome"] in {"applied", "cancelled"}
        ),
        key=lambda event: event["processed_s"],
    )


def command_stats(
    rows: list[dict], events: list[dict], axes_by_version: dict[int, tuple[str, ...]]
) -> list[dict]:
    changes = changes_from_events(events)
    result = []
    for index, change in enumerate(changes):
        if change["outcome"] != "applied":
            continue
        version = change["version"]
        applied = change["processed_s"]
        next_s = changes[index + 1]["processed_s"] if index + 1 < len(changes) else HORIZON_S
        samples = [row for row in rows if applied <= row["decision_s"] < next_s]
        axes = axes_by_version[version]
        run = max_run = 0
        entered = stable = None
        for row in samples:
            if inside(row["error"], axes):
                run += 1
                max_run = max(max_run, run)
                if entered is None:
                    entered = row["sample_s"]
                if run >= DWELL and stable is None:
                    stable = row["sample_s"]
            else:
                run = 0
        if stable is not None:
            status = "stable"
        elif next_s < HORIZON_S:
            status = "interrupted"
        else:
            status = "unsettled"
        result.append(
            {
                "version": version,
                "issued_s": change["issued_s"],
                "received_s": change["received_s"],
                "applied_s": applied,
                "status": status,
                "entered_s": entered,
                "stable_s": stable,
                "max_inside_samples": max_run,
                "receive_to_applied_s": applied - change["received_s"],
                "execution_to_stable_s": None if stable is None else stable - applied,
                "issue_to_stable_s": None if stable is None else stable - change["issued_s"],
                "final_error": samples[-1]["error"],
            }
        )
    return result


def hold_stats(rows: list[dict], events: list[dict]) -> list[dict]:
    changes = changes_from_events(events)
    result = []
    for index, change in enumerate(changes):
        if change["outcome"] != "cancelled":
            continue
        applied = change["processed_s"]
        next_s = changes[index + 1]["processed_s"] if index + 1 < len(changes) else HORIZON_S
        samples = [
            row["error"] for row in rows if applied <= row["decision_s"] < next_s
        ]
        window = len(samples) * DT
        result.append(
            {
                "version": change["version"],
                "outcome": "cancelled",
                "issued_s": change["issued_s"],
                "received_s": change["received_s"],
                "applied_s": applied,
                "window_s": window,
                "complete_window": window >= HOLD_WINDOW_S - 1e-9,
                "samples": len(samples),
                "within_tolerance": bool(samples)
                and all(inside(error, tuple(TOL)) for error in samples),
                "max_abs_error": {
                    key: max(abs(error[key]) for error in samples) for key in TOL
                },
            }
        )
    return result


def issuer_score(rows: list[dict], reference: list[dict]) -> dict:
    issuer_errors, matched_onboard = [], []
    mismatches = 0
    for row, ref in zip(rows, reference, strict=True):
        assert close(row["decision_s"], ref["decision_s"])
        mismatches += int(row["version"] != ref["version"])
        if not ref["holding"]:
            issuer_errors.append(errors(ref["target"], row["actual"]))
            matched_onboard.append(row["error"])
    return {
        "version_mismatch_steps": mismatches,
        "issuer_scored_steps": len(issuer_errors),
        "issuer_mae": mae(issuer_errors),
        "matched_tracking_mae": mae(matched_onboard),
    }


def same_state(rows: list[dict], other: list[dict]) -> bool:
    for a, b in zip(rows, other, strict=True):
        if (
            a["decision_s"] != b["decision_s"]
            or a["version"] != b["version"]
            or a["holding"] != b["holding"]
            or a["target"] != b["target"]
            or a["actual"] != b["actual"]
        ):
            return False
    return True


def check_summary(summary: dict, rows: list[dict], events: list[dict], reference: list[dict]) -> dict:
    assert summary["steps"] == len(rows) == 240
    assert summary["outcomes"] == dict(Counter(event["outcome"] for event in events))
    assert close_error(summary["tracking_mae"], mae([row["error"] for row in rows]))
    issued = issuer_score(rows, reference)
    for key, value in issued.items():
        if isinstance(value, dict):
            assert close_error(summary[key], value), (key, summary[key], value)
        else:
            assert summary[key] == value, (key, summary[key], value)
    return issued


def check_csvs(manifest: dict) -> None:
    with (HERE / "maneuvers.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 14
    for row in rows:
        expected = manifest["backends"][row["backend"]]["maneuvers"][row["maneuver"]]
        assert row["status"] == expected["status"]
        assert int(row["max_inside_samples"]) == expected["max_inside_samples"]
        assert (row["stable_s"] == "") == (expected["stable_s"] is None)
        if expected["stable_s"] is not None:
            assert close(float(row["stable_s"]), expected["stable_s"])
        for csv_key, result_key in (
            ("final_heading_error_deg", "heading_deg"),
            ("final_altitude_error_m", "altitude_m"),
            ("final_speed_error_mps", "speed_mps"),
        ):
            assert close(float(row[csv_key]), expected["final_error"][result_key], scale=10.0)
    with (HERE / "commands.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 8
    for row in rows:
        expected = next(
            item
            for item in manifest["backends"][row["backend"]]["relay"]["commands"]
            if item["version"] == int(row["version"])
        )
        assert row["status"] == expected["status"]
        for key in ("stable_s", "execution_to_stable_s", "issue_to_stable_s"):
            assert (row[key] == "") == (expected[key] is None)
            if expected[key] is not None:
                assert close(float(row[key]), expected[key])
    with (HERE / "holds.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 4
    for row in rows:
        expected = next(
            item
            for item in manifest["backends"][row["backend"]]["relay"]["holds"]
            if item["version"] == int(row["version"])
        )
        assert bool(int(row["within_tolerance"])) == expected["within_tolerance"]
        assert bool(int(row["complete_window"])) == expected["complete_window"]
        assert int(row["samples"]) == expected["samples"]
        for csv_key, result_key in (
            ("max_heading_error_deg", "heading_deg"),
            ("max_altitude_error_m", "altitude_m"),
            ("max_speed_error_mps", "speed_mps"),
        ):
            assert close(float(row[csv_key]), expected["max_abs_error"][result_key], scale=10.0)


def check() -> None:
    manifest = json.loads((HERE / "manifest.json").read_text())
    assert manifest["protocol"] in {"order_tracking_v1", "order_generalization_v1"}
    assert manifest["dt_s"] == DT and manifest["steps_per_flight"] == 240
    assert manifest["tolerances"] == TOL and manifest["dwell_samples"] == DWELL
    assert tuple(manifest["backends"]) == BACKENDS
    rows = parse_rows()
    events = parse_events()
    assert len(rows) == len(events) == 20, (len(rows), len(events))
    assert set(rows) == set(events)
    commands_seen = {}
    holds_seen = {}
    for backend in BACKENDS:
        summary = manifest["backends"][backend]
        assert set(summary["maneuvers"]) == set(
            name for backend_name, group, name in rows if backend_name == backend and group == "maneuver"
        )
        for name, expected in summary["maneuvers"].items():
            axes = tuple(expected["axes"])
            assert axes and set(axes) <= set(TOL)
            key = (backend, "maneuver", name)
            event_rows = events[key]
            assert len(event_rows) == 1
            assert event_rows[0]["version"] == 1
            assert event_rows[0]["outcome"] == "applied"
            assert event_rows[0]["processed_s"] == 0.0
            stats = command_stats(rows[key], event_rows, {1: axes})[0]
            assert stats["status"] == expected["status"]
            assert stats["stable_s"] == expected["stable_s"]
            assert stats["max_inside_samples"] == expected["max_inside_samples"]
            assert close_error(stats["final_error"], expected["final_error"])
        immediate = rows[backend, "immediate", "relay"]
        for group in ("immediate", "delayed", "clean"):
            key = (backend, group, "relay")
            checked = check_summary(
                summary["relay"][group], rows[key], events[key], immediate
            )
            if group == "immediate":
                assert close_error(
                    summary["relay"][group]["issuer_mae"],
                    checked["matched_tracking_mae"],
                )
            stats = command_stats(rows[key], events[key], RELAY_AXES)
            counts = dict(Counter(item["status"] for item in stats))
            if counts:
                assert counts == summary["relay"][group]["command_statuses"]
            else:
                assert summary["relay"][group]["command_statuses"] == {}
        assert summary["relay"]["ignored_deliveries_match_clean"] is True
        assert summary["relay"]["reset_replay_match"] is True
        assert same_state(
            rows[backend, "delayed", "relay"],
            rows[backend, "clean", "relay"],
        )
        delayed_commands = command_stats(
            rows[backend, "delayed", "relay"],
            events[backend, "delayed", "relay"],
            RELAY_AXES,
        )
        assert len(delayed_commands) == len(summary["relay"]["commands"])
        for actual, expected in zip(delayed_commands, summary["relay"]["commands"], strict=True):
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
            ):
                if isinstance(expected[key], float):
                    assert close(actual[key], expected[key])
                else:
                    assert actual[key] == expected[key]
        commands_seen[backend] = delayed_commands
        holds = hold_stats(
            rows[backend, "delayed", "relay"],
            events[backend, "delayed", "relay"],
        )
        assert len(holds) == len(summary["relay"]["holds"]) == 2
        for actual, expected in zip(holds, summary["relay"]["holds"], strict=True):
            for key in (
                "version",
                "outcome",
                "issued_s",
                "received_s",
                "applied_s",
                "window_s",
                "complete_window",
                "samples",
                "within_tolerance",
            ):
                if isinstance(expected[key], float):
                    assert close(actual[key], expected[key])
                else:
                    assert actual[key] == expected[key]
            assert close_error(actual["max_abs_error"], expected["max_abs_error"])
        holds_seen[backend] = holds
        assert summary["relay"]["delayed"]["outcomes"] == {
            "applied": 4,
            "cancelled": 2,
            "stale": 1,
            "duplicate": 1,
        }
        stale = [
            event
            for event in events[backend, "delayed", "relay"]
            if event["outcome"] == "stale"
        ]
        assert len(stale) == 1 and stale[0]["version"] == 2
        duplicate = [
            event
            for event in events[backend, "delayed", "relay"]
            if event["outcome"] == "duplicate"
        ]
        assert len(duplicate) == 1 and duplicate[0]["version"] == 5
    check_csvs(manifest)
    print(
        "Verified 4,800 step observations, 58 events, 40 command evaluations "
        "and 4 hold windows."
    )
    for backend in BACKENDS:
        print(
            backend,
            "delayed commands:",
            [(row["version"], row["status"]) for row in commands_seen[backend]],
            "holds within tolerance:",
            [row["within_tolerance"] for row in holds_seen[backend]],
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    check()
