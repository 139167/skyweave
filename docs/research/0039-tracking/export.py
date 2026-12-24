"""Export compact, lossless step records from the local 0039 tracking report."""

from __future__ import annotations

import argparse
import csv
import json
import lzma
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = ROOT / "runs/validation/0039/tracking.json"


def _number(value: float | None) -> str:
    return "" if value is None else repr(value)


def _degrees(radians: float) -> float:
    return math.degrees(radians)


def export(report_path: Path, out: Path) -> None:
    report = json.loads(report_path.read_bytes())
    if (
        report["protocol"] not in {"order_tracking_v1", "order_generalization_v1"}
        or report["dt_s"] != 0.5
        or report["steps_per_flight"] != 240
        or tuple(report["backends"]) != ("kinematic", "jsbsim")
    ):
        raise ValueError("Unexpected tracking report or backends")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {key: value for key, value in report.items() if key != "trials"}
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    observations = [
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
    events_header = [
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
    with lzma.open(out / "observations.csv.xz", "wt", newline="", preset=6) as obs_file, (
        out / "events.csv"
    ).open("w", newline="") as event_file:
        obs = csv.writer(obs_file, lineterminator="\n")
        events = csv.writer(event_file, lineterminator="\n")
        obs.writerow(observations)
        events.writerow(events_header)
        for backend, trial_group in report["trials"].items():
            flights = [
                (name, "maneuver", flight)
                for name, flight in trial_group["maneuvers"].items()
            ]
            flights += [
                ("relay", group, trial_group["relay"][group])
                for group in ("immediate", "delayed", "clean")
            ]
            for trial, group, flight in flights:
                for row in flight["steps"]:
                    target = row["target"]
                    actual = row["after"]
                    obs.writerow(
                        [
                            backend,
                            trial,
                            group,
                            _number(row["time_s"]),
                            _number(row["time_s"] + report["dt_s"]),
                            row["version"],
                            int(row["holding"]),
                            _number(_degrees(target["heading_rad"])),
                            _number(target["altitude_m"]),
                            _number(target["speed_mps"]),
                            _number(_degrees(actual["heading_rad"])),
                            _number(actual["altitude_m"]),
                            _number(actual["speed_mps"]),
                        ]
                    )
                for event in flight["events"]:
                    target = event["target"]
                    events.writerow(
                        [
                            backend,
                            trial,
                            group,
                            event["version"],
                            _number(event["issued_s"]),
                            _number(event["received_s"]),
                            _number(event["processed_s"]),
                            event["outcome"],
                            _number(event["delivery_s"]),
                            _number(event["wait_for_tick_s"]),
                            "" if target is None else _number(_degrees(target["heading_rad"])),
                            "" if target is None else _number(target["altitude_m"]),
                            "" if target is None else _number(target["speed_mps"]),
                        ]
                    )

    with (out / "maneuvers.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "maneuver",
                "status",
                "stable_s",
                "max_inside_samples",
                "final_heading_error_deg",
                "final_altitude_error_m",
                "final_speed_error_mps",
            ]
        )
        for backend, summary in report["backends"].items():
            for name, row in summary["maneuvers"].items():
                error = row["final_error"]
                writer.writerow(
                    [
                        backend,
                        name,
                        row["status"],
                        _number(row["stable_s"]),
                        row["max_inside_samples"],
                        _number(error["heading_deg"]),
                        _number(error["altitude_m"]),
                        _number(error["speed_mps"]),
                    ]
                )

    with (out / "commands.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "group",
                "version",
                "status",
                "stable_s",
                "receive_to_applied_s",
                "execution_to_stable_s",
                "issue_to_stable_s",
            ]
        )
        for backend, summary in report["backends"].items():
            for row in summary["relay"]["commands"]:
                writer.writerow(
                    [
                        backend,
                        "delayed",
                        row["version"],
                        row["status"],
                        _number(row["stable_s"]),
                        _number(row["receive_to_applied_s"]),
                        _number(row["execution_to_stable_s"]),
                        _number(row["issue_to_stable_s"]),
                    ]
                )

    with (out / "holds.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "version",
                "within_tolerance",
                "complete_window",
                "window_s",
                "samples",
                "max_heading_error_deg",
                "max_altitude_error_m",
                "max_speed_error_mps",
            ]
        )
        for backend, summary in report["backends"].items():
            for row in summary["relay"]["holds"]:
                error = row["max_abs_error"]
                writer.writerow(
                    [
                        backend,
                        row["version"],
                        int(row["within_tolerance"]),
                        int(row["complete_window"]),
                        _number(row["window_s"]),
                        row["samples"],
                        _number(error["heading_deg"]),
                        _number(error["altitude_m"]),
                        _number(error["speed_mps"]),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.report, args.out)
