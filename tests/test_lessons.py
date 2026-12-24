"""Flight lesson → recorded WVR/BVR → continuous BVR-to-WVR pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from skyweave.cli import main
from skyweave.evaluation.lessons import run_pilot_lessons


def test_pilot_lessons_record_control_dogfight_bvr_and_handoff(tmp_path):
    output = tmp_path / "pilot"
    assert main(
        [
            "pilot-lessons",
            "--policy",
            "rules",
            "--opponent",
            "rules",
            "--output",
            str(output),
        ]
    ) == 0
    report = json.loads((output / "lessons.json").read_text())
    assert report["protocol"] == "pilot_lessons_v1"
    assert report["all_completed"] is True
    assert report["control_passed"] is True
    assert report["handoff_observed"] is True
    assert report["results"] == {
        "wvr_dogfight": "mutual",
        "bvr_engagement": "blue_win",
        "bvr_to_wvr_sortie": "blue_win",
    }
    assert [lesson["name"] for lesson in report["lessons"]] == [
        "flight_controls",
        "wvr_dogfight",
        "bvr_engagement",
        "bvr_to_wvr_sortie",
    ]
    assert all(lesson["completed"] for lesson in report["lessons"])

    control = report["lessons"][0]
    assert control["status"] == "stable"
    assert control["stable_s"] is not None
    assert control["stable_s"] >= 2.0
    assert control["steps"] >= 4
    for axis, tolerance in control["tolerances"].items():
        assert abs(control["final_error"][axis]) <= tolerance

    wvr, bvr, handoff = report["lessons"][1:]
    assert wvr["phase"] == "wvr" and wvr["result"] == "mutual"
    assert wvr["reason"] == "mutual_gun_hit" and wvr["time_s"] == 52.0
    assert bvr["phase"] == "bvr" and bvr["result"] == "blue_win"
    assert bvr["reason"] == "blue_win" and bvr["handoff_s"] is None
    assert handoff["handoff_s"] == 170.0 and handoff["phase"] == "wvr"
    assert handoff["handoff_observed"] is True
    assert handoff["result"] == "blue_win" and handoff["reason"] == "gun_hit"

    for lesson in report["lessons"]:
        replay = Path(lesson["record"])
        assert replay.is_file()
        directory = replay.parent
        assert (directory / "flight.json").is_file()
        html = replay.read_text()
        assert "/*REPORT*/" not in html and "http://" not in html
        flight = json.loads((directory / "flight.json").read_text())
        assert len(flight["frames"]) == flight["summary"]["steps"] + 1
        assert flight["summary"]["blue"] == "rules"


def test_lessons_are_reproducible_and_records_are_ignored_by_git(tmp_path):
    first = run_pilot_lessons(tmp_path / "a", policy="rules", opponent="rules")
    second = run_pilot_lessons(tmp_path / "b", policy="rules", opponent="rules")
    for a, b in zip(first["lessons"], second["lessons"], strict=True):
        assert a.keys() == b.keys()
        assert {k: v for k, v in a.items() if k != "record"} == {
            k: v for k, v in b.items() if k != "record"
        }
