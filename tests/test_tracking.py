"""0039: closed-loop order tracking, timing decomposition and reset isolation."""

import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from skyweave.cli import main
from skyweave.core.decision import FlightTarget
from skyweave.core.state import AircraftState
from skyweave.evaluation import tracking


def _state(heading_deg: float = 0.0, altitude_m: float = 4000.0, speed_mps: float = 220.0) -> AircraftState:
    heading = math.radians(heading_deg)
    return AircraftState(
        "single",
        "solo",
        np.array([0.0, 0.0, -altitude_m]),
        np.array([speed_mps * math.cos(heading), speed_mps * math.sin(heading), 0.0]),
        yaw_rad=heading,
    )


def _samples(states: list[AircraftState], step_s: float = 0.5) -> list[tuple[int, object, AircraftState, AircraftState]]:
    return [
        (i, SimpleNamespace(time_s=i * step_s), state, state)
        for i, state in enumerate(states)
    ]


TARGET = FlightTarget(0.0, 4000.0, 220.0)
TARGET_ROW = {
    "heading_rad": 0.0,
    "altitude_m": 4000.0,
    "speed_mps": 220.0,
    "flight_path_angle_rad": None,
}
CHANGE = {
    "version": 1,
    "outcome": "applied",
    "issued_s": 0.0,
    "received_s": 0.0,
    "applied_s": 0.0,
    "target": TARGET_ROW,
}


def test_stability_requires_four_consecutive_samples_and_reports_completion_time():
    raw = _samples([_state()] * 5)
    result = tracking._command_stats(raw, [CHANGE], {1: tracking.ALL_AXES})[0]
    assert result["status"] == "stable"
    assert result["entered_s"] == 0.5
    assert result["stable_s"] == 2.0
    assert result["execution_to_stable_s"] == 2.0
    assert result["issue_to_stable_s"] == 2.0
    assert result["max_inside_samples"] == 5


def test_unsettled_and_interrupted_keep_partial_observation_without_fake_time():
    outside = _state(heading_deg=3.0)
    raw = _samples([_state(), _state(), outside, _state(), _state(), outside])
    unsettled = tracking._command_stats(
        raw, [CHANGE], {1: ("heading_deg",)}
    )[0]
    assert unsettled["status"] == "unsettled"
    assert unsettled["stable_s"] is None and unsettled["execution_to_stable_s"] is None
    assert unsettled["entered_s"] == 0.5
    assert unsettled["max_inside_samples"] == 2
    assert unsettled["final_error"]["heading_deg"] == pytest.approx(-3.0)

    later = copy.deepcopy(CHANGE)
    later.update(version=2, issued_s=1.0, received_s=1.0, applied_s=1.0)
    commands = tracking._command_stats(raw, [CHANGE, later], {1: tracking.ALL_AXES, 2: tracking.ALL_AXES})
    assert commands[0]["status"] == "interrupted"
    assert commands[0]["stable_s"] is None
    assert commands[0]["max_inside_samples"] == 2


def test_single_axis_criterion_ignores_other_axes_but_keeps_their_error():
    off_axis = _state(altitude_m=4500.0, speed_mps=250.0)
    raw = _samples([off_axis] * 4)
    result = tracking._command_stats(raw, [CHANGE], {1: ("heading_deg",)})[0]
    assert result["status"] == "stable"
    assert result["final_error"]["heading_deg"] == 0.0
    assert result["final_error"]["altitude_m"] == pytest.approx(-500.0)
    assert result["final_error"]["speed_mps"] == pytest.approx(-30.0)


@pytest.fixture(scope="module")
def kinematic_report():
    return tracking.validate_tracking("kinematic")


def test_cli_report_is_deterministic_and_kinematic_maneuvers_settle(tmp_path, kinematic_report):
    path = tmp_path / "reports" / "tracking.json"
    assert main(["validate-order-tracking", "--backend", "kinematic", "--output", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report == kinematic_report
    assert report["protocol"] == "order_tracking_v1"
    assert report["tolerances"] == {"heading_deg": 2.0, "altitude_m": 50.0, "speed_mps": 5.0}
    assert report["dwell_samples"] == 4
    maneuvers = report["backends"]["kinematic"]["maneuvers"]
    assert list(maneuvers) == [m.name for m in tracking.MANEUVERS]
    assert {row["status"] for row in maneuvers.values()} == {"stable"}
    assert maneuvers["heading"]["stable_s"] == 5.0
    assert maneuvers["speed"]["stable_s"] == 3.0


def test_relay_delivery_wait_execution_and_clean_comparison(kinematic_report):
    relay = kinematic_report["backends"]["kinematic"]["relay"]
    delayed = relay["delayed"]
    immediate = relay["immediate"]
    clean = relay["clean"]
    assert relay["ignored_deliveries_match_clean"] is True
    assert relay["reset_replay_match"] is True
    assert delayed["outcomes"] == {"applied": 4, "cancelled": 2, "stale": 1, "duplicate": 1}
    assert immediate["outcomes"] == {"applied": 5, "cancelled": 2, "duplicate": 1}
    assert clean["outcomes"] == {"applied": 4, "cancelled": 2}
    assert clean["issuer_mae"] == delayed["issuer_mae"]
    assert clean["matched_tracking_mae"] == delayed["matched_tracking_mae"]
    assert delayed["issuer_mae"] != delayed["matched_tracking_mae"]
    assert delayed["version_mismatch_steps"] > 0
    assert delayed["issuer_scored_steps"] == 200

    events = kinematic_report["trials"]["kinematic"]["relay"]["delayed"]["events"]
    by_version = {(e["version"], e["processed_s"]): e for e in events}
    assert by_version[2, 58.0]["outcome"] == "stale"
    assert by_version[5, 52.5]["outcome"] == "applied"
    assert by_version[5, 60.5]["outcome"] == "duplicate"
    assert by_version[5, 60.5]["delivery_s"] == pytest.approx(8.2)
    assert by_version[5, 60.5]["wait_for_tick_s"] == pytest.approx(0.3)

    for command in relay["commands"]:
        assert command["status"] == "stable"
        assert command["receive_to_applied_s"] == pytest.approx(
            command["applied_s"] - command["received_s"]
        )
        assert command["execution_to_stable_s"] == pytest.approx(
            command["stable_s"] - command["applied_s"]
        )
        assert command["issue_to_stable_s"] == pytest.approx(
            command["stable_s"] - command["issued_s"]
        )
        assert command["execution_to_stable_s"] >= 2.0
        matched = next(
            e for e in events
            if e["version"] == command["version"] and e["processed_s"] == command["applied_s"]
        )
        assert matched["execution"]["stable_s"] == command["stable_s"]


def test_cancellation_freezes_and_keeps_target_for_full_window(kinematic_report):
    relay = kinematic_report["backends"]["kinematic"]["relay"]
    holds = relay["holds"]
    assert [hold["version"] for hold in holds] == [4, 7]
    for hold in holds:
        assert hold["complete_window"] is True
        assert hold["window_s"] == pytest.approx(10.0)
        assert hold["samples"] == 20
        assert hold["within_tolerance"] is True
        assert set(hold["max_abs_error"]) == set(tracking.ALL_AXES)
        assert all(value <= 1e-10 for value in hold["max_abs_error"].values())
    events = kinematic_report["trials"]["kinematic"]["relay"]["delayed"]["events"]
    cancel_events = [e for e in events if e["outcome"] == "cancelled"]
    assert len(cancel_events) == 2
    for event in cancel_events:
        assert event["hold"]["within_tolerance"] is True


def test_jsbsim_v2_sustains_tracking_and_cancel_holds():
    pytest.importorskip("jsbsim")
    report = tracking.validate_tracking("jsbsim", jsbsim_controller="v2")
    backend = report["backends"]["jsbsim"]
    assert backend["relay"]["ignored_deliveries_match_clean"] is True
    assert backend["relay"]["reset_replay_match"] is True
    for name, summary in backend["maneuvers"].items():
        assert summary["status"] == "stable", name
        assert summary["stable_s"] is not None
        axes = tuple(summary["axes"])
        rows = report["trials"]["jsbsim"]["maneuvers"][name]["steps"]
        for row in rows:
            if row["time_s"] + tracking.DT >= summary["stable_s"]:
                assert all(
                    abs(row["tracking_error"][axis]) <= tracking.TOLERANCES[axis]
                    for axis in axes
                ), (name, row["time_s"])
        assert all(
            abs(summary["final_error"][axis]) <= tracking.TOLERANCES[axis]
            for axis in axes
        ), name
    assert all(hold["within_tolerance"] for hold in backend["relay"]["holds"])
    statuses = {
        command["version"]: command["status"]
        for command in backend["relay"]["commands"]
    }
    assert list(statuses) == [1, 3, 5, 8]
    assert sum(status == "stable" for status in statuses.values()) >= 3
    with pytest.raises(ValueError, match="Unknown JSBSim controller"):
        tracking.validate_tracking("jsbsim", jsbsim_controller="unknown")


def test_jsbsim_v3_valid_feedback_preserves_0039_sustaining():
    pytest.importorskip("jsbsim")
    report = tracking.validate_tracking("jsbsim", jsbsim_controller="v3")
    backend = report["backends"]["jsbsim"]
    assert backend["relay"]["ignored_deliveries_match_clean"] is True
    assert backend["relay"]["reset_replay_match"] is True
    for name, summary in backend["maneuvers"].items():
        assert summary["status"] == "stable", name
        rows = report["trials"]["jsbsim"]["maneuvers"][name]["steps"]
        axes = summary["axes"]
        for row in rows:
            if row["time_s"] + tracking.DT >= summary["stable_s"]:
                assert all(
                    abs(row["tracking_error"][axis]) <= tracking.TOLERANCES[axis]
                    for axis in axes
                ), (name, row["time_s"])
    assert all(hold["within_tolerance"] for hold in backend["relay"]["holds"])
    statuses = {
        command["version"]: command["status"]
        for command in backend["relay"]["commands"]
    }
    assert statuses == {1: "interrupted", 3: "interrupted", 5: "interrupted", 8: "stable"}
