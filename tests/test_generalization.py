"""0041: held-out targets expose remaining JSBSim v2 generalization gaps."""

from __future__ import annotations

import math

import pytest

from skyweave.core.orders import FlightOrder
from skyweave.evaluation import generalization, tracking


def test_heldout_protocol_uses_new_targets_and_delivery_times():
    assert generalization.PROTOCOL == "order_generalization_v1"
    assert len(generalization.MANEUVERS) == 7
    heldout_targets = {
        (
            round(math.degrees(maneuver.target.heading_rad)),
            maneuver.target.altitude_m,
            maneuver.target.speed_mps,
        )
        for maneuver in generalization.MANEUVERS
    }
    prior_targets = {
        (
            round(math.degrees(maneuver.target.heading_rad)),
            maneuver.target.altitude_m,
            maneuver.target.speed_mps,
        )
        for maneuver in tracking.MANEUVERS
    }
    assert heldout_targets.isdisjoint(prior_targets)
    assert [order.version for order in generalization.DELAYED] == [1, 2, 3, 4, 5, 5, 6, 7]
    assert [order.received_s for order in generalization.DELAYED] == [
        0.0, 58.0, 28.2, 54.25, 64.2, 74.2, 84.2, 94.2,
    ]
    assert [order.version for order in generalization.CLEAN] == [1, 3, 4, 5, 6, 7]
    assert all(isinstance(order, FlightOrder) for order in generalization.DELAYED)


def test_v2_heldout_run_records_one_sustained_failure_and_unsettled_final_order():
    report = generalization.validate_generalization("jsbsim", jsbsim_controller="v2")
    backend = report["backends"]["jsbsim"]
    assert backend["relay"]["ignored_deliveries_match_clean"] is True
    assert backend["relay"]["reset_replay_match"] is True

    exits = {}
    for name, summary in backend["maneuvers"].items():
        assert summary["status"] == "stable"
        axes = summary["axes"]
        rows = report["trials"]["jsbsim"]["maneuvers"][name]["steps"]
        exits[name] = sum(
            not all(
                abs(row["tracking_error"][axis]) <= report["tolerances"][axis]
                for axis in axes
            )
            for row in rows
            if row["time_s"] + report["dt_s"] >= summary["stable_s"]
        )
    assert exits["descent_accel"] > 0
    assert all(count == 0 for name, count in exits.items() if name != "descent_accel")

    assert all(hold["within_tolerance"] for hold in backend["relay"]["holds"])
    statuses = {
        command["version"]: command["status"]
        for command in backend["relay"]["commands"]
    }
    assert statuses == {1: "stable", 3: "stable", 5: "stable", 7: "unsettled"}
    outcomes = [event["outcome"] for event in report["trials"]["jsbsim"]["relay"]["delayed"]["events"]]
    assert outcomes.count("stale") == 1 and outcomes.count("duplicate") == 1


def test_heldout_rejects_unknown_controller():
    with pytest.raises(ValueError, match="Unknown JSBSim controller"):
        generalization.validate_generalization("jsbsim", jsbsim_controller="unknown")


def test_v3_valid_vertical_speed_feedback_repairs_heldout_sustaining():
    report = generalization.validate_generalization("jsbsim", jsbsim_controller="v3")
    backend = report["backends"]["jsbsim"]
    assert backend["relay"]["ignored_deliveries_match_clean"] is True
    assert backend["relay"]["reset_replay_match"] is True
    for name, summary in backend["maneuvers"].items():
        assert summary["status"] == "stable", name
        rows = report["trials"]["jsbsim"]["maneuvers"][name]["steps"]
        axes = summary["axes"]
        for row in rows:
            if row["time_s"] + report["dt_s"] >= summary["stable_s"]:
                assert all(
                    abs(row["tracking_error"][axis]) <= report["tolerances"][axis]
                    for axis in axes
                ), (name, row["time_s"])
    assert all(hold["within_tolerance"] for hold in backend["relay"]["holds"])
    statuses = {
        command["version"]: command["status"]
        for command in backend["relay"]["commands"]
    }
    assert statuses == {
        1: "interrupted",
        3: "interrupted",
        5: "stable",
        7: "stable",
    }
