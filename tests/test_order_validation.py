"""0030: compare the same decision intervals from the issuer and receiver."""

import json

import pytest

from skyweave.cli import main
from skyweave.evaluation.orders import validate_orders


def test_order_report_is_reproducible_and_continuous(tmp_path):
    path = tmp_path / "reports" / "orders.json"
    assert main(["validate-orders", "--output", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report == validate_orders("kinematic")
    flights = report["trials"]["kinematic"]
    delayed = flights["delayed"]
    assert delayed["summary"]["changes"] == [[1, 0], [2, 3], [4, 5], [6, 8]]
    assert delayed["summary"]["outcomes"] == dict(
        applied=3, cancelled=1, duplicate=1, stale=1, superseded=1
    )
    assert flights["immediate"]["summary"]["changes"] == [
        [1, 0], [2, 2.5], [3, 4], [4, 4.5], [6, 7.5]
    ]
    steps = delayed["steps"]
    assert len(steps) == 24 and steps == flights["clean"]["steps"]
    for previous, current in zip(steps, steps[1:]):
        assert previous["after"] == current["before"]
        assert current["time_s"] == previous["time_s"] + 0.5
    for e in delayed["events"]:
        assert e["issued_s"] <= e["received_s"] <= e["processed_s"]
        assert 0 <= e["wait_for_tick_s"] < 0.5
    assert steps[10]["holding"]
    for step in steps[10:16]:
        assert step["target"] == steps[10]["target"]
        assert step["applied_s"] == 5
        for k in ("heading_rad", "altitude_m", "speed_mps"):
            assert step["target"][k] == steps[10]["before"][k]


def test_order_scores_exclude_unassigned_intervals_from_both_views():
    flights = validate_orders("kinematic")["trials"]["kinematic"]
    delayed = flights["delayed"]
    summary = delayed["summary"]
    assert summary["version_mismatch_steps"] == 4
    scored = [row for row in delayed["steps"] if row["issuer_error"] is not None]
    assert summary["issuer_scored_steps"] == len(scored) == 18
    assert [row["time_s"] for row in scored] == [i / 2 for i in range(24) if not 9 <= i < 15]
    assert scored[5]["tracking_error"]["heading_deg"] == pytest.approx(0)
    assert scored[5]["issuer_error"]["heading_deg"] == pytest.approx(-45)
    for metric, source in (("issuer_mae", "issuer_error"), ("matched_tracking_mae", "tracking_error")):
        for key, result in summary[metric].items():
            assert result == pytest.approx(sum(abs(row[source][key]) for row in scored) / len(scored))
    baseline = flights["immediate"]["summary"]
    assert baseline["matched_tracking_mae"] == baseline["issuer_mae"]
    assert summary["matched_tracking_mae"]["heading_deg"] < baseline["issuer_mae"]["heading_deg"]
    assert summary["issuer_mae"]["heading_deg"] > baseline["issuer_mae"]["heading_deg"]


def test_order_schedule_is_backend_independent():
    pytest.importorskip("jsbsim")
    report = validate_orders("both")
    for group in ("delayed", "immediate"):
        fast, six_dof = (report["trials"][name][group] for name in ("kinematic", "jsbsim"))
        assert fast["events"] == six_dof["events"]
        assert fast["summary"]["changes"] == six_dof["summary"]["changes"]
        assert fast["steps"][-1]["after"] != six_dof["steps"][-1]["after"]
