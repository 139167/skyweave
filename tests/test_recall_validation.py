"""Check the recall protocol against a direct search of the recorded sample prefix."""

import json
import math

import pytest

from skyweave.cli import main
from skyweave.evaluation.recall import validate_recall


def test_recall_report_matches_independent_prefix_search(tmp_path):
    path = tmp_path / "recall.json"
    assert main(["validate-recall", "--output", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report == validate_recall("kinematic")
    trial = report["trials"]["kinematic"]
    assert len(trial["scenarios"]) == 111
    orders = trial["orders"]
    changes = [row["time_s"] for row in orders if row["time_s"] == row["applied_s"]]
    assert changes == [0, 3, 5, 8]
    for case in trial["scenarios"]:
        rows = case["steps"]
        for i, (row, decision) in enumerate(zip(rows, orders, strict=True)):
            assert row["order_version"] == decision["version"]
            assert row["time_s"] == decision["time_s"]
            assert row["change"] == (row["time_s"] in changes[1:])
            visible = [r for r in rows[:i+1] if r["relative_bearing_rad"] is not None]
            if not visible:
                assert row["recalled_sample_s"] == {} and row["last_seen_age_s"] is None
                continue
            last = visible[-1]
            t = last["time_s"]
            age = row["time_s"] - t
            assert row["last_seen_age_s"] == age
            answers = {"current_only": t} if age == 0 else {}
            for window in report["windows_s"]:
                if age <= window:
                    answers[f"keep_{window}s"] = t
                    if t >= decision["applied_s"]:
                        answers[f"clear_{window}s"] = t
            assert row["recalled_sample_s"] == answers


@pytest.mark.parametrize("backend", ["kinematic", "jsbsim"])
def test_order_recall_coverage_is_independent_of_measurement_noise(backend):
    if backend == "jsbsim":
        pytest.importorskip("jsbsim")
    first, second = (validate_recall(backend, seed) for seed in (300, 800))
    summary = first["backends"][backend]
    assert summary == second["backends"][backend]
    assert first["trials"][backend]["orders"] == second["trials"][backend]["orders"]
    assert summary["frames"] == summary["visible"] + summary["never_seen"] + summary["gaps"]["frames"]
    gaps = summary["gaps"]
    assert 0 == gaps["current_only"] < gaps["clear_4s"] < gaps["keep_4s"] < gaps["frames"]
    assert set(summary["changes_by_version"]) == {"2", "4", "6"}
    for group in summary["changes_by_version"].values():
        assert group["frames"] >= group["keep_4s"] > group["clear_4s"] == 0
    seen = False
    for a, b in zip(first["trials"][backend]["scenarios"], second["trials"][backend]["scenarios"], strict=True):
        for left, right in zip(a["steps"], b["steps"], strict=True):
            if left["relative_bearing_rad"] is not None:
                assert math.isfinite(right["relative_bearing_rad"])
                seen |= left["relative_bearing_rad"] != right["relative_bearing_rad"]
            else:
                assert right["relative_bearing_rad"] is None
    assert seen


def test_recall_cli_rejects_bad_seed(tmp_path):
    path = tmp_path / "bad.json"
    with pytest.raises(SystemExit) as error:
        main(["validate-recall", "--seed", "-1", "--output", str(path)])
    assert error.value.code == 2 and not path.exists()
