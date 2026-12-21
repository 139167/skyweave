"""Independent seed replication and frozen threshold checks for 0038."""

import json

import pytest
import torch

from skyweave.cli import main
from skyweave.evaluation import retention, transfer


def _block(scores):
    return {
        "logits": [[[0, a], [0, b]] for a, b in scores],
        "original": [[a > 0, b > 0] for a, b in scores],
        "summary": {"nearest": 256, "threshold": 256},
    }


def test_freeze_opposite_fold_and_require_every_exam():
    odd = torch.tensor([False, True])
    ticks = {str(t): _block([(7, 6), (3, 2)]) for t in (105, 128, 256, 512)}
    ticks["96"] = _block([(3, 1), (7, 5)])
    result = transfer._transfer(ticks, odd)
    assert result == {"held_out_midpoints": [6, 2], "single_class": 1, "passed_transfer": True}
    assert "fixed" not in ticks["96"]
    assert ticks["512"]["fixed"] == [[True, False], [True, False]]
    ticks["128"] = _block([(6, 5), (3, 2)])  # Tie on applied, only at one intermediate exam.
    assert not transfer._transfer(ticks, odd)["passed_transfer"]
    assert ticks["128"]["summary"]["fixed"] == 1
    assert ticks["512"]["summary"]["fixed"] == 2
    ticks["96"] = _block([(103, 101), (7, 5)])
    assert transfer._transfer(ticks, odd)["held_out_midpoints"] == [6, 102]
    assert ticks["512"]["fixed"] == [[True, False], [False, False]]


def test_pair_agreement_is_not_single_class_and_empty_groups_are_unassessed():
    ticks = {str(t): _block([(1, 1), (-1, -1)]) for t in (96, 105, 128, 256, 512)}
    result = transfer._transfer(ticks, torch.tensor([False, True]))
    assert result["single_class"] is None
    outcome = transfer._outcome([result])
    assert outcome["target_count"] == 0
    assert outcome["nearest_passes"] is outcome["transfer_passes"] is None
    ticks["512"] = _block([(-1, -1), (-1, -1)])
    ticks["512"]["summary"]["threshold"] = 255
    trial = {"seed": 1, "ticks": ticks, **transfer._transfer(ticks, torch.tensor([False, True]))}
    outcome = transfer._outcome([trial])
    assert outcome["all_absent"] == [1] and outcome["nearest_passes"] == 1
    assert outcome["transfer_passes"] == 0 and outcome["transfer_among_calibrated"] is None
    ticks["512"]["summary"]["threshold"] = 256
    assert transfer._outcome([trial])["transfer_among_calibrated"] == 0


def test_transfer_cli_rejects_wrong_cohort_and_checks_frozen_report(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "EPOCHS", 1)
    path = tmp_path / "retention.json"
    path.write_text(json.dumps(retention.train_archive(tmp_path, 123, 1)))
    args = ["audit-transfer", str(path)]
    with pytest.raises(SystemExit):
        main(args)
    monkeypatch.setattr(transfer, "SEEDS", (123,))
    assert main(args) == main([*args, "--check"]) == 0
    output = tmp_path / "transfer.json"
    report = json.loads(output.read_text())
    assert report["fit_tick"] == 96 and report["exam_ticks"] == [105, 128, 256, 512]
    report["trials"][0]["held_out_midpoints"][0] += 1
    output.write_text(json.dumps(report))
    for flags in ([], ["--check"], ["--output", str(path)]):
        with pytest.raises(SystemExit):
            main([*args, *flags])
    assert report == json.loads(output.read_text())
