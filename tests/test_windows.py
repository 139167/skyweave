"""Episode boundaries, fixed paired denominators and archive replay for 0036."""

import json
from itertools import product

import pytest
import torch

from skyweave.cli import main
from skyweave.evaluation import retention, windows


def test_pair_alignment_and_no_counting_padding():
    events, arrivals = windows._exam()
    assert arrivals.tolist() == [143, 143, 158, 158]
    assert events.shape == (512, 671)
    assert windows.WINDOWS == (24, 96, 105, 128, 256, 512)
    for block, (spacing, side) in zip(events.view(4, 128, -1), product([0, 3], [0, 1])):
        for row, history in zip(block.tolist(), product([1, 2], repeat=7)):
            prefix = [0] * (9 if side else 137) + [history[0]]
            for event in history[1:6]:
                prefix.extend([0] * spacing + [event])
            prefix.extend([0] * (128 if side else 0) + [history[-1]])
            assert row == prefix + [0] * (len(row) - len(prefix))

    def scripted(rows):
        from skyweave.training.order_recall import _carry
        state = _carry(rows)
        state[:256, 656:] ^= 1
        state[4, 143 + 512] ^= 1
        state[128 + 5, 143] ^= 1
        state[384 + 7, 158 + 96] ^= 1
        return torch.nn.functional.one_hot(state, 2)

    wrong = windows._errors(scripted, events, arrivals)
    assert wrong.nonzero().tolist() == [[0, 4, 512], [1, 5, 0], [1, 135, 96]]


def test_right_censoring_relapse_and_paired_exclusions():
    wrong = torch.zeros(2, 5, 513, dtype=torch.bool)
    wrong[0, 0, :2] = wrong[1, 0, 105:] = True
    wrong[:, 1, 0] = True
    wrong[0, 2, 96:99] = True
    wrong[0, 2, 512] = True
    wrong[1, 3:, 105] = True
    scores = windows._score(wrong)
    assert scores["intervals"]["left"] == [[[0, 1]], [[0, 0]], [[96, 98], [512, 512]], [], []]
    assert scores["left_immediate"] == scores["excluded"] == 2
    assert scores["right_immediate"] == 1
    assert scores["duration"]["left"] == {
        "wrong_ticks": 4, "longest": 3, "episodes": 2, "recoveries": 1,
        "relapses": 1, "censored": 1,
    }
    assert scores["duration"]["right"]["recoveries"] == 2
    assert scores["reversal"] and scores["windows"]["96"]["net"] == -1
    assert scores["windows"]["105"] == {
        "left": 1, "right": 2, "net": 1, "both": 0, "neither": 0, "left_only": 1,
        "right_only": 2, "left_at_tick": 0, "right_at_tick": 2,
    }
    combined = windows._aggregate([scores, windows._score(wrong.flip(0))])
    assert not combined["reversal"] and combined["seeds_with_reversal"] == 1
    assert combined["duration"]["left"]["longest"] == 3
    assert combined["duration"]["left"]["wrong_ticks"] == 6


@pytest.mark.parametrize("immediate", [True, False])
def test_zero_events_or_no_eligible_pairs(immediate):
    wrong = torch.zeros(2, 3, 513, dtype=torch.bool)
    wrong[0, :, 0] = immediate
    scores = windows._score(wrong)
    assert not scores["reversal"]
    assert scores["windows"]["512"]["neither"] == (0 if immediate else 3)
    assert not any(scores["duration"]["left"].values())


def test_frozen_windows_cli_and_tamper_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "EPOCHS", 1)
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(retention.train_archive(tmp_path, 123, 1)))
    for name in ("_fit", "_baseline"):
        monkeypatch.setattr(retention, name, lambda *a: pytest.fail("Unexpected training"))
    args = ["audit-windows", str(path)]
    assert main(args) == 0
    assert main([*args, "--check"]) == 0
    output = tmp_path / "windows.json"
    report = json.loads(output.read_bytes())
    stages = report["trials"][0]["stages"]
    assert stages["head_only"]["intervals"] == stages["before"]["intervals"]
    assert len(report["pair_keys"]) == 256
    report["summary"]["before"]["windows"]["96"]["net"] = 999
    output.write_text(json.dumps(report))
    for flags in ([], ["--check"], ["--output", str(path)]):
        with pytest.raises(SystemExit):
            main([*args, *flags])
    assert report == json.loads(output.read_bytes())
