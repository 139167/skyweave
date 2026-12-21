"""Paired assignment decisions, grouped readouts and frozen replay for 0037."""

import json
from itertools import product

import pytest
import torch

from skyweave.cli import main
from skyweave.evaluation import readout, retention, windows


def test_exam_keys_keep_all_timings_of_a_history_together():
    events, arrivals = windows._exam()
    assert readout.TICKS == (0, 24, 96, 105, 128, 256, 512)
    assert len(set(readout.KEYS)) == len(readout.KEYS) == 256
    groups = {0: set(), 1: set()}
    for i, (spacing, side, history) in enumerate(readout.KEYS):
        pair = events[2 * i:2 * i + 2]
        tick = int(arrivals[i // 64])
        assert pair[:, tick].tolist() == [1, 2]
        assert (pair[0] != pair[1]).nonzero().flatten().tolist() == [tick]
        assert pair[0, :tick][pair[0, :tick] != 0].tolist() == list(map(int, history))
        assert tick == 143 + 5 * spacing
        assert int(pair[0].nonzero()[0]) == (137 if side == "left" else 9)
        groups[history.count("2") % 2].add(history)
    assert len(groups[0]) == len(groups[1]) == 32
    assert not groups[0] & groups[1]


def test_grouped_predictions_ignore_other_test_pairs_and_handle_ties():
    odd = torch.tensor([False, False, True, True])
    states = torch.tensor([[3., 1.], [2., 2.], [5., 1.], [5., 1.]])
    scores = states - 6
    threshold, nearest = readout._held_out(states[..., None], scores, odd)
    # Held-out 3 equals the training midpoint. Fitting on all rows would say applied.
    assert threshold.tolist() == nearest.tolist() == [
        [False, False], [False, False], [True, False], [True, False],
    ]
    states[1] -= 100
    new = readout._held_out(states[..., None], states - 6, odd)
    assert all(torch.equal(pred[0], threshold[0]) for pred in new)


def test_equal_states_scores_and_decisions_are_separate():
    states = torch.tensor([[[1., 0.], [1., 0.]], [[2., 1.], [2., 0.]],
                           [[3., 1.], [2., 1.]], [[-1., 0.], [-2., 0.]]])
    logits = torch.zeros_like(states)
    logits[..., 1] = states[..., 0] - 2
    result = readout._measure(states, logits, torch.tensor([False, True, True, False]))
    summary = result["summary"]
    assert summary["equal_states"] == 1 and summary["equal_scores"] == 2
    assert summary["same_decision"] == 3 and summary["original"] == 1
    assert summary["higher_applied"] == 2 and summary["max_distance"] == 1
    assert result["original"][2] == [True, False]
    states[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        readout._measure(states, logits, torch.tensor([False, True, True, False]))


def test_readout_cli_no_refit_and_no_padding(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "EPOCHS", 1)
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(retention.train_archive(tmp_path, 123, 1)))
    for name in ("_fit", "_baseline"):
        monkeypatch.setattr(retention, name, lambda *a: pytest.fail("Unexpected training"))
    args = ["audit-readout", str(path)]
    assert main(args) == main([*args, "--check"]) == 0
    output = tmp_path / "readout.json"
    report = json.loads(output.read_bytes())
    trial = report["trials"][0]
    model = retention._load(tmp_path, trial["weights_sha256"])
    events, arrivals = windows._exam()
    for idx, tick in product([0, 65, 131, 255], [0, 512]):
        end = int(arrivals[idx // 64]) + tick + 1
        with torch.no_grad():
            expected = model(events[2 * idx:2 * idx + 2, :end])[:, -1]
        torch.testing.assert_close(torch.tensor(trial["ticks"][str(tick)]["logits"][idx]), expected)
    trial["ticks"]["512"]["states"][0][0][0] += 0.1
    output.write_text(json.dumps(report))
    for flags in ([], ["--check"], ["--output", str(path)]):
        with pytest.raises(SystemExit):
            main([*args, *flags])
    assert report == json.loads(output.read_bytes())
