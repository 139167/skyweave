"""Independent timing keys, paired denominators and frozen archive replay for 0035."""

import json
from itertools import product

import pytest
import torch

from skyweave.cli import main
from skyweave.evaluation import recovery, retention, timing


def test_timing_grid_and_equal_length_controls():
    events, arrival = timing._exam()
    assert len(events.unique(dim=0)) == len(events) == 1024
    assert timing.HISTORIES == tuple(product([1, 2], repeat=7))
    blocks = events.view(8, 128, -1)
    old = {tuple(row) for row in recovery._exam().events.tolist()}
    for setting, block, tick in zip(timing.SETTINGS, blocks, arrival.tolist(), strict=True):
        lead, spacing, gap = setting
        for messages, row in zip(timing.HISTORIES, block.tolist(), strict=True):
            expected = [0] * lead
            for m in messages[:6]:
                if len(expected) > lead:
                    expected.extend([0] * spacing)
                expected.append(m)
            expected.extend([0] * gap)
            assert len(expected) == tick
            assert row == expected + [messages[-1]] + [0] * (len(row) - tick - 1)
            assert len(row) >= tick + 129
            assert (tuple(row) in old) == (lead == 9)
    times = dict(zip(timing.SETTINGS, arrival.tolist()))
    for name, pairs in timing.CONTRASTS.items():
        assert len(pairs) == 2
        for a, b in pairs:
            if name.startswith("move"):
                assert times[a] == times[b]
            else:
                assert sum(x != y for x, y in zip(a, b)) == 1
                assert times[b] - times[a] == (128 if name in {"insert_gap", "lead_128"} else 15)


def test_first_error_distinguishes_zero_censoring_and_window_edges():
    class Script:
        def __call__(self, events):
            from skyweave.training.order_recall import _carry
            predictions = _carry(events)
            for block, tick in zip(predictions.view(8, 128, -1), arrival.tolist()):
                block[0, tick] ^= 1
                block[1, [tick + 1, tick + 127]] ^= 1
                block[2, tick + 128] ^= 1
                block[3:, tick + 129:] ^= 1
                block[:, tick - 1] ^= 1
            return torch.nn.functional.one_hot(predictions, 2)

    events, arrival = timing._exam()
    first = timing._first_errors(Script(), events, arrival)
    assert all(row == [0, 1, 128] + [None] * 125 for row in first.values())
    for counts in timing._score(first)["contrasts"].values():
        assert counts["pairs"] == 256 and counts["excluded"] == 2
        assert counts["both"] == counts["same"] == 4 and counts["net"] == 0


def test_paired_direction_and_seed_summary():
    left = [0, 0, 5, 3, None, None, None, 2, 4, 9]
    right = [0, None, 0, None, 8, 128, None, 5, 4, 7]
    assert timing._paired(left, right) == {
        "pairs": 10, "left_immediate": 2, "right_immediate": 2, "excluded": 3,
        "left_only": 1, "right_only": 2, "neither": 1, "both": 3,
        "earlier": 1, "later": 1, "same": 1, "net": 1,
    }
    with pytest.raises(ValueError):
        timing._paired(left[:-1], right)
    trials = []
    for gap, short in [(1, None), (None, 1), (None, None)]:
        first = {s: [gap if s[2] else short] * 128 for s in timing.SETTINGS}
        trials.append({"stages": dict.fromkeys(("before", *retention.METHODS), timing._score(first))})
    row = timing._summary(trials)["rehearsal"]["move_gap"]
    assert row["net"] == 0 and row["left_only"] == row["right_only"] == 256
    assert row["positive"] == row["negative"] == row["zero"] == 1


def test_timing_cli_regrades_and_protects_records(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "EPOCHS", 1)
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(retention.train_archive(tmp_path, 42, 1)))
    for name in ("_fit", "_baseline"):
        monkeypatch.setattr(retention, name, lambda *a: pytest.fail("Unexpected fit"))
    args = ["audit-timing", str(path)]
    assert main(args) == 0
    output = tmp_path / "timing.json"
    report = json.loads(output.read_bytes())
    assert report["archive_sha256"] == retention._digest(path.read_bytes())
    assert main([*args, "--check"]) == 0
    stages = report["trials"][0]["stages"]
    assert stages["before"]["first_errors"] == stages["head_only"]["first_errors"]
    stages["before"]["first_errors"][0][0] = -1
    output.write_text(json.dumps(report))
    for flags in ([], ["--check"], ["--output", str(path)]):
        with pytest.raises(SystemExit):
            main([*args, *flags])
    assert json.loads(output.read_bytes()) == report
