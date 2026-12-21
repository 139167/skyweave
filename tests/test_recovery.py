"""Independent checks on the frozen 0034 exam, timing and archive replay."""

import json
from itertools import product

import pytest
import torch

from skyweave.cli import main
from skyweave.evaluation import recovery, retention
from skyweave.training.order_recall import _prefixes, _schedule


def test_streams_are_distinct_balanced_and_outside_prior_exams():
    exam = recovery._exam()
    assert exam.events.shape == (2048, 287)
    assert len(exam.events.unique(dim=0)) == 2048
    assert not exam.events[:, :9].any()
    for seed in (*range(103300, 103303), *range(104300, 104310)):
        for prefix in _prefixes(seed):
            assert prefix.any(1).all()
    assert _schedule()[0][0, 0] != 0
    assert set(exam.groups) == set(product(
        (0, 1, 6, 7, 24, 25, 64, 128), ("start", "cancel", "stay_assigned", "stay_holding")
    ))
    for (gap, case), section in exam.groups.items():
        events = exam.events[section]
        assert len(events) == 64
        assert torch.all(events.count_nonzero(1) == 7)
        rows, ticks = events.nonzero(as_tuple=True)
        ticks = ticks.view(-1, 7)
        assert torch.all(ticks[:, 0] == 9)
        spacing = ticks[:, :6].diff() - 1
        assert (spacing == 0).all(1).sum() == (spacing == 3).all(1).sum() == 32
        assert torch.all(ticks[:, 6] - ticks[:, 5] == gap + 1)
        assert torch.equal(ticks[:, 6], exam.arrival[section])
        history = events[rows, ticks.flatten()].view(-1, 7)
        assert torch.all(history[:, 5] == (1 if case in ("cancel", "stay_assigned") else 2))
        assert torch.all(history[:, 6] == (1 if case in ("start", "stay_assigned") else 2))


@torch.no_grad()
def test_gru_receipt_predictions_do_not_depend_on_future_inputs():
    exam = recovery._exam()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(103400)
        model = retention.RetentionProbe().eval()
        sample = exam.events[::32]
        receipt = exam.arrival[::32]
        full = model.predict_both(sample)
        for tick in receipt.unique():
            at_tick = receipt == tick
            truncated = model.predict_both(sample[at_tick, :tick + 1])
            for complete, partial in zip(full, truncated):
                torch.testing.assert_close(complete[at_tick, tick], partial[:, -1])


def test_recovery_requires_staying_correct_through_final_tick():
    wrong = torch.tensor([
        [1, 0, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1],
        [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0],
    ], dtype=torch.bool)
    counts = recovery._counts(wrong[:, 1], wrong, wrong[:, 2])
    assert counts == {
        "questions": 6, "prior_errors": 1, "assigned_errors": 3, "changed_errors": 2,
        "later_errors": 4, "delayed_errors": 2, "final_errors": 2, "unrecovered": 1,
        "max_recovery_steps": 3, "recovery_histogram": {"1": 1, "3": 1},
        "errors_by_tick": {"0": 3, "1": 1, "2": 2, "3": 2},
    }
    for empty in (wrong[2:3], wrong[5:], wrong[:0]):
        result = recovery._counts(empty[:, 0], empty, empty[:, 0])
        assert result["max_recovery_steps"] is None and result["recovery_histogram"] == {}


def test_score_uses_only_the_requested_ticks_and_handles_tied_worst():
    class Rule:
        def predict_both(self, events):
            from skyweave.training.retention import _carry, _change_labels

            state, change = _carry(events), _change_labels(events)
            # Corrupt earlier messages, silence on the new task and right padding.
            state[:, :14] ^= 1
            state[0, 144:] ^= 1
            change[events == 0] ^= 1
            change[:, 9] ^= 1
            return tuple(torch.nn.functional.one_hot(t, 2) for t in (state, change))

    scores = recovery._score(Rule(), recovery._exam())
    totals = scores["totals"]
    assert totals.pop("questions") == 2048 and not any(totals.values())
    trials = []
    for seed, count in enumerate([0, 3, 3]):
        row = {**totals, "questions": 6, "assigned_errors": count}
        stages = {m: {"totals": row} for m in ("before", *retention.METHODS)}
        trials.append({"seed": seed, "stages": stages})
    summary = recovery._summary(trials)["before"]
    assert summary["assigned_errors"] == {
        "seeds_with_errors": 2, "mean_rate": 1 / 3, "worst_rate": 0.5, "worst_seeds": [1, 2],
    }
    assert summary["final_errors"]["worst_seeds"] == []


def test_regrade_without_fitting_or_overwriting(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "EPOCHS", 1)
    path = tmp_path / "retention.json"
    path.write_text(json.dumps(retention.train_archive(tmp_path, 103300, 1)))
    source = path.read_bytes()
    for name in ("_baseline", "_fit"):
        monkeypatch.setattr(retention, name, lambda *args: pytest.fail("Unexpected training"))
    args = ["audit-recovery", str(path)]
    for target in (path, next(tmp_path.glob("*.npz"))):
        with pytest.raises(SystemExit):
            main([*args, "--output", str(target)])
    original = torch.get_rng_state()
    assert main(args) == 0
    output = tmp_path / "recovery.json"
    report = json.loads(output.read_bytes())
    assert report["archive_sha256"] == retention._digest(source)
    assert report["questions_per_stage"] == 2048
    assert main([*args, "--check"]) == 0
    assert torch.equal(original, torch.get_rng_state())
    report["trials"][0]["stages"]["before"]["groups"][0]["prior_errors"] = -1
    output.write_text(json.dumps(report))
    for flags in ([], ["--check"]):
        with pytest.raises(SystemExit) as exc:
            main([*args, *flags])
        assert exc.value.code == 2
    assert json.loads(output.read_bytes()) == report and path.read_bytes() == source
