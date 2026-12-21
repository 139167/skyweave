"""Paired task-state probes must be causal and isolated from the test labels."""

import json

import pytest
import torch

from skyweave.cli import main
from skyweave.training.order_recall import (
    PREFIX, TEST_GAP, TRAIN_GAP, WINDOW, OrderProbe, _carry, _pairs, _prefixes, _schedule,
    probe_orders, run_probe,
)


def test_train_and_test_have_no_common_prefix_or_long_training_gap():
    train, test = _prefixes(103200)
    all_rows = torch.cat([train, test])
    assert len(all_rows.unique(dim=0)) == len(all_rows)
    events = _pairs(train, TRAIN_GAP)
    assert events.unfold(1, TRAIN_GAP + 1, 1).bool().any(dim=2).all()
    pairs = _pairs(test, TEST_GAP)
    assert torch.equal(pairs[::2, :PREFIX], pairs[1::2, :PREFIX])
    assert torch.all(pairs[::2, PREFIX] == 1) and torch.all(pairs[1::2, PREFIX] == 2)
    assert not pairs[:, PREFIX+1:].any()
    assert torch.all(_carry(pairs)[::2, PREFIX:] == 1)
    assert not _carry(pairs)[1::2, PREFIX:].any()


@pytest.mark.parametrize("kind", ["current", "window", "gru"])
def test_future_symbols_do_not_change_past_predictions(kind):
    with torch.random.fork_rng(devices=[]):
        model = OrderProbe(kind)
    a = torch.tensor([[0, 1, 0, 2, 0]])
    b = a.clone()
    b[:, -2:] = 1
    with torch.no_grad():
        torch.testing.assert_close(model(a)[:, :3], model(b)[:, :3])
        torch.testing.assert_close(model(a)[:, :3], model(a[:, :3]))


def test_schedule_and_rule_agree_even_with_ignored_messages():
    events, expected = _schedule()
    assert events.nonzero()[:, 1].tolist() == [0, 6, 10, 16]
    assert torch.equal(_carry(events), expected)


def test_training_keeps_global_rng_and_paired_information_limits():
    state = torch.get_rng_state()
    trial = run_probe(123, epochs=2)
    assert torch.equal(state, torch.get_rng_state())
    assert trial == run_probe(123, epochs=2)
    for kind, gap in (("current", 1), ("window", WINDOW), ("gru_reset", 1)):
        result = trial["scores"][kind]
        assert set(result["accuracy"][gap:]) == {0.5}
        assert set(result["both_correct"][gap:]) == {0.0}
    with pytest.raises(ValueError):
        probe_orders(0, 0)


def test_order_probe_cli(tmp_path):
    path = tmp_path / "probe.json"
    assert main(["probe-orders", "--runs", "1", "--output", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report["scores"]["rule"]["schedule_correct"] == [24]
    assert report["scores"]["gru"]["last_gap_both_correct"][0] > 0.9
    assert report["scores"]["gru_reset"]["last_gap_both_correct"] == [0]
