"""Learning a second readout must not silently change the old exam or the parent."""

import torch
import pytest

from skyweave.training.order_recall import PREFIX, TEST_GAP, TRAIN_GAP, _pairs, _prefixes
from skyweave.training.retention import (
    METHODS, _baseline, _change_labels, _comparison, _exams, _fit, _grade, _training_data,
)


def test_repeats_and_initial_hold():
    events = torch.tensor([[0, 2, 1, 0, 1, 2, 2, 1]])
    assert _change_labels(events).tolist() == [[0, 0, 1, 0, 0, 1, 0, 1]]


def test_unchanged_old_exam_and_balanced_followup_without_prefix_overlap():
    train, test = _prefixes(103300)
    exam = _exams(test)
    assert torch.equal(exam.original, _pairs(test, TEST_GAP))
    training = _training_data(train)
    assert len(training) == len(train) * 4
    assert not training.unfold(1, TRAIN_GAP + 1, 1).eq(0).all(-1).any()
    train_set = set(map(tuple, training[:, :PREFIX].tolist()))
    assert train_set.isdisjoint(map(tuple, exam.followup[:, :PREFIX].tolist()))
    assert len(exam.followup) == (TEST_GAP + 1) * 4 * len(test)
    first = exam.followup[:, PREFIX]
    second = exam.followup[torch.arange(len(first)), exam.arrival]
    assert torch.equal(first[::2], torch.ones_like(first[::2]))
    assert torch.equal(first[1::2], torch.full_like(first[1::2], 2))
    assert torch.equal(second[::2], second[1::2])
    assert torch.all((second == 1).view(TEST_GAP + 1, -1).sum(1) == len(test) * 2)
    assert torch.all(exam.followup[:, PREFIX+1:].count_nonzero(dim=1) == 1)


def test_parent_unchanged_and_readout_isolation():
    train, test = _prefixes(42)
    parent = _baseline(42, train[:12], epochs=2)
    original = {k: v.clone() for k, v in parent.state_dict().items()}
    exam = _exams(test[:8])
    for method in METHODS:
        child = _fit(parent, _training_data(train[:12]), method, epochs=2)
        for key, weight in parent.state_dict().items():
            assert torch.equal(weight, original[key])
            if key.startswith("readout.") or (method == "head_only" and key.startswith("encoder.")):
                assert torch.equal(child.state_dict()[key], weight)
        assert not torch.equal(child.change.weight, parent.change.weight)
        if method == "head_only":
            assert _grade(parent, exam)["assigned"] == _grade(child, exam)["assigned"]
        else:
            assert not torch.equal(parent.encoder.weight_ih_l0, child.encoder.weight_ih_l0)


def test_report_retains_signed_deltas_and_worst_gap():
    def score(old, new):
        return {"assigned": {"both_correct": old}, "changed": {"both_correct": new}}

    delta = _comparison(score([1, 0.5], [0.25, 0]), score([0.75, 1], [1, 0.5]))
    assert delta["old_loss_pp"] == [25, -50]
    assert delta["mean_old_loss_pp"] == pytest.approx(-12.5)
    assert delta["worst_gap"] == 0 and delta["worst_old_loss_pp"] == 25
    assert delta["new_gain_pp"] == [75, 50]
