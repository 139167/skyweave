"""0033: compare shared and frozen representations on two event-stream exams."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .order_recall import (
    EVENTS, PREFIX, TEST_GAP, TRAIN_GAP, WIDTH, OrderProbe, _carry, _pairs, _schedule,
)

METHODS = ("head_only", "fine_tune", "rehearsal")
PROTOCOL = "order_retention_v1"
EPOCHS = 80
LR = 0.03


class RetentionProbe(OrderProbe):
    """Keep the GRU and assignment readout of 0032. Add one transition readout."""

    def __init__(self):
        super().__init__("gru")
        self.change = nn.Linear(WIDTH, 2)

    def predict_both(self, events: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, _ = self.encoder(F.one_hot(events, len(EVENTS)).float())
        return self.readout(features), self.change(features)


def _training_data(prefix: torch.Tensor) -> torch.Tensor:
    # Append the same two alternative messages to both members of each pair.
    # Cycling all gaps gives both repeats and changes at every training delay.
    parts = []
    for gap in range(TRAIN_GAP + 1):
        events = _pairs(prefix[gap::(TRAIN_GAP + 1)], TRAIN_GAP + 1).repeat_interleave(2, 0)
        events[:, PREFIX + 1 + gap] = torch.tensor([1, 2]).repeat(len(events) // 2)
        parts.append(events)
    return torch.cat(parts)


def _change_labels(events: torch.Tensor) -> torch.Tensor:
    assigned = _carry(events)
    previous = F.pad(assigned[:, :-1], (1, 0))
    return (assigned != previous).long()


def _fit(base: RetentionProbe, events: torch.Tensor, method: str, epochs: int) -> RetentionProbe:
    if method not in METHODS:
        raise ValueError("Unknown retention method")
    model = copy.deepcopy(base).train()
    # Hold the old readout fixed in every branch. Only the shared GRU can forget.
    model.readout.requires_grad_(False)
    model.encoder.requires_grad_(method != "head_only")
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    assigned = _carry(events)
    change = _change_labels(events)
    messages = events != 0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        old, new = model.predict_both(events)
        loss = F.cross_entropy(new[messages], change[messages])
        if method == "rehearsal":
            loss = loss + F.cross_entropy(old.flatten(0, 1), assigned.flatten())
        loss.backward()
        optimizer.step()
    return model.eval()


def _baseline(seed: int, prefix: torch.Tensor, epochs: int) -> RetentionProbe:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RetentionProbe()
    events = _pairs(prefix, TRAIN_GAP)
    assigned = _carry(events)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(events).flatten(0, 1), assigned.flatten())
        loss.backward()
        optimizer.step()
    return model.eval()


@dataclass(frozen=True)
class Exams:
    original: torch.Tensor
    followup: torch.Tensor
    arrival: torch.Tensor
    schedule: torch.Tensor
    active: torch.Tensor


def _exams(prefix: torch.Tensor) -> Exams:
    # Test keys are fixed by construction. Neither _carry nor _change_labels is used.
    rows = []
    for gap in range(TEST_GAP + 1):
        pairs = _pairs(prefix, TEST_GAP + 1)
        for message in (1, 2):
            exam = pairs.clone()
            exam[:, PREFIX + 1 + gap] = message
            rows.append(exam)
    messages = torch.cat(rows)
    arrival = (torch.arange(TEST_GAP + 1) + PREFIX + 1).repeat_interleave(len(prefix) * 4)
    return Exams(_pairs(prefix, TEST_GAP), messages, arrival, *_schedule())


def _scores(correct: torch.Tensor) -> dict:
    # Rows correspond to silence lengths, neighboring columns form a pair.
    return {
        "accuracy": correct.float().mean(dim=1).tolist(),
        "both_correct": (correct[:, ::2] & correct[:, 1::2]).float().mean(dim=1).tolist(),
    }


@torch.no_grad()
def _grade(model: RetentionProbe, exam: Exams) -> dict:
    # Grade the unchanged 0032 test separately, with no follow-up in its input.
    assigned = model(exam.original).argmax(-1)[:, PREFIX:]
    old_key = exam.original[:, PREFIX:PREFIX + 1] == 1
    rows = torch.arange(len(exam.followup))
    _, new = model.predict_both(exam.followup)
    change = new[rows, exam.arrival].argmax(-1)
    new_key = exam.followup[:, PREFIX] != exam.followup[rows, exam.arrival]
    # Independent replay of the 0030 schedule. Only grade changes at effective events.
    state, transition = model.predict_both(exam.schedule)
    active = exam.active
    changes = active != F.pad(active[:, :-1], (1, 0))
    effective = exam.schedule != 0
    return {
        "assigned": _scores((assigned == old_key).T),
        "changed": _scores((change == new_key).view(TEST_GAP + 1, -1)),
        "schedule": {
            "assigned_error_ticks": torch.where(state.argmax(-1) != active)[1].tolist(),
            "changed_error_ticks": torch.where(effective & (transition.argmax(-1) != changes))[1].tolist(),
            "ticks": active.numel(), "effective_events": int(effective.sum()),
        },
    }


def _comparison(before: dict, after: dict) -> dict:
    """Signed differences in percentage points. Keep the entire curve for audit."""
    def curve(scores: dict, subject: str) -> np.ndarray:
        return np.asarray(scores[subject]["both_correct"])

    loss = 100 * (curve(before, "assigned") - curve(after, "assigned"))
    gain = 100 * (curve(after, "changed") - curve(before, "changed"))
    return {
        "old_loss_pp": loss.tolist(), "new_gain_pp": gain.tolist(),
        "mean_old_loss_pp": float(loss.mean()), "worst_old_loss_pp": float(loss.max()),
        "worst_gap": int(loss.argmax()) if loss.max() > 0 else None,
        "mean_new_gain_pp": float(gain.mean()),
        "min_new_pair_accuracy": float(curve(after, "changed").min()),
    }
