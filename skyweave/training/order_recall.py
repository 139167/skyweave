"""0032: supervised probes for remembering effective order events, without flight control."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..evaluation.orders import DELAYED, order_flight

EVENTS = ("quiet", "applied", "cancelled")
PREFIX = 8
TRAIN_GAP = 6
TEST_GAP = 24
TRAIN_PAIRS = 256
TEST_PAIRS = 128
WINDOW = 4
WIDTH = 16


def _prefixes(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition the finite prefix space without replacement, before making pairs."""
    ids = np.arange(3**PREFIX)
    digits = ids[:, None] // (3 ** np.arange(PREFIX)) % 3
    # Exclude seven quiet ticks in the prefix too, so test gaps > 6 are unseen.
    windows = np.lib.stride_tricks.sliding_window_view(digits, TRAIN_GAP + 1, axis=1)
    allowed = ids[windows.any(axis=2).all(axis=1)]
    chosen = np.random.default_rng(seed).choice(allowed, TRAIN_PAIRS + TEST_PAIRS, replace=False)
    digits = digits[chosen]
    return torch.from_numpy(digits[:TRAIN_PAIRS]), torch.from_numpy(digits[TRAIN_PAIRS:])


def _pairs(prefix: torch.Tensor, gap: int) -> torch.Tensor:
    # Neighbors differ only in one effective event. Both suffixes contain silence.
    rows = torch.zeros((2 * len(prefix), PREFIX + 1 + gap), dtype=torch.long)
    rows[:, :PREFIX] = prefix.repeat_interleave(2, dim=0)
    rows[::2, PREFIX] = 1
    rows[1::2, PREFIX] = 2
    return rows


def _carry(events: torch.Tensor) -> torch.Tensor:
    """Hold until the first assignment, then carry the last effective instruction."""
    labels = torch.zeros_like(events)
    state = torch.zeros_like(events[:, 0])
    for i, event in enumerate(events.unbind(dim=1)):
        state = torch.where(event == 0, state, (event == 1).long())
        labels[:, i] = state
    return labels


class OrderProbe(nn.Module):
    """Predict holding (0) vs assigned (1) after each symbol of a causal stream."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.encoder = nn.GRU(len(EVENTS), WIDTH, batch_first=True)
        elif kind in ("current", "window"):
            self.window = WINDOW if kind == "window" else 1
            self.encoder = nn.Sequential(nn.Linear(self.window * len(EVENTS), WIDTH), nn.Tanh())
        else:
            raise ValueError(f"Unknown probe: {kind}")
        self.readout = nn.Linear(WIDTH, 2)

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(events, len(EVENTS)).float()
        if self.kind == "gru":
            encoded, _ = self.encoder(x)
        else:
            padded = F.pad(x, (0, 0, self.window - 1, 0))
            encoded = self.encoder(padded.unfold(1, self.window, 1).flatten(2))
        return self.readout(encoded)


def _schedule() -> tuple[torch.Tensor, torch.Tensor]:
    events, labels = [], []
    for decision, _, _ in order_flight("kinematic", DELAYED):
        effective = [r.outcome for r in decision.receipts if r.outcome in EVENTS]
        events.append(EVENTS.index(effective[0]) if effective else 0)
        labels.append(int(not decision.holding))
    return torch.tensor([events]), torch.tensor([labels])


def _scores(predictions: torch.Tensor, labels: torch.Tensor) -> dict:
    correct = predictions == labels
    return {
        "accuracy": correct.float().mean(dim=0).tolist(),
        "both_correct": (correct[::2] & correct[1::2]).float().mean(dim=0).tolist(),
    }


def run_probe(seed: int, *, epochs: int = 80) -> dict:
    if not 0 <= seed < 2**63 or epochs < 1:
        raise ValueError("Expected seed in [0, 2**63) and positive epochs")
    train_prefix, test_prefix = _prefixes(seed)
    train = _pairs(train_prefix, TRAIN_GAP)
    test = _pairs(test_prefix, TEST_GAP)
    labels = _carry(train)
    # Independent test key: the branch, not the reference rule, defines the label.
    expected = (test[:, PREFIX:PREFIX+1] == 1).long().expand(-1, TEST_GAP + 1)
    schedule, active = _schedule()

    @torch.no_grad()
    def evaluate(predict: Callable[[torch.Tensor], torch.Tensor]) -> dict:
        prediction = predict(test)[:, PREFIX:]
        schedule_prediction = predict(schedule)
        return {
            **_scores(prediction, expected),
            "schedule_correct": int((schedule_prediction == active).sum()),
            "schedule_prediction": schedule_prediction[0].tolist(),
        }

    scores = {"rule": evaluate(_carry)}
    for kind in ("current", "window", "gru"):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = OrderProbe(kind)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train)
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            loss.backward()
            optimizer.step()
        model.eval()
        scores[kind] = evaluate(lambda x: model(x).argmax(-1))
        if kind == "gru":
            # The very same trained weights, with a fresh initial state at each tick.
            scores["gru_reset"] = evaluate(
                lambda x: model(x.reshape(-1, 1)).argmax(-1).reshape_as(x)
            )
    return {
        "protocol": "order_state_probe_v1", "seed": seed, "epochs": epochs,
        "events": list(EVENTS), "prefix": PREFIX, "window": WINDOW, "width": WIDTH,
        "train_pairs": TRAIN_PAIRS, "test_pairs": TEST_PAIRS,
        "train_max_gap": TRAIN_GAP, "test_max_gap": TEST_GAP,
        "torch": str(torch.__version__), "numpy": np.__version__,
        "schedule": {"events": schedule[0].tolist(), "assigned": active[0].tolist()},
        "scores": scores,
    }


def probe_orders(seed: int, runs: int) -> dict:
    if runs < 1 or seed < 0 or seed + runs > 2**63:
        raise ValueError("Expected positive runs and seeds in [0, 2**63)")
    trials = [run_probe(seed + i) for i in range(runs)]
    return {
        "protocol": trials[0]["protocol"], "seed": seed, "runs": runs,
        "test_max_gap": TEST_GAP, "schedule_steps": len(trials[0]["schedule"]["events"]),
        "scores": {
            kind: {
                "last_gap_accuracy": [t["scores"][kind]["accuracy"][-1] for t in trials],
                "last_gap_both_correct": [t["scores"][kind]["both_correct"][-1] for t in trials],
                "schedule_correct": [t["scores"][kind]["schedule_correct"] for t in trials],
            }
            for kind in trials[0]["scores"]
        },
        "trials": trials,
    }
