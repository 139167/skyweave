"""0037: distinguish identical GRU states from identical assignment decisions."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import one_hot

from ..training.retention import RetentionProbe
from . import timing, windows
from .retention import _digest, _load, verify_archive

PROTOCOL = "order_readout_v1"
TICKS = (0, *windows.WINDOWS)
# Each adjacent pair in the 0036 exam ends in applied, cancelled, in that order.
KEYS = tuple(
    (left[1], side, "".join(map(str, history[:-1])))
    for left, _ in timing.CONTRASTS["move_gap"]
    for side in windows.SIDES
    for history in timing.HISTORIES[::2]
)


def _odd_histories() -> torch.Tensor:
    return torch.tensor([history.count("2") % 2 == 1 for _, _, history in KEYS])


def _midpoints(scores: torch.Tensor, odd: torch.Tensor) -> torch.Tensor:
    """Thresholds indexed by held-out parity, fitted on the opposite parity."""
    return torch.stack([scores[train].mean(0).mean() for train in (odd, ~odd)])


def _held_out(states: torch.Tensor, scores: torch.Tensor, odd: torch.Tensor):
    """Fit two balanced class means on other histories. Never compare test siblings."""
    threshold = scores > _midpoints(scores, odd)[odd.long(), None]
    nearest = torch.empty_like(threshold)
    for test in (odd, ~odd):
        centers = states[~test].mean(0)
        distances = (states[test, :, None, :] - centers).square().sum(-1)
        nearest[test] = distances[..., 0] < distances[..., 1]
    return threshold, nearest


def _measure(states: torch.Tensor, logits: torch.Tensor, odd: torch.Tensor) -> dict:
    if not (states.isfinite().all() and logits.isfinite().all()):
        raise ValueError("Non-finite readout observations")
    scores = logits.double()[..., 1] - logits.double()[..., 0]
    original = scores > 0
    threshold, nearest = _held_out(states.double(), scores, odd)
    distances = (states[:, 0].double() - states[:, 1].double()).norm(dim=1)

    def correct(decisions):
        return int((decisions[:, 0] & ~decisions[:, 1]).sum())

    return {
        "summary": {
            "equal_states": int((states[:, 0] == states[:, 1]).all(1).sum()),
            "median_distance": median(distances.tolist()),
            "max_distance": float(distances.max()),
            "equal_scores": int((scores[:, 0] == scores[:, 1]).sum()),
            "higher_applied": int((scores[:, 0] > scores[:, 1]).sum()),
            "same_decision": int((original[:, 0] == original[:, 1]).sum()),
            "original": correct(original), "threshold": correct(threshold),
            "nearest": correct(nearest),
        },
        "states": states.tolist(), "logits": logits.tolist(),
        "original": original.tolist(), "threshold": threshold.tolist(), "nearest": nearest.tolist(),
    }


@torch.no_grad()
def _observe(model: RetentionProbe, events: torch.Tensor, arrivals: torch.Tensor) -> dict:
    states, _ = model.encoder(one_hot(events, 3).float())
    logits = model.readout(states)
    rows = torch.arange(len(events))
    start = arrivals.repeat_interleave(len(timing.HISTORIES))
    odd = _odd_histories()
    return {
        str(t): _measure(
            states[rows, start + t].reshape(len(KEYS), 2, -1),
            logits[rows, start + t].reshape(len(KEYS), 2, 2),
            odd,
        )
        for t in TICKS
    }


def evaluate_readout(path: Path) -> dict:
    source = path.read_bytes()
    verification = verify_archive(path)
    if source != path.read_bytes():
        raise ValueError("Archive changed during verification")
    events, arrivals = windows._exam()
    trials = []
    for trial in json.loads(source)["trials"]:
        digest = trial["stages"]["rehearsal"]["weights_sha256"]
        ticks = _observe(_load(path.parent, digest), events, arrivals)
        trials.append({"seed": trial["seed"], "weights_sha256": digest, "ticks": ticks})
    final = [trial["ticks"][str(TICKS[-1])]["summary"] for trial in trials]
    return {
        "protocol": PROTOCOL, "archive_sha256": _digest(source), "verification": verification,
        "runs": len(trials), "ticks": list(TICKS), "pairs": len(KEYS),
        "pair_keys": [list(key) for key in KEYS], "last_events": [1, 2],
        "perfect_at_end": {
            method: sum(row[method] == len(KEYS) for row in final)
            for method in ("original", "threshold", "nearest")
        },
        "trials": trials,
    }
