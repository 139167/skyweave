"""0035: paired changes to the position of quiet ticks in frozen event classifiers."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch

from ..training.retention import METHODS, RetentionProbe
from .retention import _digest, _load, verify_archive

PROTOCOL = "order_timing_v1"
HORIZON = 128
HISTORIES = tuple(product((1, 2), repeat=7))
CONTRASTS = {
    "move_gap": [((137, s, 0), (9, s, 128)) for s in (0, 3)],
    "move_spacing": [((24, 0, g), (9, 3, g)) for g in (0, 128)],
    "lead_128": [((9, s, 0), (137, s, 0)) for s in (0, 3)],
    "lead_15": [((9, 0, g), (24, 0, g)) for g in (0, 128)],
    "insert_gap": [((9, s, 0), (9, s, 128)) for s in (0, 3)],
    "insert_spacing": [((9, 0, g), (9, 3, g)) for g in (0, 128)],
}
SETTINGS = sorted({side for pairs in CONTRASTS.values() for pair in pairs for side in pair})


def _exam() -> tuple[torch.Tensor, torch.Tensor]:
    """Rows in each block have the same arrival and a common message order across blocks."""
    ticks = []
    for lead, spacing, gap in SETTINGS:
        first_six = [lead + i * (spacing + 1) for i in range(6)]
        ticks.append(first_six + [first_six[-1] + gap + 1])
    arrivals = torch.tensor([row[-1] for row in ticks])
    events = torch.zeros(len(SETTINGS), len(HISTORIES), int(arrivals.max()) + HORIZON + 1,
                         dtype=torch.long)
    messages = torch.tensor(HISTORIES)
    for block, positions in zip(events, ticks):
        block[:, positions] = messages
    return events.flatten(0, 1), arrivals


@torch.no_grad()
def _first_errors(model: RetentionProbe, events: torch.Tensor, arrivals: torch.Tensor) -> dict:
    # Index the output of the causal GRU, never count right padding as observation time.
    prediction = model(events).argmax(-1).view(len(SETTINGS), len(HISTORIES), -1)
    answer = torch.tensor([h[-1] == 1 for h in HISTORIES])
    result = {}
    for setting, block, arrival in zip(SETTINGS, prediction, arrivals.tolist()):
        wrong = block[:, arrival:arrival + HORIZON + 1] != answer[:, None]
        first = wrong.long().argmax(1)
        result[setting] = [t if seen else None for t, seen in zip(first.tolist(), wrong.any(1).tolist())]
    return result


def _paired(left: list[int | None], right: list[int | None]) -> dict:
    counts = dict.fromkeys(("left_immediate", "right_immediate", "excluded", "left_only",
                            "right_only", "neither", "both", "earlier", "same", "later"), 0)
    for a, b in zip(left, right, strict=True):
        if a == 0 or b == 0:
            counts["left_immediate"] += a == 0
            counts["right_immediate"] += b == 0
            counts["excluded"] += 1
        elif a is None and b is None:
            counts["neither"] += 1
        elif a is None:
            counts["right_only"] += 1
        elif b is None:
            counts["left_only"] += 1
        else:
            counts["both"] += 1
            counts["earlier" if b < a else "later" if b > a else "same"] += 1
    return {"pairs": len(left), **counts, "net": counts["right_only"] - counts["left_only"]}


def _score(first: dict) -> dict:
    contrasts = {}
    for name, pairs in CONTRASTS.items():
        left = [tick for a, _ in pairs for tick in first[a]]
        right = [tick for _, b in pairs for tick in first[b]]
        contrasts[name] = _paired(left, right)
    return {"first_errors": [first[s] for s in SETTINGS], "contrasts": contrasts}


def _summary(trials: list[dict]) -> dict:
    summary = {}
    for method in ("before", *METHODS):
        summary[method] = {}
        for name in CONTRASTS:
            rows = [trial["stages"][method]["contrasts"][name] for trial in trials]
            summary[method][name] = {
                **{key: sum(row[key] for row in rows) for key in rows[0]},
                "positive": sum(row["net"] > 0 for row in rows),
                "zero": sum(row["net"] == 0 for row in rows),
                "negative": sum(row["net"] < 0 for row in rows),
            }
    return summary


def evaluate_timing(path: Path) -> dict:
    source = path.read_bytes()
    verification = verify_archive(path)
    if source != path.read_bytes():
        raise ValueError("Archive changed during verification")
    archive = json.loads(source)
    events, arrivals = _exam()
    trials = []
    for trial in archive["trials"]:
        stages = {}
        for method, stage in trial["stages"].items():
            digest = stage["weights_sha256"]
            first = _first_errors(_load(path.parent, digest), events, arrivals)
            stages[method] = {"weights_sha256": digest, **_score(first)}
        trials.append({"seed": trial["seed"], "stages": stages})
    return {
        "protocol": PROTOCOL, "archive_sha256": _digest(source), "verification": verification,
        "settings": [list(s) for s in SETTINGS], "histories": ["".join(map(str, h)) for h in HISTORIES],
        "horizon": HORIZON, "runs": len(trials), "questions_per_stage": len(events),
        "summary": _summary(trials), "trials": trials,
    }
