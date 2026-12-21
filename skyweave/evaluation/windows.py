"""0036: replicate a preselected sign reversal and follow error episodes to tick 512."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn.functional import pad

from ..training.retention import METHODS, RetentionProbe
from . import timing
from .retention import _digest, _load, verify_archive

PROTOCOL = "order_windows_v1"
WINDOWS = (24, 96, 105, 128, 256, 512)
SIDES = ("left", "right")


def _exam() -> tuple[torch.Tensor, torch.Tensor]:
    """Use the original move_gap pairs in spacing, side, history order."""
    events, arrival = timing._exam()
    indices = [timing.SETTINGS.index(s) for pair in timing.CONTRASTS["move_gap"] for s in pair]
    blocks = events.view(len(timing.SETTINGS), len(timing.HISTORIES), -1)[indices]
    return pad(blocks.flatten(0, 1), (0, WINDOWS[-1] - timing.HORIZON)), arrival[indices]


@torch.no_grad()
def _errors(model: RetentionProbe, events: torch.Tensor, arrival: torch.Tensor) -> torch.Tensor:
    observed = model(events).argmax(-1).view(len(arrival), len(timing.HISTORIES), -1)
    ticks = arrival[:, None] + torch.arange(WINDOWS[-1] + 1)
    prediction = observed.gather(2, ticks[:, None, :].expand(-1, len(timing.HISTORIES), -1))
    answer = torch.tensor([h[-1] == 1 for h in timing.HISTORIES])
    wrong = prediction != answer[None, :, None]
    return wrong.view(-1, 2, len(answer), WINDOWS[-1] + 1).transpose(0, 1).flatten(1, 2)


def _intervals(wrong: torch.Tensor) -> list:
    """Closed intervals for every history, including tick zero and excluded pairs."""
    edges = pad(wrong.to(torch.int8), (1, 1)).diff(dim=1)
    starts = (edges == 1).nonzero().tolist()
    ends = (edges == -1).nonzero().tolist()
    runs = [[] for _ in wrong]
    for (row, start), (_, stop) in zip(starts, ends, strict=True):
        runs[row].append([start, stop - 1])
    return runs


def _duration(rows: list) -> dict:
    lengths = [b - a + 1 for intervals in rows for a, b in intervals]
    censored = sum(bool(row) and row[-1][1] == WINDOWS[-1] for row in rows)
    return {
        "wrong_ticks": sum(lengths), "longest": max(lengths, default=0),
        "episodes": len(lengths), "recoveries": len(lengths) - censored,
        "relapses": sum(len(row) > 1 for row in rows), "censored": censored,
    }


def _reversal(windows: dict) -> bool:
    return windows["96"]["net"] < 0 < windows["105"]["net"]


def _score(wrong: torch.Tensor) -> dict:
    eligible = ~wrong[:, :, 0].any(0)
    valid = wrong[:, eligible]
    windows = {}
    for tick in WINDOWS:
        left, right = valid[:, :, 1:tick + 1].any(-1)
        windows[str(tick)] = {
            "left": int(left.sum()), "right": int(right.sum()),
            "left_only": int((left & ~right).sum()), "right_only": int((right & ~left).sum()),
            "both": int((left & right).sum()), "neither": int((~left & ~right).sum()),
            "net": int(right.sum() - left.sum()),
            "left_at_tick": int(valid[0, :, tick].sum()), "right_at_tick": int(valid[1, :, tick].sum()),
        }
    intervals = {side: _intervals(rows) for side, rows in zip(SIDES, wrong, strict=True)}
    duration = {
        side: _duration([row for row, keep in zip(rows, eligible.tolist()) if keep])
        for side, rows in intervals.items()
    }
    return {
        "pairs": len(eligible), "excluded": int((~eligible).sum()),
        "left_immediate": int(wrong[0, :, 0].sum()), "right_immediate": int(wrong[1, :, 0].sum()),
        "windows": windows, "reversal": _reversal(windows), "duration": duration,
        "intervals": intervals,
    }


def _aggregate(rows: list[dict]) -> dict:
    windows = {}
    for tick in rows[0]["windows"]:
        cells = [r["windows"][tick] for r in rows]
        windows[tick] = {
            **{k: sum(c[k] for c in cells) for k in cells[0]},
            "positive": sum(c["net"] > 0 for c in cells),
            "zero": sum(c["net"] == 0 for c in cells),
            "negative": sum(c["net"] < 0 for c in cells),
        }
    duration = {}
    for side in SIDES:
        cells = [r["duration"][side] for r in rows]
        duration[side] = {
            k: (max if k == "longest" else sum)(c[k] for c in cells) for k in cells[0]
        }
    return {
        **{k: sum(r[k] for r in rows) for k in ("pairs", "excluded", "left_immediate", "right_immediate")},
        "windows": windows, "duration": duration, "reversal": _reversal(windows),
        "seeds_with_reversal": sum(r["reversal"] for r in rows),
    }


def evaluate_windows(path: Path) -> dict:
    source = path.read_bytes()
    verification = verify_archive(path)
    if source != path.read_bytes():
        raise ValueError("Archive changed during verification")
    events, arrival = _exam()
    trials = []
    for trial in json.loads(source)["trials"]:
        stages = {}
        for method, stage in trial["stages"].items():
            digest = stage["weights_sha256"]
            wrong = _errors(_load(path.parent, digest), events, arrival)
            stages[method] = {"weights_sha256": digest, **_score(wrong)}
        trials.append({"seed": trial["seed"], "stages": stages})
    return {
        "protocol": PROTOCOL, "archive_sha256": _digest(source), "verification": verification,
        "runs": len(trials), "windows": list(WINDOWS),
        "pair_keys": [[a[1], "".join(map(str, h))]
                      for a, _ in timing.CONTRASTS["move_gap"] for h in timing.HISTORIES],
        "summary": {m: _aggregate([t["stages"][m] for t in trials]) for m in ("before", *METHODS)},
        "trials": trials,
    }
