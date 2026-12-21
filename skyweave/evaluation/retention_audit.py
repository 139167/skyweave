"""0033 follow-up: exhaust the unused eight-event prefixes at the receipt tick."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch

from ..training.order_recall import EVENTS, PREFIX, _pairs, _prefixes
from ..training.retention import METHODS
from .retention import _load, verify_archive


def _remaining(seed: int) -> torch.Tensor:
    train, test = _prefixes(seed)
    used = set(map(tuple, torch.cat([train, test]).tolist()))
    return torch.tensor([
        row for row in product(range(len(EVENTS)), repeat=PREFIX) if row not in used
    ])


@torch.no_grad()
def audit_receipts(path: Path) -> dict:
    verify_archive(path)
    archive = json.loads(path.read_text(encoding="utf-8"))
    trials = []
    for trial in archive["trials"]:
        prefix = _remaining(trial["seed"])
        events = _pairs(prefix, 0)
        # Partition by the state before the final message. Zero means initially holding.
        active = torch.tensor([
            next((event for event in reversed(row) if event), 0) == 1 for row in prefix.tolist()
        ])
        # Each prefix branches to assignment (column 0) and cancellation (column 1).
        cases = {
            "start": (~active, 0), "stay_assigned": (active, 0),
            "cancel": (active, 1), "stay_holding": (~active, 1),
        }
        errors = {}
        for method, stage in trial["stages"].items():
            model = _load(path.parent, stage["weights_sha256"])
            assigned = model(events).argmax(-1)[:, -1].view(-1, 2)
            wrong = assigned != torch.tensor([1, 0])
            errors[method] = {
                key: int(wrong[mask, column].sum()) for key, (mask, column) in cases.items()
            }
        trials.append({
            "seed": trial["seed"], "prefixes": len(prefix),
            "counts": {k: int(mask.sum()) for k, (mask, _) in cases.items()}, "errors": errors,
        })
    return {
        "protocol": "order_receipt_audit_v1", "archive_protocol": archive["protocol"],
        "runs": len(trials), "prefixes_per_run": trials[0]["prefixes"],
        "total_counts": {key: sum(t["counts"][key] for t in trials) for key in trials[0]["counts"]},
        "total_errors": {
            method: {key: sum(t["errors"][method][key] for t in trials) for key in trials[0]["counts"]}
            for method in ("before", *METHODS)
        },
        "trials": trials,
    }
