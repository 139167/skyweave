"""0034: long-stream receipt, recovery and delayed-error exam for frozen probes."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch

from ..training.retention import METHODS, RetentionProbe
from .retention import _digest, _load, verify_archive

PROTOCOL = "order_recovery_v1"
GAPS = (0, 1, 6, 7, 24, 25, 64, 128)
SPACING = (0, 3)
HORIZON = 128
# Sixth and seventh effective messages. Labels come from these two symbols alone.
CASES = {"start": (2, 1), "stay_assigned": (1, 1), "cancel": (1, 2), "stay_holding": (2, 2)}
METRICS = ("prior_errors", "assigned_errors", "changed_errors", "later_errors",
           "delayed_errors", "final_errors", "unrecovered")


@dataclass(frozen=True)
class Exam:
    events: torch.Tensor
    arrival: torch.Tensor
    groups: dict[tuple[int, str], slice]


def _exam() -> Exam:
    rows, arrivals, groups = [], [], {}
    for gap in GAPS:
        for case, (prior, final) in CASES.items():
            first = len(rows)
            for spacing in SPACING:
                for history in product((1, 2), repeat=5):
                    row = [0] * 9
                    for event in history:
                        row.extend([event] + [0] * spacing)
                    row.extend([prior] + [0] * gap)
                    arrivals.append(len(row))
                    rows.append(row + [final])
            groups[gap, case] = slice(first, len(rows))
    # The unidirectional GRU sees only quiet ticks after receipt. Ignore extra right padding.
    width = max(arrivals) + 1 + HORIZON
    events = torch.tensor([row + [0] * (width - len(row)) for row in rows])
    return Exam(events, torch.tensor(arrivals), groups)


def _counts(prior: torch.Tensor, wrong: torch.Tensor, changed: torch.Tensor) -> dict:
    """One row per question. Column zero of wrong is the receipt itself."""
    immediate, later, final = wrong[:, 0], wrong[:, 1:].any(1), wrong[:, -1]
    recovered = wrong[immediate & ~final]
    # A correct tick followed by another error does not establish recovery.
    steps = (wrong.size(1) - recovered.flip(1).long().argmax(1)).tolist()
    return {
        "questions": len(wrong), "prior_errors": int(prior.sum()),
        "assigned_errors": int(immediate.sum()), "changed_errors": int(changed.sum()),
        "later_errors": int(later.sum()), "delayed_errors": int((~immediate & later).sum()),
        "final_errors": int(final.sum()), "unrecovered": int((immediate & final).sum()),
        "max_recovery_steps": max(steps, default=None),
        "recovery_histogram": {str(t): n for t, n in sorted(Counter(steps).items())},
        "errors_by_tick": {str(t): n for t, n in enumerate(wrong.sum(0).tolist()) if n},
    }


@torch.no_grad()
def _score(model: RetentionProbe, exam: Exam) -> dict:
    state, change = model.predict_both(exam.events)
    rows = torch.arange(len(exam.events))
    ticks = exam.arrival[:, None] + torch.arange(-1, HORIZON + 1)
    assigned = state[rows[:, None], ticks].argmax(-1)
    changed = change[rows, exam.arrival].argmax(-1)
    groups = []
    for (gap, case), section in exam.groups.items():
        prior, final = CASES[case]
        counts = _counts(
            assigned[section, 0] != int(prior == 1),
            assigned[section, 1:] != int(final == 1),
            changed[section] != int(prior != final),
        )
        groups.append({"gap": gap, "case": case, **counts})
    totals = {key: sum(group[key] for group in groups) for key in ("questions", *METRICS)}
    return {"totals": totals, "groups": groups}


def _summary(trials: list[dict]) -> dict:
    result = {}
    for method in ("before", *METHODS):
        totals = {t["seed"]: t["stages"][method]["totals"] for t in trials}
        result[method] = {}
        for metric in METRICS:
            rates = {seed: row[metric] / row["questions"] for seed, row in totals.items()}
            worst = max(rates.values())
            result[method][metric] = {
                "seeds_with_errors": sum(rate > 0 for rate in rates.values()),
                "mean_rate": sum(rates.values()) / len(rates), "worst_rate": worst,
                "worst_seeds": [s for s, rate in rates.items() if rate == worst and rate > 0],
            }
    return result


def evaluate_recovery(path: Path) -> dict:
    """Regrade the source archive first, then reuse the same weights on a fixed exam."""
    source = path.read_bytes()
    verify_archive(path)
    archive = json.loads(source)
    exam = _exam()
    trials = []
    for trial in archive["trials"]:
        stages = {}
        for method, stage in trial["stages"].items():
            digest = stage["weights_sha256"]
            scores = _score(_load(path.parent, digest), exam)
            stages[method] = {"weights_sha256": digest, **scores}
        trials.append({"seed": trial["seed"], "stages": stages})
    return {
        "protocol": PROTOCOL, "archive_sha256": _digest(source),
        "runs": len(trials), "questions_per_stage": len(exam.events),
        "gaps": list(GAPS), "spacing": list(SPACING), "horizon": HORIZON,
        "summary": _summary(trials), "trials": trials,
    }
