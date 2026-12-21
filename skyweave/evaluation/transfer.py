"""0038: test a single calibration at later times on unseen histories."""

from pathlib import Path

import torch

from . import readout

PROTOCOL = "order_transfer_v1"
SEEDS = tuple(range(107300, 107320))
FIT = 96
EXAMS = (105, 128, 256, 512)


def _scores(block: dict) -> torch.Tensor:
    logits = torch.tensor(block["logits"], dtype=torch.float64)
    return logits[..., 1] - logits[..., 0]


def _transfer(ticks: dict, odd: torch.Tensor) -> dict:
    midpoints = readout._midpoints(_scores(ticks[str(FIT)]), odd)
    frozen = midpoints[odd.long(), None]
    passed = True
    for t in EXAMS:
        block = ticks[str(t)]
        decisions = _scores(block) > frozen
        correct = decisions[:, 0] & ~decisions[:, 1]
        block["fixed"] = decisions.tolist()
        block["summary"]["fixed"] = int(correct.sum())
        passed &= bool(correct.all())

    final = ticks[str(EXAMS[-1])]
    # Pairs can agree internally without all histories predicting the same class.
    labels = {answer for pair in final["original"] for answer in pair}
    return {
        "held_out_midpoints": midpoints.tolist(),
        "single_class": int(next(iter(labels))) if len(labels) == 1 else None,
        "passed_transfer": passed,
    }


def _outcome(trials: list[dict]) -> dict:
    target = [r for r in trials if r["single_class"] is not None]

    def perfect(trial, method):
        return trial["ticks"][str(EXAMS[-1])]["summary"][method] == len(readout.KEYS)

    calibrated = [r for r in target if perfect(r, "threshold")]
    return {
        "all_absent": [r["seed"] for r in target if r["single_class"] == 0],
        "all_present": [r["seed"] for r in target if r["single_class"] == 1],
        "target_count": len(target),
        "nearest_passes": sum(perfect(r, "nearest") for r in target) if target else None,
        "transfer_passes": sum(r["passed_transfer"] for r in target) if target else None,
        "calibrated_count": len(calibrated),
        "transfer_among_calibrated": (
            sum(r["passed_transfer"] for r in calibrated) if calibrated else None
        ),
    }


def evaluate_transfer(path: Path) -> dict:
    report = readout.evaluate_readout(path)
    trials = report["trials"]
    if tuple(r["seed"] for r in trials) != SEEDS or not report["verification"]["same_source"]:
        raise ValueError("Expected the original 0033 training code and seeds 107300–107319")
    odd = readout._odd_histories()
    for trial in trials:
        trial.update(_transfer(trial["ticks"], odd))
    return {
        **report, "protocol": PROTOCOL, "fit_tick": FIT, "exam_ticks": list(EXAMS),
        "outcome": _outcome(trials),
    }
