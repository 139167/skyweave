"""Portable records for the two-subject retention experiment (0033)."""

from __future__ import annotations

import hashlib
import io
import json
import platform
from pathlib import Path

import numpy as np
import torch

from ..training import order_recall, retention
from ..training.order_recall import EVENTS, PREFIX, TEST_GAP, TRAIN_GAP, WIDTH, _prefixes
from ..training.retention import (
    EPOCHS, LR, METHODS, PROTOCOL, RetentionProbe, _baseline, _comparison, _exams, _fit,
    _grade, _training_data,
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _save(directory: Path, model: RetentionProbe) -> str:
    # Only plain numerical arrays. A deterministic filename binds each grade to its weights.
    stream = io.BytesIO()
    np.savez(stream, **{key: tensor.numpy() for key, tensor in model.state_dict().items()})
    data = stream.getvalue()
    digest = _digest(data)
    path = directory / f"{digest}.npz"
    if not path.exists():
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError("Existing weight file does not match its digest")
    return digest


def _load(directory: Path, digest: str) -> RetentionProbe:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid weight digest")
    data = (directory / f"{digest}.npz").read_bytes()
    if _digest(data) != digest:
        raise ValueError("Weight digest mismatch")
    with torch.random.fork_rng(devices=[]):
        model = RetentionProbe()
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        model.load_state_dict({key: torch.from_numpy(arrays[key]) for key in arrays})
    return model.eval()


def _protocol() -> dict:
    return {
        "protocol": PROTOCOL, "events": list(EVENTS), "prefix": PREFIX,
        "train_max_gap": TRAIN_GAP, "test_max_gap": TEST_GAP,
        "encoder": "GRU", "width": WIDTH, "optimizer": "Adam", "lr": LR,
        "epochs_per_stage": EPOCHS, "methods": list(METHODS),
    }


def _source_hashes() -> dict:
    return {
        path.relative_to(path.parents[1]).as_posix(): _digest(path.read_bytes())
        for path in (Path(__file__), Path(order_recall.__file__), Path(retention.__file__))
    }


def _trial(directory: Path, seed: int, saved: dict | None = None) -> dict:
    train, test = _prefixes(seed)
    exam = _exams(test)
    if saved is None:
        parent = _baseline(seed, train, EPOCHS)
        data = _training_data(train)
    else:
        parent = _load(directory, saved["stages"]["before"]["weights_sha256"])
    stages = {}
    for method in ("before", *METHODS):
        if saved is None:
            model = parent if method == "before" else _fit(parent, data, method, EPOCHS)
            digest = _save(directory, model)
        else:
            digest = saved["stages"][method]["weights_sha256"]
            model = parent if method == "before" else _load(directory, digest)
            for key, value in model.state_dict().items():
                frozen = key.startswith("readout.") or (
                    method == "head_only" and key.startswith("encoder.")
                )
                if frozen and not torch.equal(value, parent.state_dict()[key]):
                    raise ValueError(f"Frozen parameter changed for {method}: {key}")
        scores = _grade(model, exam)
        stage = {"weights_sha256": digest, "scores": scores}
        if method != "before":
            stage["parent_sha256"] = stages["before"]["weights_sha256"]
            stage["comparison"] = _comparison(stages["before"]["scores"], scores)
        stages[method] = stage
    return {
        "seed": seed, "train_prefixes": len(train), "test_prefixes": len(test),
        "train_sha256": _digest(train.numpy().astype("<i8").tobytes()),
        "test_sha256": _digest(test.numpy().astype("<i8").tobytes()),
        "stages": stages,
    }


def _summary(trials: list[dict]) -> dict:
    summary = {}
    for method in METHODS:
        rows = [trial["stages"][method]["comparison"] for trial in trials]
        worst = max(range(len(rows)), key=lambda i: rows[i]["worst_old_loss_pp"])
        summary[method] = {
            "seeds_with_old_loss": sum(row["worst_old_loss_pp"] > 0 for row in rows),
            "mean_old_loss_pp": float(np.mean([row["mean_old_loss_pp"] for row in rows])),
            "worst_old_loss_pp": rows[worst]["worst_old_loss_pp"],
            "worst_seed": trials[worst]["seed"] if rows[worst]["worst_gap"] is not None else None,
            "worst_gap": rows[worst]["worst_gap"],
            "mean_new_gain_pp": float(np.mean([row["mean_new_gain_pp"] for row in rows])),
            "min_new_pair_accuracy": min(row["min_new_pair_accuracy"] for row in rows),
        }
    return summary


def train_archive(directory: Path, seed: int, runs: int) -> dict:
    if runs < 1 or seed < 0 or seed + runs > 2**63:
        raise ValueError("Expected positive runs and seeds in [0, 2**63)")
    directory.mkdir(parents=True, exist_ok=True)
    trials = [_trial(directory, seed + i) for i in range(runs)]
    return {
        **_protocol(), "seed": seed, "runs": runs,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "source_sha256": _source_hashes(),
        "summary": _summary(trials), "trials": trials,
    }


def verify_archive(path: Path) -> dict:
    """Rebuild the exam and all scores, bypassing the optimizer entirely."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if any(report.get(key) != value for key, value in _protocol().items()):
        raise ValueError("Incompatible retention protocol")
    if report["runs"] < 1 or report["runs"] != len(report["trials"]):
        raise ValueError("Inconsistent run count")
    checked = []
    for i, saved in enumerate(report["trials"]):
        seed = report["seed"] + i
        trial = _trial(path.parent, seed, saved)
        if saved != trial:
            raise ValueError(f"Retention record mismatch for seed {seed}")
        checked.append(trial)
    if report["summary"] != _summary(checked):
        raise ValueError("Retention summary mismatch")
    return {
        "scores_verified": True, "runs": len(checked), "stages": len(checked) * (1 + len(METHODS)),
        "same_source": report["source_sha256"] == _source_hashes(),
    }
