"""Independent recount with Python 3.11+ only. No project imports or fitting on test labels."""

import csv
import json
import lzma
import math
import struct
from itertools import product
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
SEEDS = range(107300, 107320)
TICKS = (0, 24, 96, 105, 128, 256, 512)
EXAMS = (105, 128, 256, 512)
PREFIXES = ["".join(p) for p in product("12", repeat=6)]
METHODS = ("original", "threshold", "nearest", "fixed")


def read_block(rows, seed, tick):
    block = []
    for spacing, side, prefix in product(("0", "3"), ("left", "right"), PREFIXES):
        pair = []
        for last in "12":
            row = next(rows)
            assert row[:6] == [str(seed), str(tick), spacing, side, prefix, last]
            state = struct.unpack("<16f", bytes.fromhex(row[6]))
            no, yes = map(float, row[7:9])
            assert all(map(math.isfinite, (*state, no, yes)))
            predictions = tuple(int(v) if v else None for v in row[9:])
            pair.append((state, yes - no, predictions))
        block.append((prefix.count("2") % 2, pair))
    return block


def recount(block, tick, frozen, row):
    for fold in (0, 1):
        train = [p for g, p in block if g != fold]
        assert len(train) == 128
        midpoint = fmean(x[1] for pair in train for x in pair)
        centers = [tuple(map(fmean, zip(*(p[j][0] for p in train)))) for j in (0, 1)]
        if tick == 96:
            frozen[fold] = midpoint
        for group, pair in block:
            if group == fold:
                for state, score, answers in pair:
                    nearest = math.dist(state, centers[0]) < math.dist(state, centers[1])
                    fixed = score > frozen[fold] if tick in EXAMS else None
                    assert answers == (score > 0, score > midpoint, nearest, fixed)

    pairs = [p for _, p in block]
    distances = [math.dist(a[0], b[0]) for a, b in pairs]
    assert math.isclose(median(distances), float(row["median_distance"]), rel_tol=1e-12)
    assert math.isclose(max(distances), float(row["max_distance"]), rel_tol=1e-12)
    assert int(row["equal_states"]) == sum(a[0] == b[0] for a, b in pairs)
    assert int(row["equal_scores"]) == sum(a[1] == b[1] for a, b in pairs)
    assert int(row["higher_applied"]) == sum(a[1] > b[1] for a, b in pairs)
    assert int(row["same_decision"]) == sum(a[2][0] == b[2][0] for a, b in pairs)
    for i, method in enumerate(METHODS):
        if method == "fixed" and tick not in EXAMS:
            assert row[method] == ""
        else:
            assert int(row[method]) == sum(a[2][i] and not b[2][i] for a, b in pairs)


def check():
    manifest = json.loads((HERE / "manifest.json").read_text())
    assert manifest["protocol"] == "order_transfer_v1" and manifest["fit_tick"] == 96
    assert manifest["ticks"] == list(TICKS) and manifest["exam_ticks"] == list(EXAMS)
    assert manifest["runs"] == 20 and manifest["pairs"] == 256 and manifest["last_events"] == [1, 2]
    targets = {0: [], 1: []}
    perfect = {method: set() for method in METHODS}
    with lzma.open(HERE / "observations.csv.xz", "rt") as fp, (HERE / "summary.csv").open() as table:
        rows, summary = csv.reader(fp), csv.DictReader(table)
        assert next(rows) == ["seed", "tick", "spacing", "side", "prefix", "last",
                              "state_hex", "logit0", "logit1", *METHODS]
        for seed, trial in zip(SEEDS, manifest["trials"], strict=True):
            assert trial["seed"] == seed
            frozen, fixed_counts = {}, []
            for tick in TICKS:
                row = next(summary)
                assert (int(row["seed"]), int(row["tick"])) == (seed, tick)
                block = read_block(rows, seed, tick)
                recount(block, tick, frozen, row)
                if tick in EXAMS:
                    fixed_counts.append(int(row["fixed"]))
            assert trial["held_out_midpoints"] == [frozen[0], frozen[1]]
            labels = {score > 0 for _, pair in block for _, score, _ in pair}
            label = int(labels.pop()) if len(labels) == 1 else None
            assert trial["single_class"] == label
            if label is not None:
                targets[label].append(seed)
            for method in METHODS[:-1]:
                if row[method] == "256":
                    perfect[method].add(seed)
            passed = fixed_counts == [256] * 4
            assert trial["passed_transfer"] is passed
            if passed:
                perfect["fixed"].add(seed)
            if label is not None or not passed:
                print(seed, "original / threshold / nearest", *(row[m] for m in METHODS[:-1]),
                      "fixed", fixed_counts)
                for fold in (0, 1):
                    scores = [item[1] for g, pair in block if g == fold for item in pair]
                    print("  fold", fold, "frozen", frozen[fold], "max final score", max(scores))
        assert next(rows, None) is next(summary, None) is None
    target = set(targets[0] + targets[1])
    calibrated = target & perfect["threshold"]
    assert manifest["perfect_at_end"] == {m: len(perfect[m]) for m in METHODS[:-1]}
    assert manifest["outcome"] == {
        "all_absent": targets[0], "all_present": targets[1], "target_count": len(target),
        "nearest_passes": len(target & perfect["nearest"]) if target else None,
        "transfer_passes": len(target & perfect["fixed"]) if target else None,
        "calibrated_count": len(calibrated),
        "transfer_among_calibrated": len(calibrated & perfect["fixed"]) if calibrated else None,
    }
    print("Verified 71,680 observations, 140 summaries and 40 frozen thresholds.", manifest["outcome"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    check()
