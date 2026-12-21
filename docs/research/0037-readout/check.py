"""Recompute 0037 from saved observations with Python 3.11+ alone."""

import csv
import lzma
import math
import struct
from itertools import product
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
SEEDS = range(106300, 106320)
TICKS = (0, 24, 96, 105, 128, 256, 512)
FOCUS = (106306, 106312, 106313, 106315, 106319)
PREFIXES = ["".join(h) for h in product("12", repeat=6)]


def previous():
    with (HERE.parent / "0036-windows/episodes.csv").open() as fp:
        return {(int(r["seed"]), r["spacing"], r["side"]): r for r in csv.DictReader(fp)
                if r["group"] == "new" and r["stage"] == "rehearsal"}


def was_wrong(cell, tick):
    for span in cell.split():
        lo, hi = map(int, span.split("-"))
        if lo <= tick <= hi:
            return True
    return False


def read_block(rows, seed, tick, episodes):
    block = []
    for spacing, side, prefix in product(("0", "3"), ("left", "right"), PREFIXES):
        pair = []
        for last in "12":
            row = next(rows)
            assert row[:6] == [str(seed), str(tick), spacing, side, prefix, last]
            state = struct.unpack("<16f", bytes.fromhex(row[6]))
            no, yes = map(float, row[7:9])
            assert all(map(math.isfinite, (*state, no, yes)))
            predictions = tuple(map(int, row[9:]))
            assert predictions[0] == (yes > no)
            cell = episodes[seed, spacing, side][prefix + last]
            assert (predictions[0] != (last == "1")) == was_wrong(cell, tick)
            pair.append((state, yes - no, predictions))
        block.append((prefix.count("2") % 2, pair))
    return block


def verify(block, row):
    for fold in (0, 1):
        training = [pair for group, pair in block if group != fold]
        assert len(training) == 128
        threshold = fmean(item[1] for pair in training for item in pair)
        centers = [tuple(map(fmean, zip(*(p[j][0] for p in training)))) for j in (0, 1)]
        for group, pair in block:
            if group == fold:
                for state, score, prediction in pair:
                    nearest = math.dist(state, centers[0]) < math.dist(state, centers[1])
                    assert prediction == (score > 0, score > threshold, nearest)
    pairs = [p for _, p in block]
    distances = [math.dist(a[0], b[0]) for a, b in pairs]
    assert math.isclose(median(distances), float(row["median_distance"]), rel_tol=1e-12)
    assert math.isclose(max(distances), float(row["max_distance"]), rel_tol=1e-12)
    assert int(row["equal_states"]) == sum(a[0] == b[0] for a, b in pairs)
    assert int(row["equal_scores"]) == sum(a[1] == b[1] for a, b in pairs)
    assert int(row["higher_applied"]) == sum(a[1] > b[1] for a, b in pairs)
    assert int(row["same_decision"]) == sum(a[2][0] == b[2][0] for a, b in pairs)
    for i, name in enumerate(("original", "threshold", "nearest")):
        assert int(row[name]) == sum(a[2][i] and not b[2][i] for a, b in pairs)


def check():
    episodes = previous()
    successes = []
    collisions = []
    methods = ("original", "threshold", "nearest")
    totals = {t: [0, 0, 0] for t in TICKS}
    with lzma.open(HERE / "observations.csv.xz", "rt") as fp, (HERE / "summary.csv").open() as table:
        rows, summary = csv.reader(fp), csv.DictReader(table)
        assert next(rows)[6:] == ["state_hex", "logit0", "logit1", "original", "threshold", "nearest"]
        for seed, tick in product(SEEDS, TICKS):
            row = next(summary)
            assert (int(row["seed"]), int(row["tick"])) == (seed, tick)
            block = read_block(rows, seed, tick, episodes)
            verify(block, row)
            if tick == 0 or seed not in FOCUS:
                assert all(row[m] == "256" for m in ("original", "threshold", "nearest"))
            if seed in FOCUS:
                for i, method in enumerate(methods):
                    totals[tick][i] += int(row[method])
            if seed == 106319 and tick == 512:
                keys = product(("0", "3"), ("left", "right"), PREFIXES)
                collisions = [key for key, (_, (a, b)) in zip(keys, block, strict=True) if a[0] == b[0]]
            if tick == 512 and seed in FOCUS:
                assert {item[2][0] for _, pair in block for item in pair} == {int(seed == 106319)}
                if row["nearest"] == "256":
                    successes.append(seed)
                # Post-hoc feasibility only. The whole test set determines this gap.
                gap = min(a[1] for _, (a, b) in block) - max(b[1] for _, (a, b) in block)
                print(seed, "threshold", row["threshold"], "nearest", row["nearest"],
                      "identical", row["equal_states"], "post-hoc score gap", gap)
        assert next(rows, None) is next(summary, None) is None
    assert successes == [106312]
    with (HERE / "precision.csv").open() as fp:
        replay = list(csv.reader(fp))[1:]
        assert len(collisions) == len(replay) == 12
        for key, row in zip(collisions, replay, strict=True):
            assert tuple(row[:3]) == key and float(row[3]) > 0
            assert float(row[4]) > float(row[5]) > 0
    with (HERE / "curve.csv").open() as fp:
        plot = csv.reader(fp)
        assert next(plot) == ["tick", *methods]
        assert [list(map(int, r)) for r in plot] == [[t, *totals[t]] for t in TICKS]
    print("Verified 71,680 observations, 140 summary rows and 0036 decisions. Perfect:", successes)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    check()
