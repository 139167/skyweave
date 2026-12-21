"""Verify the 0036 research tables and shared 0035 observations with Python alone."""

import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "0035-timing"
TICKS = (24, 96, 105, 128, 256, 512)
SIDES = ("left", "right")
HISTORIES = ["".join(h) for h in product("12", repeat=7)]


def read(path, width):
    with path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        header = next(reader)
        table = {}
        for row in reader:
            key = tuple(row[:width])
            assert len(row) == len(header) and key not in table, (path, key)
            table[key] = row[width:]
    return header[width:], table


def expand(cell):
    # Reconstruct individual ticks independently of the tensor scorer.
    row = bytearray(513)
    last = -2
    for span in cell.split():
        a, b = map(int, span.split("-"))
        assert last + 1 < a <= b <= 512
        row[a:b + 1] = bytes([1]) * (b - a + 1)
        last = b
    return row


def recount():
    header, records = read(HERE / "episodes.csv", 5)
    old_header, old = read(PREVIOUS / "first.csv", 6)
    assert header == old_header == HISTORIES
    _, sources = read(HERE / "sources.csv", 3)
    _, previous_sources = read(PREVIOUS / "sources.csv", 3)
    _, windows = read(HERE / "windows.csv", 4)
    _, duration = read(HERE / "duration.csv", 4)
    expected = {(group, str(seed), stage)
                for group, seeds in [("old", range(105300, 105310)), ("new", range(106300, 106320))]
                for seed in seeds for stage in ("before", "head_only", "fine_tune", "rehearsal")}
    assert set(sources) == expected
    assert len(records) == 480 and len(windows) == 720 and len(duration) == 240
    totals = defaultdict(Counter)
    reversals = Counter()
    curves = defaultdict(Counter)
    for key in sorted(sources):
        group, seed, stage = key
        sides = {}
        for side, lead, gap in [("left", "137", "0"), ("right", "9", "128")]:
            sides[side] = []
            for spacing in ("0", "3"):
                rows = [expand(x) for x in records[*key, side, spacing]]
                if group == "old":
                    origin = ("new", seed, stage)
                    assert previous_sources[origin][:2] == sources[key][:2]
                    first = [str(r.index(1)) if 1 in r[:129] else "" for r in rows]
                    assert first == old[*origin, lead, spacing, gap], (key, side, spacing)
                sides[side].extend(rows)
        pairs = [(a, b) for a, b in zip(*sides.values(), strict=True) if not (a[0] or b[0])]
        base = [256, sum(r[0] for r in sides["left"]), sum(r[0] for r in sides["right"]), 256 - len(pairs)]
        net = {}
        for tick in TICKS:
            counts = Counter((1 in a[:tick + 1], 1 in b[:tick + 1]) for a, b in pairs)
            l, r = counts[True, False], counts[False, True]
            both = counts[True, True]
            net[tick] = r - l
            result = [*base, l + both, r + both, l, r, both, counts[False, False], r - l,
                      sum(a[tick] for a, _ in pairs), sum(b[tick] for _, b in pairs)]
            assert result == list(map(int, windows[*key, str(tick)])), (key, tick)
            totals[group, stage][tick] += net[tick]
        reversals[group, stage] += net[96] < 0 < net[105]
        for index, side in enumerate(SIDES):
            traces = [pair[index] for pair in pairs]
            if stage == "rehearsal":
                curves[group, side].update(row.index(1) for row in traces if 1 in row)
            longest = max((len(run) for row in traces for run in row.split(b"\0")), default=0)
            episodes = [row.count(b"\0\1") for row in traces]
            result = [sum(map(sum, traces)), longest, sum(episodes), sum(r.count(b"\1\0") for r in traces),
                      sum(n > 1 for n in episodes), sum(r[-1] for r in traces)]
            assert result == list(map(int, duration[*key, side])), (key, side)
    for key in sorted(totals):
        print(*key, "net", [totals[key][t] for t in TICKS], "seeds with reversal", reversals[key])
    print("Verified 20,480 old histories, 720 window rows and 240 duration rows.")
    counts = Counter()
    points = []
    for tick in range(513):
        for key, curve in curves.items():
            counts[key] += curve[tick]
        points.append([tick, *(counts[group, side] for group in ("old", "new") for side in SIDES)])
    return points


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    import sys

    points = recount()
    path = HERE / "curve.csv"
    if sys.argv[1:] == ["--write-curve"]:
        with path.open("w", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(["tick", "old_left", "old_right", "new_left", "new_right"])
            writer.writerows(points)
    with path.open() as fp:
        reader = csv.reader(fp)
        assert next(reader) == ["tick", "old_left", "old_right", "new_left", "new_right"]
        assert [list(map(int, row)) for row in reader] == points
    print("Verified 513 cumulative curve points.")
