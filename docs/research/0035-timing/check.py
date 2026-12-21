"""Recount all published pairs from first-error ticks without PyTorch or model files."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(newline="") as stream:
        yield from csv.reader(stream)


def recount():
    records = rows("first.csv")
    header = next(records)
    data = defaultdict(dict)
    for group, seed, stage, lead, spacing, gap, *times in records:
        assert len(times) == 128 and all(t == "" or 0 <= int(t) <= 128 for t in times)
        settings = data[group, seed, stage]
        key = int(lead), int(spacing), int(gap)
        assert key not in settings
        settings[key] = [int(t) if t else 129 for t in times]
    assert len(set(header[6:])) == 128 and len(data) == 92
    assert all(len(block) == 8 for block in data.values())
    pairs = rows("pairs.csv")
    fields = next(pairs)[4:]
    totals = defaultdict(Counter)
    seen = set()
    curves = [Counter(), Counter()]
    for group, seed, stage, name, *values in pairs:
        key = group, seed, stage
        assert (*key, name) not in seen
        seen.add((*key, name))
        block = data[key]
        counts = Counter()
        for i in range(2):
            s, g = i * 3, i * 128
            start, end = {
                "move_gap": ((137, s, 0), (9, s, 128)),
                "move_spacing": ((24, 0, g), (9, 3, g)),
                "lead_128": ((9, s, 0), (137, s, 0)),
                "lead_15": ((9, 0, g), (24, 0, g)),
                "insert_gap": ((9, s, 0), (9, s, 128)),
                "insert_spacing": ((9, 0, g), (9, 3, g)),
            }[name]
            for a, b in zip(block[start], block[end], strict=True):
                counts["pairs"] += 1
                counts["left_immediate"] += a == 0
                counts["right_immediate"] += b == 0
                if min(a, b) == 0:
                    counts["excluded"] += 1
                    continue
                counts["net"] += int(b <= 128) - int(a <= 128)
                counts[{(False, False): "neither", (True, False): "left_only",
                        (False, True): "right_only", (True, True): "both"}[a < 129, b < 129]] += 1
                if max(a, b) < 129:
                    counts["earlier"] += b < a
                    counts["same"] += b == a
                    counts["later"] += b > a
                if (group, stage, name) == ("new", "rehearsal", "move_gap"):
                    curves[0][a] += 1
                    curves[1][b] += 1
        assert [counts[k] for k in fields] == list(map(int, values)), (key, name)
        counts["positive"] = int(counts["net"] > 0)
        counts["zero"] = int(counts["net"] == 0)
        counts["negative"] = int(counts["net"] < 0)
        totals[group, stage, name].update(counts)
    assert len(seen) == 92 * 6
    curve = rows("curve.csv")
    next(curve)
    for t, row in zip(range(129), curve, strict=True):
        a, b = (sum(c[i] for i in range(t + 1)) for c in curves)
        assert list(map(int, row)) == [t, a, b, b - a]
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    for (group, stage, name), counts in recount().items():
        if stage == "rehearsal" or name == "move_gap":
            print(group, stage, name, dict(counts))
