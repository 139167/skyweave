"""Publish compact 0035 evidence and the figure data, using only the standard library."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = {"main": range(103300, 103303), "extra": range(104300, 104310), "new": range(105300, 105310)}
STAGES = ("before", "head_only", "fine_tune", "rehearsal")


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    left, right = Counter(), Counter()
    with (out / "first.csv").open("w", newline="") as first, \
         (out / "pairs.csv").open("w", newline="") as pairs, \
         (out / "sources.csv").open("w", newline="") as sources:
        times = csv.writer(first, lineterminator="\n")
        contrasts = csv.writer(pairs, lineterminator="\n")
        provenance = csv.writer(sources, lineterminator="\n")
        provenance.writerow(["group", "seed", "stage", "weights_sha256", "archive_sha256", "timing_sha256"])
        fields = ["pairs", "excluded", "left_immediate", "right_immediate", "left_only",
                  "right_only", "neither", "both", "earlier", "same", "later", "net"]
        contrasts.writerow(["group", "seed", "stage", "contrast", *fields])
        histories = [format(i, "07b").translate(str.maketrans("01", "12")) for i in range(128)]
        times.writerow(["group", "seed", "stage", "lead", "spacing", "gap", *histories])
        for group, seeds in GROUPS.items():
            raw = (root / group / "timing.json").read_bytes()
            report = json.loads(raw)
            if (report["protocol"] != "order_timing_v1" or report["histories"] != histories
                    or not report["verification"]["scores_verified"] or report["horizon"] != 128
                    or [t["seed"] for t in report["trials"]] != list(seeds)):
                raise ValueError(f"Unexpected protocol or seeds for {group}")
            for trial in report["trials"]:
                for method in STAGES:
                    key = (group, trial["seed"], method)
                    stage = trial["stages"][method]
                    provenance.writerow([*key, stage["weights_sha256"], report["archive_sha256"],
                                         hashlib.sha256(raw).hexdigest()])
                    for name, row in stage["contrasts"].items():
                        contrasts.writerow([*key, name, *(row[field] for field in fields)])
                    for setting, ticks in zip(report["settings"], stage["first_errors"], strict=True):
                        times.writerow([*key, *setting, *ticks])
                        if group == "new" and method == "rehearsal":
                            lead, spacing, gap = setting
                            if (lead, gap) in ((137, 0), (9, 128)):
                                if 0 in ticks:
                                    raise ValueError("Figure requires zero immediate errors in both arms")
                                (left if lead == 137 else right).update(t for t in ticks if t is not None)
    with (out / "curve.csv").open("w", newline="") as curve:
        writer = csv.writer(curve, lineterminator="\n")
        writer.writerow(["tick", "left", "right", "difference"])
        a = b = 0
        for tick in range(129):
            a += left[tick]
            b += right[tick]
            writer.writerow([tick, a, b, b - a])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[2] / "runs/validation/0035")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.root, args.out)
