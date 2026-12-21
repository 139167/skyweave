"""Export compact episode records and window scores from verified 0036 reports."""

import argparse
import csv
import hashlib
import json
from contextlib import ExitStack
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    histories = ["".join(digits) for digits in product("12", repeat=7)]
    keys = [[s, h] for s in (0, 3) for h in histories]
    with ExitStack() as stack:
        def table(name, fields):
            fp = stack.enter_context((out / name).open("w", newline="", encoding="utf-8"))
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(["group", "seed", "stage", *fields])
            return writer

        sources = table("sources.csv", ["weights_sha256", "archive_sha256", "windows_sha256"])
        episodes = table("episodes.csv", ["side", "spacing", *histories])
        duration_fields = ["wrong_ticks", "longest", "episodes", "recoveries", "relapses", "censored"]
        duration = table("duration.csv", ["side", *duration_fields])
        base_fields = ["pairs", "left_immediate", "right_immediate", "excluded"]
        window_fields = ["left", "right", "left_only", "right_only", "both", "neither",
                         "net", "left_at_tick", "right_at_tick"]
        windows = table("windows.csv", ["tick", *base_fields, *window_fields])
        for group, seeds in (("old", range(105300, 105310)), ("new", range(106300, 106320))):
            raw = (root / group / "windows.json").read_bytes()
            report = json.loads(raw)
            if (report["protocol"] != "order_windows_v1" or not report["verification"]["scores_verified"]
                    or report["pair_keys"] != keys or report["windows"] != [24, 96, 105, 128, 256, 512]
                    or [t["seed"] for t in report["trials"]] != list(seeds)):
                raise ValueError(f"Unexpected exam or seeds for {group}")
            for trial in report["trials"]:
                for method in ("before", "head_only", "fine_tune", "rehearsal"):
                    key = [group, trial["seed"], method]
                    stage = trial["stages"][method]
                    sources.writerow([*key, stage["weights_sha256"], report["archive_sha256"],
                                      hashlib.sha256(raw).hexdigest()])
                    for tick, row in stage["windows"].items():
                        windows.writerow([*key, tick, *(stage[k] for k in base_fields),
                                          *(row[k] for k in window_fields)])
                    for side in ("left", "right"):
                        duration.writerow([*key, side, *(stage["duration"][side][k] for k in duration_fields)])
                        times = [" ".join(f"{a}-{b}" for a, b in r) for r in stage["intervals"][side]]
                        episodes.writerow([*key, side, 0, *times[:128]])
                        episodes.writerow([*key, side, 3, *times[128:]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[2] / "runs/validation/0036")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.root, args.out)
