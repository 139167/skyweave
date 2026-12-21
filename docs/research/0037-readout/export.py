"""Export lossless paired observations after checking the 0036 weight identities."""

import argparse
import csv
import json
import lzma
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def export(path, out):
    report = json.loads(path.read_bytes())
    with (HERE.parent / "0036-windows/sources.csv").open() as fp:
        sources = {int(r["seed"]): r for r in csv.DictReader(fp)
                   if r["group"] == "new" and r["stage"] == "rehearsal"}
    if (report["protocol"] != "order_readout_v1" or report["last_events"] != [1, 2]
            or not report["verification"]["scores_verified"]
            or [t["seed"] for t in report["trials"]] != list(range(106300, 106320))):
        raise ValueError("Unexpected report or seeds")
    for trial in report["trials"]:
        original = sources[trial["seed"]]
        if (trial["weights_sha256"] != original["weights_sha256"]
                or report["archive_sha256"] != original["archive_sha256"]):
            raise ValueError("Source differs from 0036")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as table, lzma.open(
        out / "observations.csv.xz", "wt", newline="", preset=6
    ) as data:
        summary = csv.writer(table, lineterminator="\n")
        rows = csv.writer(data, lineterminator="\n")
        fields = list(report["trials"][0]["ticks"]["0"]["summary"])
        summary.writerow(["seed", "tick", *fields])
        methods = ["original", "threshold", "nearest"]
        rows.writerow(["seed", "tick", "spacing", "side", "prefix", "last",
                       "state_hex", "logit0", "logit1", *methods])
        for trial in report["trials"]:
            for tick, block in trial["ticks"].items():
                key = [trial["seed"], tick]
                summary.writerow([*key, *(block["summary"][f] for f in fields)])
                for i, pair in enumerate(report["pair_keys"]):
                    for j, last in enumerate(report["last_events"]):
                        state = struct.pack("<16f", *block["states"][i][j]).hex()
                        rows.writerow([*key, *pair, last, state,
                                       *block["logits"][i][j], *(int(block[m][i][j]) for m in methods)])

    focus = [trial["ticks"] for trial in report["trials"]
             if trial["seed"] in (106306, 106312, 106313, 106315, 106319)]
    with (out / "curve.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["tick", *methods])
        for t in report["ticks"]:
            writer.writerow([t, *(sum(r[str(t)]["summary"][m] for r in focus) for m in methods)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE.parents[2] / "runs/validation/0037/diagnosis.json")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.report, args.out)
