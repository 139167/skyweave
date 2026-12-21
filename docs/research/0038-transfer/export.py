"""Compact a regraded local 0038 report without rounding scores or states."""

import argparse
import csv
import hashlib
import json
import lzma
import struct
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / "runs/validation/0038"


def export(base, out):
    report = json.loads((base / "transfer.json").read_bytes())
    raw = (base / "retention.json").read_bytes()
    archive = json.loads(raw)
    if (report["protocol"] != "order_transfer_v1" or report["last_events"] != [1, 2]
            or report["archive_sha256"] != hashlib.sha256(raw).hexdigest()
            or report["verification"] != {"runs": 20, "stages": 80, "same_source": True,
                                           "scores_verified": True}):
        raise ValueError("Unexpected protocol or unverified source")
    manifest = {k: v for k, v in report.items() if k not in ("trials", "pair_keys")}
    manifest["versions"] = archive["versions"]
    manifest["trials"] = []
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as table, lzma.open(
        out / "observations.csv.xz", "wt", newline=""
    ) as data:
        summary = csv.writer(table, lineterminator="\n")
        rows = csv.writer(data, lineterminator="\n")
        fields = list(report["trials"][0]["ticks"]["512"]["summary"])
        summary.writerow(["seed", "tick", *fields])
        methods = ["original", "threshold", "nearest"]
        rows.writerow(["seed", "tick", "spacing", "side", "prefix", "last",
                       "state_hex", "logit0", "logit1", *methods, "fixed"])
        for seed, trial, source in zip(range(107300, 107320), report["trials"],
                                       archive["trials"], strict=True):
            weights = {k: v["weights_sha256"] for k, v in source["stages"].items()}
            if (trial["seed"] != seed or source["seed"] != seed
                    or trial["weights_sha256"] != weights["rehearsal"]):
                raise ValueError(f"Trial mismatch at {seed}")
            manifest["trials"].append({**{k: v for k, v in trial.items() if k != "ticks"},
                                       "weights_sha256": weights})
            for tick, block in trial["ticks"].items():
                key = [seed, tick]
                summary.writerow([*key, *(block["summary"].get(f) for f in fields)])
                for i, pair in enumerate(report["pair_keys"]):
                    for j, last in enumerate(report["last_events"]):
                        state = struct.pack("<16f", *block["states"][i][j]).hex()
                        fixed = int(block["fixed"][i][j]) if "fixed" in block else None
                        rows.writerow([*key, *pair, last, state, *block["logits"][i][j],
                                       *(int(block[m][i][j]) for m in methods), fixed])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    export(args.base, args.out)
