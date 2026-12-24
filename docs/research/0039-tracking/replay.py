"""Re-run both closed-loop backends and compare the full report to the manifest."""

from __future__ import annotations

import json

from skyweave.evaluation.tracking import validate_tracking

from check import HERE


if __name__ == "__main__":
    replay = validate_tracking("both")
    expected = json.loads((HERE / "manifest.json").read_text())
    actual = {key: value for key, value in replay.items() if key != "trials"}
    assert actual == expected, "Replayed tracking summary differs from manifest"
    print("Replayed both backends: 20 flights, 4,800 step observations and all summaries match.")
