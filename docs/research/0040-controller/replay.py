"""Re-run both backends with JSBSim v2 and compare all summaries to the archive."""

from __future__ import annotations

import json

from skyweave.evaluation.tracking import validate_tracking

from check import HERE


if __name__ == "__main__":
    replay = validate_tracking("both", jsbsim_controller="v2")
    expected = json.loads((HERE / "manifest.json").read_text())
    actual = {key: value for key, value in replay.items() if key != "trials"}
    assert actual == expected, "Replayed tracking summary differs from manifest"
    print("Replayed 0040: 20 flights and 4,800 step observations match the archive.")
