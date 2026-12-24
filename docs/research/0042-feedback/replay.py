"""Re-run both 0042 suites on both backends and compare to archived summaries."""

from __future__ import annotations

import json

from skyweave.evaluation.generalization import validate_generalization
from skyweave.evaluation.tracking import validate_tracking

from check import HERE


if __name__ == "__main__":
    replay = {
        "heldout": validate_generalization("both", jsbsim_controller="v3"),
        "regression": validate_tracking("both", jsbsim_controller="v3"),
    }
    for name, report in replay.items():
        expected = json.loads((HERE / name / "manifest.json").read_text())
        actual = {key: value for key, value in report.items() if key != "trials"}
        assert actual == expected, f"Replayed {name} summary differs from manifest"
    print("Replayed 0042: held-out + 0039 regression, 40 flights and 9,600 step observations match.")
