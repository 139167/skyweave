"""Re-run held-out orders on both backends and compare summaries to the archive."""

from __future__ import annotations

import json

from skyweave.evaluation.generalization import validate_generalization

from check import HERE


if __name__ == "__main__":
    replay = validate_generalization("both", jsbsim_controller="v2")
    expected = json.loads((HERE / "manifest.json").read_text())
    actual = {key: value for key, value in replay.items() if key != "trials"}
    assert actual == expected, "Replayed held-out summary differs from manifest"
    print("Replayed 0041: 20 flights and 4,800 held-out step observations match the archive.")
