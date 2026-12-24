"""Export held-out and 0039 regression reports for 0042."""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


if __name__ == "__main__":
    exporter = HERE.parent / "0039-tracking/export.py"
    spec = importlib.util.spec_from_file_location("order_tracking_export", exporter)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.export(ROOT / "runs/validation/0042/generalization.json", HERE / "heldout")
    module.export(ROOT / "runs/validation/0042/tracking.json", HERE / "regression")
