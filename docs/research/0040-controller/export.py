"""Export 0040 both-backend records with the shared lossless format."""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


if __name__ == "__main__":
    source = ROOT / "runs/validation/0040/tracking-both.json"
    exporter = HERE.parent / "0039-tracking/export.py"
    spec = importlib.util.spec_from_file_location("order_tracking_export", exporter)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.export(source, HERE)
