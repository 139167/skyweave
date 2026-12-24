"""Run the standalone tracking recount against the 0041 held-out archive."""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKER = HERE.parent / "0039-tracking/check.py"


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    spec = importlib.util.spec_from_file_location("order_tracking_check", CHECKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = HERE
    module.check()
