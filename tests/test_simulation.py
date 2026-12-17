from __future__ import annotations

import json
from pathlib import Path

import pytest

from skyweave.core.simulation import SCENARIOS, run_episode


def test_kinematic_episode_is_deterministic_and_writes_trace(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    first = run_episode(
        SCENARIOS["bvr"],
        backend="kinematic",
        steps=3,
        trace_path=trace_path,
    )
    second = run_episode(SCENARIOS["bvr"], backend="kinematic", steps=3)

    assert len(first.traces) == 3
    assert first.backend == "3dof"
    assert first.time_s == pytest.approx(3.0)
    assert first.final_own.position_ned_m.tolist() == pytest.approx(
        second.final_own.position_ned_m.tolist()
    )
    lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    record = json.loads(lines[0])
    assert record["routing"]["selected_skill"] == "BVR"
    assert record["proposal"]["rationale"]


def test_emergency_scenario_routes_and_recovers() -> None:
    result = run_episode(SCENARIOS["emergency"], backend="kinematic", steps=2)
    assert result.traces[0].routing["selected_skill"] == "EMERGENCY"
    assert result.final_own.alive


def test_jsbsim_f16_backend_smoke() -> None:
    pytest.importorskip("jsbsim")
    result = run_episode(SCENARIOS["wvr"], backend="jsbsim", steps=2)
    assert result.backend == "6dof"
    assert len(result.traces) == 2
    assert result.time_s > 0.0
    assert result.final_own.alive
    assert result.final_own.altitude_m > 100.0

