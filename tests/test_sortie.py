"""Continuous pilot/sortie integration: flight lessons, records and combat options."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from skyweave.core import bvr_duel, wvr_tactics
from skyweave.core.airman import Airman, Command, FEATURES, OPTIONS, make_airman
from skyweave.core.sortie import Sortie
from skyweave.replay.sortie import Console, export, page, render_video


def _state():
    from skyweave.core.state import AircraftState

    return AircraftState(
        "blue-1", "blue",
        np.array([0.0, 0.0, -4000.0]),
        np.array([220.0, 0.0, 0.0]),
    )


class _Expert:
    def __init__(self, answer: int):
        self.answer = answer
        self.resets = 0
        self.calls = []

    def reset(self):
        self.resets += 1

    def decide(self, observation, *, time_s):
        self.calls.append((observation.copy(), time_s))
        return self.answer


def _zeros(phase: str) -> np.ndarray:
    return np.zeros(len(FEATURES[phase]), dtype=np.float32)


def _rules_observation(phase: str, **values: float) -> np.ndarray:
    observation = _zeros(phase)
    names = FEATURES[phase]
    for name, value in values.items():
        observation[names.index(name)] = value
    return observation


def test_airman_vector_hold_auto_command_stream_and_reset():
    bvr, wvr = _Expert(0), _Expert(1)
    pilot = Airman(bvr, wvr, "test")
    own = _state()

    pilot.submit(Command(1, 0.0, 0.0, "vector", 90.0, 4400.0, 240.0))
    first = pilot.decide("wvr", _zeros("wvr"), own, 0.0)
    assert first.mode == "vector" and first.version == 1
    assert first.option is None and first.target is not None
    assert first.target.heading_rad == pytest.approx(math.pi / 2)
    assert first.receipts == [
        {"version": 1, "mode": "vector", "outcome": "applied", "issued_s": 0.0, "received_s": 0.0}
    ]
    assert wvr.calls == []

    pilot.submit(Command(2, 0.5, 0.5, "hold"))
    held = pilot.decide("wvr", _zeros("wvr"), own, 0.5)
    assert held.mode == "hold" and held.version == 2
    assert held.target is not None and held.target.altitude_m == pytest.approx(4000.0)
    assert held.receipts[0]["outcome"] == "cancelled"

    pilot.submit(Command(3, 1.0, 1.0, "auto"))
    resumed = pilot.decide("wvr", _zeros("wvr"), own, 1.0)
    assert resumed.mode == "auto" and resumed.version == 3 and resumed.option == 1
    assert resumed.receipts[0]["outcome"] == "resumed"
    assert len(wvr.calls) == 1
    assert not wvr.calls[0][0].any()

    with pytest.raises(ValueError, match="Conflicting mode"):
        pilot.submit(Command(3, 1.0, 2.0, "hold"))
    with pytest.raises(ValueError, match="processed"):
        pilot.submit(Command(4, 1.0, 1.0, "auto"))

    pilot.reset()
    assert pilot.modes == {0: "auto"}
    assert bvr.resets == wvr.resets == 1
    fresh = pilot.decide("bvr", _zeros("bvr"), own, 0.0)
    assert fresh.version == 0 and fresh.option == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "manual"},
        {"mode": "vector"},
        {"mode": "vector", "heading_deg": 10.0, "altitude_m": 4000.0, "speed_mps": float("nan")},
        {"mode": "vector", "heading_deg": 361.0, "altitude_m": 4000.0, "speed_mps": 220.0},
        {"mode": "vector", "heading_deg": 0.0, "altitude_m": 100.0, "speed_mps": 220.0},
        {"mode": "auto", "heading_deg": 0.0, "altitude_m": 4000.0, "speed_mps": 220.0},
    ],
)
def test_command_validation(kwargs):
    with pytest.raises(ValueError):
        Command(1, 0.0, 1.0, **kwargs).delivery()


def test_rules_use_only_observation_names_for_bvr_and_wvr(tmp_path):
    bvr = make_airman("rules", directory=Path("/nonexistent"))
    assert make_airman("auto", directory=tmp_path).name == "rules"
    with pytest.raises(FileNotFoundError, match="paired"):
        make_airman("ppo", directory=tmp_path)
    assert bvr.name == "rules"
    assert bvr.experts["bvr"].decide(
        _rules_observation("bvr", duel_own_supported=1.0), time_s=0.0
    ) == bvr_duel.OPTION_CRANK_LEFT
    assert bvr.experts["bvr"].decide(
        _rules_observation("bvr", duel_launch_ready=1.0), time_s=0.0
    ) == bvr_duel.OPTION_LAUNCH_INTERCEPT
    assert bvr.experts["bvr"].decide(_zeros("bvr"), time_s=0.0) == bvr_duel.OPTION_PRESS_DRY

    assert bvr.experts["wvr"].decide(_zeros("wvr"), time_s=0.0) == wvr_tactics.OPTION_SEARCH
    assert bvr.experts["wvr"].decide(
        _rules_observation("wvr", visual_contact=1.0, engagement_active=1.0), time_s=0.0
    ) == wvr_tactics.OPTION_LEAD
    assert bvr.experts["wvr"].decide(
        _rules_observation("wvr", visual_contact=1.0), time_s=0.0
    ) == wvr_tactics.OPTION_PURE
    with pytest.raises(ValueError, match="ppo"):
        make_airman("missing")


def test_rules_sortie_runs_wvr_bvr_and_bvr_to_wvr_handoff():
    visual = Sortie(make_airman("rules"), make_airman("rules"), seed=42, start="visual")
    visual_result = visual.run()
    assert visual_result["summary"]["result"] == "mutual"
    assert visual_result["summary"]["steps"] == 104
    assert all(frame["phase"] == "wvr" for frame in visual_result["frames"])
    assert all(
        current["time_s"] > previous["time_s"]
        for previous, current in zip(visual.frames, visual.frames[1:])
    )

    bvr = Sortie(make_airman("rules"), make_airman("rules"), seed=1, start="standard")
    bvr_result = bvr.run()
    assert bvr_result["summary"]["result"] == "blue_win"
    assert bvr_result["summary"]["handoff_s"] is None
    assert all(frame["phase"] == "bvr" for frame in bvr_result["frames"])

    handoff = Sortie(make_airman("rules"), make_airman("rules"), seed=0, start="standard")
    assert handoff.wvr.max_time_s == 300.0
    handoff_result = handoff.run()
    summary = handoff_result["summary"]
    assert summary["handoff_s"] == 170.0
    assert summary["phase"] == "wvr"
    assert summary["result"] == "blue_win" and summary["reason"] == "gun_hit"
    phases = [frame["phase"] for frame in handoff_result["frames"]]
    first_wvr = phases.index("wvr")
    assert set(phases[:first_wvr]) == {"bvr"} and set(phases[first_wvr:]) == {"wvr"}
    transition = handoff_result["frames"][first_wvr]
    previous = handoff_result["frames"][first_wvr - 1]
    assert transition["time_s"] == summary["handoff_s"]
    assert transition["time_s"] > previous["time_s"]
    # The merge continues from the BVR state instead of sampling a new WVR start.
    assert transition["range_km"] < previous["range_km"] + 1.0


def test_vector_navigation_in_sortie_keeps_recording_and_disables_blue_gun():
    flight = Sortie(make_airman("rules"), make_airman("rules"), seed=42, start="visual")
    flight.submit(Command(1, 0.0, 0.0, "vector", 0.0, 4200.0, 230.0))
    frame = None
    for _ in range(6):
        frame = flight.step()
        if frame["decision"]["mode"] == "vector":
            assert "blue_fired" not in frame["decision"]["events"]
    assert frame is not None and frame["decision"]["mode"] == "vector"
    assert frame["decision"]["version"] == 1
    assert frame["decision"]["executed"] == "vector"
    assert frame["blue"]["altitude_m"] > 4000.0


def test_sortie_export_console_and_self_contained_page(tmp_path):
    flight = Sortie(make_airman("rules"), make_airman("rules"), seed=42, start="visual")
    console = Console(flight, [], tmp_path)
    first = console.update({"step": 0})
    assert first["frame"]["time_s"] == 0.5
    assert first["summary"]["steps"] == 1
    with pytest.raises(ValueError, match="进度"):
        console.update({"step": 0})
    command = console.update({"step": 1, "command": {"mode": "hold"}})
    assert command["frame"]["decision"]["mode"] == "hold"
    reset = console.update({"step": 2, "reset": True})
    assert reset["summary"]["steps"] == 0
    assert reset["frame"]["time_s"] == 0.0

    export(flight, tmp_path)
    report = json.loads((tmp_path / "flight.json").read_text())
    assert report["summary"] == flight.summary()
    assert len(report["frames"]) == len(flight.frames)
    html = (tmp_path / "replay.html").read_text()
    assert "/*REPORT*/" not in html
    assert "flight.json" not in html and "http" not in html.lower()
    assert page({"summary": {"x": "</script>"}, "frames": []}).find("\\u003c/script>") != -1


def test_sortie_rejects_invalid_constructor_and_closed_state(tmp_path):
    pilot = make_airman("rules")
    with pytest.raises(ValueError, match="own pilot"):
        Sortie(pilot, pilot)
    with pytest.raises(ValueError, match="Invalid start"):
        Sortie(make_airman("rules"), make_airman("rules"), start="unknown")
    with pytest.raises(ValueError, match="Invalid start"):
        Sortie(make_airman("rules"), make_airman("rules"), seed=-1)

    flight = Sortie(make_airman("rules"), make_airman("rules"), seed=42, start="visual")
    flight.run()
    with pytest.raises(RuntimeError, match="finished"):
        flight.submit(Command(1, 0.0, 0.0, "auto"))
    with pytest.raises(RuntimeError, match="Reset"):
        flight.step()


def test_sortie_renders_directly_to_mp4_without_html(tmp_path):
    flight = Sortie(make_airman("rules"), make_airman("rules"), seed=42, start="visual")
    flight.run()
    output = tmp_path / "validation.mp4"
    report = render_video(flight, output, width=1280, height=720, fps=2)
    assert output.is_file() and output.stat().st_size > 10_000
    assert output.read_bytes()[4:8] == b"ftyp"
    assert report["duration_s"] >= flight.time_s
    assert report["duration_s"] <= flight.time_s + 0.5
    assert report["result"] == flight.result and report["phase"] == "wvr"
    assert list(tmp_path.iterdir()) == [output]
    with pytest.raises(ValueError, match="even fps"):
        render_video(flight, tmp_path / "bad.mp4", fps=3)


def test_continuous_bfm_pilot_plugs_into_airman_and_sortie():
    from skyweave.core.wvr_bfm import LOCAL_OBSERVATION_NAMES

    class Continuous:
        continuous = True
        observation_names = LOCAL_OBSERVATION_NAMES

        def reset(self):
            pass

        def decide(self, observation, *, time_s):
            assert observation.shape == (31,)
            return np.array([0.1, -0.1, 0.2], dtype=np.float32)

    pilot = Airman(_Expert(0), Continuous(), "bfm_test")
    flight = Sortie(pilot, make_airman("rules"), seed=42, start="visual")
    frame = flight.step()
    assert frame["decision"]["mode"] == "auto"
    assert frame["decision"]["requested"] == "CONTINUOUS_BFM"
    assert frame["decision"]["executed"] == "CONTINUOUS_BFM"
