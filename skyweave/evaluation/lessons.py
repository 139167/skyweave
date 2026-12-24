"""Flight lessons, combat evaluations and replay records for a continuous Pilot."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..core.airman import Airman, Command, make_airman
from ..core.geometry import wrap_angle
from ..core.sortie import Sortie
from ..replay.sortie import export

TOLERANCES = {"heading_deg": 2.0, "altitude_m": 50.0, "speed_mps": 5.0}
DWELL = 4


class _PassiveExpert:
    def __init__(self, option: int):
        self.option = option

    def reset(self) -> None:
        pass

    def decide(self, observation, *, time_s: float) -> int:
        return self.option


def _passive_airman() -> Airman:
    from ..core import bvr_duel, wvr_tactics

    return Airman(
        _PassiveExpert(bvr_duel.OPTION_PRESS_DRY),
        _PassiveExpert(wvr_tactics.OPTION_SEARCH),
        "passive",
    )


def _error(target: Command, state) -> dict[str, float]:
    return {
        "heading_deg": math.degrees(wrap_angle(math.radians(target.heading_deg) - state.yaw_rad)),
        "altitude_m": target.altitude_m - state.altitude_m,
        "speed_mps": target.speed_mps - state.speed_mps,
    }


def _inside(error: dict[str, float]) -> bool:
    return all(abs(error[key]) <= TOLERANCES[key] for key in TOLERANCES)


def _record(flight: Sortie, directory: Path) -> str:
    export(flight, directory)
    return str(directory / "replay.html")


def _control_lesson(output: Path, policy: str, weights: Path, seed: int) -> dict:
    flight = Sortie(make_airman(policy, weights), _passive_airman(), seed=seed, start="visual")
    own = flight.aircraft[0]
    target = Command(
        version=1,
        issued_s=0.0,
        received_s=0.0,
        mode="vector",
        heading_deg=(math.degrees(own.yaw_rad) + 20.0) % 360.0,
        altitude_m=min(15000.0, own.altitude_m + 200.0),
        speed_mps=min(380.0, max(100.0, own.speed_mps + 10.0)),
    )
    flight.submit(target)
    run = 0
    stable_s = None
    error = None
    for _ in range(240):
        if flight.result is not None:
            break
        flight.step()
        error = _error(target, flight.aircraft[0])
        run = run + 1 if _inside(error) else 0
        if run >= DWELL:
            stable_s = flight.time_s
            break
    directory = output / "01_flight_controls"
    return {
        "name": "flight_controls",
        "status": "stable" if stable_s is not None else "unstable",
        "completed": stable_s is not None,
        "stable_s": stable_s,
        "time_s": flight.time_s,
        "steps": len(flight.frames) - 1,
        "target": {
            "heading_deg": target.heading_deg,
            "altitude_m": target.altitude_m,
            "speed_mps": target.speed_mps,
        },
        "final_error": error,
        "tolerances": dict(TOLERANCES),
        "record": _record(flight, directory),
    }


def _combat_lesson(
    name: str,
    directory: Path,
    *,
    policy: str,
    opponent: str,
    weights: Path,
    seed: int,
    start: str,
    require_handoff: bool = False,
) -> dict:
    flight = Sortie(
        make_airman(policy, weights),
        make_airman(opponent, weights),
        seed=seed,
        start=start,
    )
    flight.run()
    summary = flight.summary()
    return {
        "name": name,
        **summary,
        "completed": summary["result"] is not None,
        "handoff_observed": summary["handoff_s"] is not None,
        "handoff_required": require_handoff,
        "record": _record(flight, directory),
    }


def run_pilot_lessons(
    output: Path,
    *,
    policy: str = "auto",
    opponent: str = "auto",
    weights: Path = Path("artifacts"),
    seed: int = 42,
) -> dict:
    """Run the flight lesson and three continuous-air-combat checks.

    The control lesson is deterministic: change heading, altitude and speed by
    a small step and require four consecutive samples within tolerance. Combat
    lessons preserve the full sortie record, including the BVR-to-WVR handoff.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    control = _control_lesson(output, policy, Path(weights), seed)
    wvr = _combat_lesson(
        "wvr_dogfight",
        output / "02_wvr_dogfight",
        policy=policy,
        opponent=opponent,
        weights=Path(weights),
        seed=seed,
        start="visual",
    )
    bvr = _combat_lesson(
        "bvr_engagement",
        output / "03_bvr_engagement",
        policy=policy,
        opponent=opponent,
        weights=Path(weights),
        seed=1,
        start="standard",
    )
    handoff = _combat_lesson(
        "bvr_to_wvr_sortie",
        output / "04_bvr_to_wvr_sortie",
        policy=policy,
        opponent=opponent,
        weights=Path(weights),
        seed=0,
        start="standard",
        require_handoff=True,
    )
    lessons = [control, wvr, bvr, handoff]
    report = {
        "protocol": "pilot_lessons_v1",
        "policy": policy,
        "opponent": opponent,
        "weights": str(weights),
        "seed": seed,
        "all_completed": all(lesson["completed"] for lesson in lessons),
        "control_passed": control["completed"],
        "handoff_observed": handoff["handoff_observed"],
        "results": {
            lesson["name"]: lesson.get("result")
            for lesson in lessons[1:]
        },
        "lessons": lessons,
    }
    (output / "lessons.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return report
