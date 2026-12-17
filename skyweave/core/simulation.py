"""Scenario definitions, world stepping and interpretable pilot execution."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .concepts import (
    SensorPicture,
    TacticalConcepts,
    TacticalConfig,
    build_sensor_picture,
    extract_concepts,
)
from .decision import DecisionTrace, FlightTarget, MissionContext
from .fdm import FlightDynamicsBackend, make_backend
from .geometry import forward_vector, wrap_angle
from .router import RuleBasedRouter
from .skills import SkillLibrary
from .state import AircraftState


@dataclass(frozen=True)
class TargetBehavior:
    heading_rad: float | None = None
    altitude_m: float | None = None
    speed_mps: float | None = None


@dataclass
class Scenario:
    name: str
    own: AircraftState
    target: AircraftState
    mission: MissionContext
    tactical: TacticalConfig = field(default_factory=TacticalConfig)
    decision_interval_s: float = 0.5
    max_time_s: float = 300.0
    objective: str = "intercept"
    target_behavior: TargetBehavior = field(default_factory=TargetBehavior)
    external_missile_inbound: bool = False
    external_rwr_warning: bool | None = None


@dataclass(frozen=True)
class WorldStep:
    time_s: float
    own: AircraftState
    target: AircraftState
    concepts: TacticalConcepts
    terminal: bool
    termination_reason: str | None


class AirCombatWorld:
    def __init__(
        self,
        scenario: Scenario,
        *,
        own_backend: str = "kinematic",
        target_backend: str = "kinematic",
    ) -> None:
        self.scenario = scenario
        self.own_fdm: FlightDynamicsBackend = make_backend(own_backend)
        self.target_fdm: FlightDynamicsBackend = make_backend(target_backend)
        self.own = scenario.own.copy()
        self.target = scenario.target.copy()
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason: str | None = None
        self._reset_called = False

    @property
    def own_fidelity(self) -> str:
        return self.own_fdm.fidelity

    def reset(self) -> None:
        self.own = self.own_fdm.reset(self.scenario.own.copy())
        self.target = self.target_fdm.reset(self.scenario.target.copy())
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        self._reset_called = True

    def sensor_picture(self) -> SensorPicture:
        return build_sensor_picture(
            self.own,
            self.target,
            self.scenario.tactical,
            external_missile_inbound=self.scenario.external_missile_inbound,
            external_rwr_warning=self.scenario.external_rwr_warning,
        )

    def concepts(self) -> TacticalConcepts:
        return extract_concepts(
            self.own,
            self.target,
            self.scenario.tactical,
            self.sensor_picture(),
        )

    def step(
        self,
        own_target: FlightTarget,
        target_target: FlightTarget | None = None,
        *,
        dt: float | None = None,
    ) -> WorldStep:
        if not self._reset_called:
            self.reset()
        if self.done:
            raise RuntimeError("Cannot step a terminal environment. Call reset() first.")

        step_dt = dt if dt is not None else self.scenario.decision_interval_s
        if target_target is None:
            behavior = self.scenario.target_behavior
            target_target = FlightTarget(
                heading_rad=(
                    behavior.heading_rad
                    if behavior.heading_rad is not None
                    else self.target.heading_rad
                ),
                altitude_m=(
                    behavior.altitude_m
                    if behavior.altitude_m is not None
                    else self.target.altitude_m
                ),
                speed_mps=(
                    behavior.speed_mps
                    if behavior.speed_mps is not None
                    else self.target.speed_mps
                ),
            )

        self.own = self.own_fdm.step(self.own, own_target.normalized(), step_dt)
        self.target = self.target_fdm.step(self.target, target_target.normalized(), step_dt)
        self.time_s += step_dt
        self.step_count += 1

        self._check_termination()
        concepts = self.concepts()
        if (
            self.scenario.objective == "wvr_guns"
            and concepts.within_gun_envelope
            and not self.done
        ):
            self._terminate("gun_envelope_reached")

        return WorldStep(
            time_s=self.time_s,
            own=self.own,
            target=self.target,
            concepts=concepts,
            terminal=self.done,
            termination_reason=self.termination_reason,
        )

    def _terminate(self, reason: str) -> None:
        self.done = True
        self.termination_reason = reason

    def _check_termination(self) -> None:
        min_alt = self.scenario.tactical.min_safe_altitude_m
        if not self.own.alive or self.own.altitude_m <= min_alt:
            self.own.alive = False
            self._terminate("own_altitude_loss")
            return
        if not self.target.alive or self.target.altitude_m <= min_alt:
            self.target.alive = False
            self._terminate("target_altitude_loss")
            return
        if self.time_s >= self.scenario.max_time_s:
            self._terminate("timeout")


@dataclass
class EpisodeResult:
    traces: list[DecisionTrace]
    final_own: AircraftState
    final_target: AircraftState
    final_concepts: TacticalConcepts
    time_s: float
    done: bool
    termination_reason: str | None
    backend: str


def write_traces_jsonl(path: str | Path, traces: list[DecisionTrace]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")


def run_episode(
    scenario: Scenario,
    *,
    backend: str = "kinematic",
    steps: int = 20,
    trace_path: str | Path | None = None,
) -> EpisodeResult:
    world = AirCombatWorld(scenario, own_backend=backend, target_backend="kinematic")
    world.reset()
    router = RuleBasedRouter(scenario.tactical)
    skills = SkillLibrary()
    traces: list[DecisionTrace] = []

    for step_index in range(steps):
        if world.done:
            break
        concepts = world.concepts()
        routing = router.route(concepts)
        proposal = skills.propose(
            routing.selected_skill,
            concepts,
            world.own,
            world.target,
            scenario.mission,
            scenario.tactical,
        )
        trace = DecisionTrace(
            time_s=world.time_s,
            step=step_index,
            entity_id=world.own.entity_id,
            concepts=concepts.to_dict(),
            routing=routing.to_dict(),
            proposal=proposal.to_dict(),
            active_constraints=routing.active_constraints,
        )
        traces.append(trace)
        world.step(proposal.target, dt=scenario.decision_interval_s)

    final_concepts = world.concepts()
    if trace_path is not None:
        write_traces_jsonl(trace_path, traces)
    return EpisodeResult(
        traces=traces,
        final_own=world.own,
        final_target=world.target,
        final_concepts=final_concepts,
        time_s=world.time_s,
        done=world.done,
        termination_reason=world.termination_reason,
        backend=world.own_fidelity,
    )


def _make_aircraft(
    *,
    entity_id: str,
    team: str,
    north_m: float,
    east_m: float,
    altitude_m: float,
    speed_mps: float,
    heading_rad: float,
    fuel_fraction: float = 1.0,
    mission_status: str = "nominal",
) -> AircraftState:
    forward = forward_vector(0.0, 0.0, heading_rad)
    return AircraftState(
        entity_id=entity_id,
        team=team,
        position_ned_m=np.array([north_m, east_m, -altitude_m], dtype=float),
        velocity_ned_mps=forward * speed_mps,
        yaw_rad=heading_rad,
        fuel_fraction=fuel_fraction,
        mission_status=mission_status,
    )


def scenario_bvr() -> Scenario:
    own = _make_aircraft(
        entity_id="blue-1",
        team="blue",
        north_m=0.0,
        east_m=0.0,
        altitude_m=9000.0,
        speed_mps=250.0,
        heading_rad=0.0,
        fuel_fraction=0.9,
    )
    target = _make_aircraft(
        entity_id="red-1",
        team="red",
        north_m=80000.0,
        east_m=8000.0,
        altitude_m=9000.0,
        speed_mps=240.0,
        heading_rad=np.pi,
        fuel_fraction=0.9,
    )
    return Scenario(
        name="bvr_start",
        own=own,
        target=target,
        mission=MissionContext(
            task="bvr_intercept",
            cruise_heading_rad=0.0,
            cruise_altitude_m=9000.0,
            cruise_speed_mps=250.0,
            base_heading_rad=np.pi,
        ),
        decision_interval_s=1.0,
        max_time_s=300.0,
        objective="intercept",
    )


def scenario_wvr() -> Scenario:
    own = _make_aircraft(
        entity_id="blue-1",
        team="blue",
        north_m=0.0,
        east_m=0.0,
        altitude_m=4000.0,
        speed_mps=220.0,
        heading_rad=0.0,
        fuel_fraction=0.85,
    )
    target = _make_aircraft(
        entity_id="red-1",
        team="red",
        north_m=1800.0,
        east_m=450.0,
        altitude_m=3900.0,
        speed_mps=210.0,
        heading_rad=np.pi - 0.2,
        fuel_fraction=0.8,
    )
    return Scenario(
        name="wvr_merge",
        own=own,
        target=target,
        mission=MissionContext(
            task="wvr_dogfight",
            cruise_heading_rad=0.0,
            cruise_altitude_m=4000.0,
            cruise_speed_mps=240.0,
            base_heading_rad=np.pi,
        ),
        decision_interval_s=0.5,
        max_time_s=90.0,
        objective="wvr_guns",
    )


def scenario_emergency() -> Scenario:
    base = scenario_bvr()
    own = replace(base.own, fuel_fraction=0.1)
    return replace(
        base,
        name="emergency_fuel",
        own=own,
        objective="recover",
    )


def scenario_missile_defense() -> Scenario:
    base = scenario_bvr()
    return replace(
        base,
        name="missile_defense",
        external_missile_inbound=True,
        external_rwr_warning=True,
    )


def sample_wvr_scenario(
    base: Scenario | None,
    rng: np.random.Generator,
) -> Scenario:
    """Sample a randomized 1v1 WVR guns scenario.

    The sampled states stay inside a reachable envelope for the kinematic
    backend while covering head-on, beam and tail-chase geometry.
    """
    base = base or SCENARIOS["wvr"]
    own_heading = float(rng.uniform(-0.25, 0.25))
    target_bearing = float(
        wrap_angle(own_heading + rng.uniform(-math.pi / 6.0, math.pi / 6.0))
    )
    range_m = float(rng.uniform(1500.0, 7000.0))
    north_m = range_m * math.cos(target_bearing)
    east_m = range_m * math.sin(target_bearing)

    own_altitude_m = float(rng.uniform(2500.0, 6000.0))
    target_altitude_m = float(
        np.clip(
            own_altitude_m + rng.uniform(-800.0, 800.0),
            base.tactical.min_safe_altitude_m + 500.0,
            12000.0,
        )
    )
    own_speed_mps = float(rng.uniform(200.0, 280.0))
    target_speed_mps = float(
        np.clip(own_speed_mps - rng.uniform(0.0, 40.0), 170.0, 280.0)
    )

    aspect_rad = float(rng.uniform(0.0, math.pi))
    side = 1.0 if rng.random() < 0.5 else -1.0
    target_heading = float(wrap_angle(target_bearing + math.pi + side * aspect_rad))

    own = _make_aircraft(
        entity_id="blue-1",
        team="blue",
        north_m=0.0,
        east_m=0.0,
        altitude_m=own_altitude_m,
        speed_mps=own_speed_mps,
        heading_rad=own_heading,
        fuel_fraction=float(rng.uniform(0.30, 1.0)),
    )
    target = _make_aircraft(
        entity_id="red-1",
        team="red",
        north_m=north_m,
        east_m=east_m,
        altitude_m=target_altitude_m,
        speed_mps=target_speed_mps,
        heading_rad=target_heading,
        fuel_fraction=float(rng.uniform(0.40, 1.0)),
    )

    return Scenario(
        name="wvr_randomized",
        own=own,
        target=target,
        mission=MissionContext(
            task="wvr_dogfight",
            cruise_heading_rad=own_heading,
            cruise_altitude_m=own_altitude_m,
            cruise_speed_mps=own_speed_mps,
            base_heading_rad=float(wrap_angle(own_heading + math.pi)),
        ),
        tactical=base.tactical,
        decision_interval_s=0.5,
        max_time_s=60.0,
        objective="wvr_guns",
    )


SCENARIOS: dict[str, Scenario] = {
    "bvr": scenario_bvr(),
    "wvr": scenario_wvr(),
    "emergency": scenario_emergency(),
    "defensive": scenario_missile_defense(),
}

