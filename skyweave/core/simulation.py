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
from .geometry import forward_vector, unit_vector, wrap_angle
from .opponent import ReactiveTargetPolicy
from .router import RuleBasedRouter
from .skills import SkillLibrary
from .state import AircraftState
from .weapons import fire_burst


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
    require_merge: bool = False
    reactive_target: bool = False


@dataclass(frozen=True)
class WorldStep:
    time_s: float
    own: AircraftState
    target: AircraftState
    concepts: TacticalConcepts
    terminal: bool
    termination_reason: str | None
    gun_event: dict[str, Any] | None = None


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
        self.engagement_active = not scenario.require_merge
        self.merge_time_s: float | None = 0.0 if self.engagement_active else None
        self._initial_los_unit = np.array([1.0, 0.0, 0.0], dtype=float)
        self.rng = np.random.default_rng(0)
        self._reset_called = False

    @property
    def own_fidelity(self) -> str:
        return self.own_fdm.fidelity

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.own = self.own_fdm.reset(self.scenario.own.copy())
        self.target = self.target_fdm.reset(self.scenario.target.copy())
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        relative = self.target.position_ned_m - self.own.position_ned_m
        self._initial_los_unit = unit_vector(relative)
        self.engagement_active = not self.scenario.require_merge
        self.merge_time_s = 0.0 if self.engagement_active else None
        self._reset_called = True

    def sensor_picture(self, *, reverse: bool = False) -> SensorPicture:
        return build_sensor_picture(
            self.target if reverse else self.own,
            self.own if reverse else self.target,
            self.scenario.tactical,
            external_missile_inbound=self.scenario.external_missile_inbound,
            external_rwr_warning=self.scenario.external_rwr_warning,
        )

    def concepts(self, *, reverse: bool = False) -> TacticalConcepts:
        return extract_concepts(
            self.target if reverse else self.own,
            self.own if reverse else self.target,
            self.scenario.tactical,
            self.sensor_picture(reverse=reverse),
            engagement_active=self.engagement_active,
        )

    def step(
        self,
        own_target: FlightTarget,
        target_target: FlightTarget | None = None,
        *,
        dt: float | None = None,
        blue_gun_enabled: bool = True,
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

        # Gun bursts are resolved at the start of the decision interval so
        # bullet lead geometry matches the aircraft's current aim and position.
        gun_event = self._resolve_gunfire(self.concepts(), blue_gun_enabled=blue_gun_enabled)

        self.own = self.own_fdm.step(self.own, own_target.normalized(), step_dt)
        self.target = self.target_fdm.step(self.target, target_target.normalized(), step_dt)
        self.time_s += step_dt
        self.step_count += 1

        self._update_merge_state()
        self._check_termination()
        if gun_event is not None:
            self._apply_gun_termination(gun_event)
        concepts = self.concepts()

        return WorldStep(
            time_s=self.time_s,
            own=self.own,
            target=self.target,
            concepts=concepts,
            terminal=self.done,
            termination_reason=self.termination_reason,
            gun_event=gun_event,
        )

    def _resolve_gunfire(
        self,
        concepts: TacticalConcepts,
        *, blue_gun_enabled: bool = True,
    ) -> dict[str, Any] | None:
        if (
            self.scenario.objective != "wvr_guns"
            or not self.engagement_active
            or self.done
        ):
            return None
        blue_outcome = None
        red_outcome = None
        if blue_gun_enabled and concepts.gun_solution_ready and self.own.ammo_fraction > 0.0:
            blue_outcome = fire_burst(
                self.own,
                self.target,
                self.own.ammo_fraction,
                self.scenario.tactical,
                self.rng,
            )
            if blue_outcome.fired:
                self.own.ammo_fraction = blue_outcome.ammo_fraction_after
        if concepts.enemy_gun_threat and self.target.ammo_fraction > 0.0:
            red_outcome = fire_burst(
                self.target,
                self.own,
                self.target.ammo_fraction,
                self.scenario.tactical,
                self.rng,
            )
            if red_outcome.fired:
                self.target.ammo_fraction = red_outcome.ammo_fraction_after
        if blue_outcome is None and red_outcome is None:
            return None
        return {
            "blue_fired": bool(blue_outcome and blue_outcome.fired),
            "blue_hit": bool(blue_outcome and blue_outcome.hit),
            "blue_miss_distance_m": (
                blue_outcome.miss_distance_m if blue_outcome else None
            ),
            "blue_time_of_flight_s": (
                blue_outcome.time_of_flight_s if blue_outcome else None
            ),
            "red_fired": bool(red_outcome and red_outcome.fired),
            "red_hit": bool(red_outcome and red_outcome.hit),
            "red_miss_distance_m": (
                red_outcome.miss_distance_m if red_outcome else None
            ),
            "red_time_of_flight_s": (
                red_outcome.time_of_flight_s if red_outcome else None
            ),
        }

    def _apply_gun_termination(self, gun_event: dict[str, Any]) -> None:
        if gun_event["blue_hit"] and gun_event["red_hit"]:
            self._terminate("mutual_gun_hit")
        elif gun_event["blue_hit"]:
            self._terminate("gun_hit")
        elif gun_event["red_hit"]:
            self._terminate("blue_shot_down")

    def _update_merge_state(self) -> None:
        if self.engagement_active or not self.scenario.require_merge:
            return
        relative = self.target.position_ned_m - self.own.position_ned_m
        if float(np.dot(relative, self._initial_los_unit)) <= 0.0:
            self.engagement_active = True
            self.merge_time_s = self.time_s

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
    opponent = ReactiveTargetPolicy()
    opponent_rng = np.random.default_rng(0)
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
        target_target = None
        if scenario.reactive_target and world.engagement_active:
            target_target = opponent.target(world, opponent_rng)
        world.step(
            proposal.target,
            target_target=target_target,
            dt=scenario.decision_interval_s,
        )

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
        speed_mps=230.0,
        heading_rad=0.0,
        fuel_fraction=0.85,
    )
    target = _make_aircraft(
        entity_id="red-1",
        team="red",
        north_m=5500.0,
        east_m=300.0,
        altitude_m=4200.0,
        speed_mps=225.0,
        heading_rad=np.pi - 0.03,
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
            cruise_speed_mps=230.0,
            base_heading_rad=np.pi,
        ),
        decision_interval_s=0.5,
        max_time_s=90.0,
        objective="wvr_guns",
        require_merge=True,
        reactive_target=True,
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
    *,
    rotate_180: bool = False,
) -> Scenario:
    """Sample a randomized head-on merge WVR guns scenario."""
    base = base or SCENARIOS["wvr"]
    own_heading = float(rng.uniform(-0.15, 0.15))
    if rotate_180:
        # The bearing, both velocities and mission headings derive from this
        # heading. Preserve relative geometry and the random draw sequence.
        own_heading = wrap_angle(own_heading + math.pi)
    target_bearing = float(
        wrap_angle(own_heading + rng.uniform(-0.20, 0.20))
    )
    range_m = float(rng.uniform(4000.0, 6500.0))
    north_m = range_m * math.cos(target_bearing)
    east_m = range_m * math.sin(target_bearing)

    own_altitude_m = float(rng.uniform(2500.0, 6000.0))
    target_altitude_m = float(
        np.clip(
            own_altitude_m + rng.uniform(-600.0, 600.0),
            base.tactical.min_safe_altitude_m + 500.0,
            12000.0,
        )
    )
    own_speed_mps = float(rng.uniform(210.0, 280.0))
    target_speed_mps = float(
        np.clip(own_speed_mps + rng.uniform(-20.0, 20.0), 190.0, 285.0)
    )

    target_heading = float(
        wrap_angle(target_bearing + math.pi + rng.uniform(-0.12, 0.12))
    )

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
        max_time_s=90.0,
        objective="wvr_guns",
        require_merge=True,
        reactive_target=True,
    )


SCENARIOS: dict[str, Scenario] = {
    "bvr": scenario_bvr(),
    "wvr": scenario_wvr(),
    "emergency": scenario_emergency(),
    "defensive": scenario_missile_defense(),
}

