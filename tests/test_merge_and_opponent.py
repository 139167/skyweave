from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from skyweave.core.decision import FlightTarget
from skyweave.core.geometry import bearing_to_points, forward_vector, wrap_angle
from skyweave.core.opponent import ReactiveTargetPolicy
from skyweave.core.simulation import SCENARIOS, AirCombatWorld


def test_wvr_engages_only_after_head_on_merge() -> None:
    world = AirCombatWorld(SCENARIOS["wvr"])
    world.reset()
    assert not world.engagement_active

    own_target = FlightTarget(
        heading_rad=world.own.heading_rad,
        altitude_m=world.own.altitude_m,
        speed_mps=world.own.speed_mps,
    )
    target_target = FlightTarget(
        heading_rad=world.target.heading_rad,
        altitude_m=world.target.altitude_m,
        speed_mps=world.target.speed_mps,
    )
    for _ in range(40):
        world.step(own_target, target_target=target_target, dt=0.5)
        if world.engagement_active:
            break

    assert world.engagement_active
    assert world.merge_time_s is not None
    assert world.merge_time_s > 0.0


def test_reactive_red_breaks_when_blue_has_gun_threat() -> None:
    scenario = replace(SCENARIOS["wvr"], require_merge=False)
    world = AirCombatWorld(scenario)
    world.reset()
    # Put a straight-flying red target 500 m ahead of blue's nose.
    world.target.position_ned_m = world.own.position_ned_m + np.array([500.0, 0.0, 0.0])
    world.target.yaw_rad = 0.0
    world.target.velocity_ned_mps = np.array([225.0, 0.0, 0.0])
    concepts = world.concepts()
    assert concepts.within_gun_envelope

    policy = ReactiveTargetPolicy()
    target = policy.target(world, np.random.default_rng(0))
    bearing_to_blue = bearing_to_points(
        world.target.position_ned_m,
        world.own.position_ned_m,
    )
    assert abs(wrap_angle(target.heading_rad - bearing_to_blue)) > 0.5


def test_red_gun_solution_after_merge_is_blue_loss() -> None:
    scenario = replace(SCENARIOS["wvr"], require_merge=False)
    world = AirCombatWorld(scenario)
    world.reset()
    south = math.pi
    world.own.position_ned_m = np.array([0.0, 0.0, -4000.0])
    world.own.yaw_rad = south
    world.own.velocity_ned_mps = forward_vector(0.0, 0.0, south) * 230.0
    world.target.position_ned_m = np.array([500.0, 0.0, -4000.0])
    world.target.yaw_rad = south
    world.target.velocity_ned_mps = forward_vector(0.0, 0.0, south) * 220.0

    step = world.step(
        FlightTarget(heading_rad=south, altitude_m=4000.0, speed_mps=230.0),
        target_target=FlightTarget(
            heading_rad=south,
            altitude_m=4000.0,
            speed_mps=220.0,
        ),
        dt=0.5,
    )
    assert step.concepts.enemy_gun_threat
    assert step.termination_reason == "blue_shot_down"
