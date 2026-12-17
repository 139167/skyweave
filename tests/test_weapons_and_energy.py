from __future__ import annotations

import math

import numpy as np

from skyweave.core.concepts import TacticalConfig
from skyweave.core.decision import FlightTarget
from skyweave.core.fdm.kinematic import KinematicFDM
from skyweave.core.geometry import forward_vector, gun_lead_solution
from skyweave.core.state import AircraftState
from skyweave.core.weapons import fire_burst


def _state(
    *,
    position: tuple[float, float, float],
    velocity: tuple[float, float, float],
    heading_rad: float,
) -> AircraftState:
    return AircraftState(
        entity_id="x",
        team="blue",
        position_ned_m=np.array(position, dtype=float),
        velocity_ned_mps=np.array(velocity, dtype=float),
        yaw_rad=heading_rad,
    )


def test_gun_ballistics_hits_on_exact_lead_and_consumes_ammo() -> None:
    config = TacticalConfig(gun_dispersion_mrad=0.0, gun_hit_radius_m=8.0)
    shooter = _state(
        position=(0.0, 0.0, -1000.0),
        velocity=(200.0, 0.0, 0.0),
        heading_rad=0.0,
    )
    target = _state(
        position=(800.0, 0.0, -1000.0),
        velocity=(-200.0, 0.0, 0.0),
        heading_rad=math.pi,
    )
    outcome = fire_burst(shooter, target, 1.0, config, np.random.default_rng(0))
    assert outcome.fired
    assert outcome.hit
    assert outcome.miss_distance_m < 1e-6
    assert outcome.time_of_flight_s > 0.0
    np.testing.assert_allclose(
        outcome.ammo_fraction_after,
        0.9,
    )


def test_gun_ballistics_misses_lateral_target() -> None:
    config = TacticalConfig(gun_dispersion_mrad=0.0, gun_hit_radius_m=8.0)
    shooter = _state(
        position=(0.0, 0.0, -1000.0),
        velocity=(200.0, 0.0, 0.0),
        heading_rad=0.0,
    )
    target = _state(
        position=(800.0, 100.0, -1000.0),
        velocity=(-200.0, 0.0, 0.0),
        heading_rad=math.pi,
    )
    outcome = fire_burst(shooter, target, 1.0, config, np.random.default_rng(0))
    assert outcome.fired
    assert not outcome.hit
    assert outcome.miss_distance_m > 50.0


def test_empty_guns_do_not_fire() -> None:
    config = TacticalConfig()
    state = _state(
        position=(0.0, 0.0, -1000.0),
        velocity=(200.0, 0.0, 0.0),
        heading_rad=0.0,
    )
    outcome = fire_burst(state, state, 0.0, config, np.random.default_rng(0))
    assert not outcome.fired


def test_gun_lead_solution_hits_crossing_target() -> None:
    config = TacticalConfig(gun_dispersion_mrad=0.0, gun_hit_radius_m=8.0)
    own = _state(
        position=(0.0, 0.0, -1000.0),
        velocity=(220.0, 0.0, 0.0),
        heading_rad=0.0,
    )
    target = _state(
        position=(800.0, 250.0, -1000.0),
        velocity=(0.0, 150.0, 0.0),
        heading_rad=math.pi / 2.0,
    )
    heading, _, time_of_flight, flight_path_angle = gun_lead_solution(
        own.position_ned_m,
        own.velocity_ned_mps,
        target.position_ned_m,
        target.velocity_ned_mps,
        config.gun_muzzle_speed_mps,
    )
    assert time_of_flight > 0.0
    lead_shooter = own.copy()
    lead_shooter.yaw_rad = heading
    lead_shooter.pitch_rad = flight_path_angle
    lead_shooter.velocity_ned_mps = (
        forward_vector(0.0, flight_path_angle, heading) * 220.0
    )
    outcome = fire_burst(
        lead_shooter,
        target,
        1.0,
        config,
        np.random.default_rng(0),
    )
    assert outcome.fired
    assert outcome.hit


def test_high_g_turn_bleeds_speed() -> None:
    backend = KinematicFDM()
    initial = AircraftState(
        entity_id="blue-1",
        team="blue",
        position_ned_m=np.array([0.0, 0.0, -4000.0]),
        velocity_ned_mps=forward_vector(0.0, 0.0, 0.0) * 230.0,
        yaw_rad=0.0,
    )
    straight = initial.copy()
    turning = initial.copy()
    straight_target = FlightTarget(0.0, 4000.0, 230.0)
    turn_target = FlightTarget(1.0, 4000.0, 230.0)
    for _ in range(4):
        straight = backend.step(straight, straight_target, 0.5)
        turning = backend.step(turning, turn_target, 0.5)

    np.testing.assert_allclose(
        straight.speed_mps,
        230.0,
        atol=1e-6,
    )
    assert turning.speed_mps < straight.speed_mps - 10.0
    assert turning.load_factor > 3.0
