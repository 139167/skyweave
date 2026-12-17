"""Simplified gun ballistics with finite bursts and dispersion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .concepts import TacticalConfig
from .geometry import unit_vector, vector_norm
from .state import AircraftState


@dataclass(frozen=True)
class GunOutcome:
    fired: bool
    hit: bool
    miss_distance_m: float
    time_of_flight_s: float
    ammo_fraction_after: float


def fire_burst(
    shooter: AircraftState,
    target: AircraftState,
    ammo_fraction: float,
    config: TacticalConfig,
    rng: np.random.Generator,
) -> GunOutcome:
    """Evaluate one burst using inherited velocity, TOF and dispersion.

    The bullet initial velocity is shooter velocity plus muzzle velocity along
    the nose. We find the closest approach against a constant-velocity target
    over the bullet time of flight, then apply 2D Gaussian dispersion in the
    plane perpendicular to the relative velocity.
    """
    if ammo_fraction <= 0.0:
        return GunOutcome(False, False, float("inf"), 0.0, 0.0)

    burst_fraction = config.gun_burst_rounds / max(config.gun_total_rounds, 1)
    ammo_after = max(0.0, ammo_fraction - burst_fraction)
    forward = unit_vector(shooter.forward())
    bullet_velocity = shooter.velocity_ned_mps + forward * config.gun_muzzle_speed_mps
    relative_position = target.position_ned_m - shooter.position_ned_m
    relative_velocity = bullet_velocity - target.velocity_ned_mps
    denominator = float(np.dot(relative_velocity, relative_velocity))
    if denominator < 1e-9:
        return GunOutcome(True, False, float("inf"), 0.0, ammo_after)

    time_of_flight = float(np.dot(relative_position, relative_velocity) / denominator)
    if (
        time_of_flight <= 0.0
        or time_of_flight > config.gun_max_time_of_flight_s
    ):
        return GunOutcome(True, False, float("inf"), time_of_flight, ammo_after)

    closest_approach = relative_position - relative_velocity * time_of_flight
    range_m = vector_norm(relative_position)
    sigma_m = max(
        0.0,
        config.gun_dispersion_mrad / 1000.0 * range_m,
    )
    if sigma_m > 0.0:
        axis = unit_vector(relative_velocity)
        helper = (
            np.array([0.0, 0.0, 1.0])
            if abs(float(axis[2])) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        basis_u = unit_vector(np.cross(axis, helper))
        basis_v = unit_vector(np.cross(axis, basis_u))
        dispersion = (
            rng.normal(0.0, sigma_m) * basis_u
            + rng.normal(0.0, sigma_m) * basis_v
        )
        closest_approach = closest_approach - dispersion

    miss_distance_m = vector_norm(closest_approach)
    return GunOutcome(
        fired=True,
        hit=miss_distance_m <= config.gun_hit_radius_m,
        miss_distance_m=miss_distance_m,
        time_of_flight_s=time_of_flight,
        ammo_fraction_after=ammo_after,
    )

