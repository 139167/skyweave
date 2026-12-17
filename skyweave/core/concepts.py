"""Explicit tactical concepts derived from the physical state."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .geometry import G0, clamp, forward_vector, gun_lead_solution, unit_vector, wrap_angle
from .state import AircraftState


@dataclass(frozen=True)
class TacticalConfig:
    """Configurable, non-classified approximation thresholds."""

    radar_range_km: float = 120.0
    visual_range_km: float = 10.0
    gun_range_km: float = 1.5
    gun_min_range_km: float = 0.15
    gun_angle_deg: float = 10.0
    bvr_min_range_km: float = 15.0
    rwr_cone_deg: float = 60.0
    min_safe_altitude_m: float = 600.0
    fuel_reserve_fraction: float = 0.15
    decision_interval_s: float = 0.5
    gun_muzzle_speed_mps: float = 1000.0
    gun_dispersion_mrad: float = 2.0
    gun_hit_radius_m: float = 8.0
    gun_burst_rounds: int = 25
    gun_total_rounds: int = 250
    gun_max_time_of_flight_s: float = 3.0
    gun_fire_extra_tolerance_deg: float = 0.7


@dataclass(frozen=True)
class SensorPicture:
    target_detected: bool
    radar_lock: bool
    rwr_warning: bool
    missile_inbound: bool


@dataclass(frozen=True)
class TacticalConcepts:
    range_km: float
    closure_mps: float
    angle_off_deg: float
    gun_lead_error_deg: float
    target_aspect_deg: float
    own_energy_height_m: float
    target_energy_height_m: float
    energy_advantage_m: float
    altitude_m: float
    speed_mps: float
    target_altitude_m: float
    target_speed_mps: float
    fuel_fraction: float
    ammo_fraction: float
    target_detected: bool
    visual_contact: bool
    radar_lock: bool
    rwr_warning: bool
    missile_inbound: bool
    within_bvr_envelope: bool
    within_gun_envelope: bool
    gun_solution_ready: bool
    enemy_gun_threat: bool
    engagement_active: bool
    mission_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_sensor_picture(
    own: AircraftState,
    target: AircraftState,
    config: TacticalConfig,
    *,
    external_missile_inbound: bool = False,
    external_rwr_warning: bool | None = None,
) -> SensorPicture:
    relative = target.position_ned_m - own.position_ned_m
    range_km = float(np.linalg.norm(relative)) / 1000.0

    los_from_own = unit_vector(relative)
    los_from_target = -los_from_own
    target_nose_to_own = unit_vector(target.forward())
    target_aspect_deg = math.degrees(
        math.acos(clamp(float(np.dot(target_nose_to_own, los_from_target)), -1.0, 1.0))
    )

    target_detected = bool(target.alive and range_km <= config.radar_range_km)
    radar_lock = bool(target_detected and target_aspect_deg <= 90.0)
    rwr_warning = (
        external_rwr_warning
        if external_rwr_warning is not None
        else bool(target_detected and target_aspect_deg <= config.rwr_cone_deg)
    )
    return SensorPicture(
        target_detected=target_detected,
        radar_lock=radar_lock,
        rwr_warning=bool(rwr_warning),
        missile_inbound=bool(external_missile_inbound),
    )


def extract_concepts(
    own: AircraftState,
    target: AircraftState,
    config: TacticalConfig,
    sensor: SensorPicture | None = None,
    *,
    engagement_active: bool = True,
) -> TacticalConcepts:
    relative = target.position_ned_m - own.position_ned_m
    range_m = float(np.linalg.norm(relative))
    range_km = range_m / 1000.0
    los_from_own = unit_vector(relative)

    angle_off_deg = math.degrees(
        math.acos(clamp(float(np.dot(unit_vector(own.forward()), los_from_own)), -1.0, 1.0))
    )
    los_from_target = -los_from_own
    target_aspect_deg = math.degrees(
        math.acos(
            clamp(float(np.dot(unit_vector(target.forward()), los_from_target)), -1.0, 1.0)
        )
    )

    relative_velocity = target.velocity_ned_mps - own.velocity_ned_mps
    closure_mps = -float(np.dot(relative_velocity, los_from_own))

    own_energy = own.energy_height_m(G0)
    target_energy = target.energy_height_m(G0)

    if sensor is None:
        sensor = build_sensor_picture(own, target, config)

    within_bvr = bool(
        sensor.target_detected
        and config.bvr_min_range_km <= range_km <= config.radar_range_km
        and target_aspect_deg <= 75.0
    )
    within_gun = bool(
        engagement_active
        and config.gun_min_range_km <= range_km <= config.gun_range_km
        and angle_off_deg <= config.gun_angle_deg
    )
    own_lead_heading, _, _, own_lead_fpa = gun_lead_solution(
        own.position_ned_m,
        own.velocity_ned_mps,
        target.position_ned_m,
        target.velocity_ned_mps,
        config.gun_muzzle_speed_mps,
    )
    own_lead_forward = forward_vector(0.0, own_lead_fpa, own_lead_heading)
    own_forward = unit_vector(own.forward())
    gun_lead_error_deg = math.degrees(
        math.acos(clamp(float(np.dot(own_forward, own_lead_forward)), -1.0, 1.0))
    )
    lead_tolerance_rad = (
        math.atan2(config.gun_hit_radius_m, max(range_m, 1e-6))
        + math.radians(config.gun_fire_extra_tolerance_deg)
    )
    gun_solution_ready = bool(
        within_gun and math.radians(gun_lead_error_deg) <= lead_tolerance_rad
    )

    red_lead_heading, _, _, red_lead_fpa = gun_lead_solution(
        target.position_ned_m,
        target.velocity_ned_mps,
        own.position_ned_m,
        own.velocity_ned_mps,
        config.gun_muzzle_speed_mps,
    )
    red_lead_forward = forward_vector(0.0, red_lead_fpa, red_lead_heading)
    enemy_lead_error_deg = math.degrees(
        math.acos(
            clamp(float(np.dot(unit_vector(target.forward()), red_lead_forward)), -1.0, 1.0)
        )
    )
    enemy_gun_threat = bool(
        engagement_active
        and config.gun_min_range_km <= range_km <= config.gun_range_km
        and target_aspect_deg <= config.gun_angle_deg
        and math.radians(enemy_lead_error_deg) <= lead_tolerance_rad
    )

    return TacticalConcepts(
        range_km=range_km,
        closure_mps=closure_mps,
        angle_off_deg=angle_off_deg,
        gun_lead_error_deg=gun_lead_error_deg,
        target_aspect_deg=target_aspect_deg,
        own_energy_height_m=own_energy,
        target_energy_height_m=target_energy,
        energy_advantage_m=own_energy - target_energy,
        altitude_m=own.altitude_m,
        speed_mps=own.speed_mps,
        target_altitude_m=target.altitude_m,
        target_speed_mps=target.speed_mps,
        fuel_fraction=own.fuel_fraction,
        ammo_fraction=own.ammo_fraction,
        target_detected=sensor.target_detected,
        visual_contact=bool(range_km <= config.visual_range_km),
        radar_lock=sensor.radar_lock,
        rwr_warning=sensor.rwr_warning,
        missile_inbound=sensor.missile_inbound,
        within_bvr_envelope=within_bvr,
        within_gun_envelope=within_gun,
        gun_solution_ready=gun_solution_ready,
        enemy_gun_threat=enemy_gun_threat,
        engagement_active=engagement_active,
        mission_status=own.mission_status,
    )

