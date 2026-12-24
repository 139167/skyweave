"""Local sensor observation contract for continuous WVR BFM policies."""

from __future__ import annotations

import math

import numpy as np

from .geometry import bearing_to_points, clamp, gun_lead_solution, sightline_rates, wrap_angle
from .gym_env import OBSERVATION_INDEX, OBSERVATION_NAMES
from .wvr_versus import WvrVersusEnv

LOCAL_OBSERVATION_NAMES: tuple[str, ...] = tuple(
    name for name in OBSERVATION_NAMES if name not in {"yaw_sin", "yaw_cos"}
)
assert len(LOCAL_OBSERVATION_NAMES) == 31

LOCAL_TACTICAL_OBSERVATION_NAMES: tuple[str, ...] = (
    "range_10km_norm",
    "closure_400mps_norm",
    "speed_to_corner_norm",
    "energy_advantage_norm",
    "angle_off_norm",
    "gun_lead_error_norm",
    "lead_heading_action_cue",
    "lead_fpa_action_cue",
    "altitude_margin_norm",
    "los_yaw_rate_norm",
    "los_fpa_rate_norm",
    "bearing_heading_action_cue",
    "bearing_fpa_action_cue",
    "gun_solution_ready",
    "enemy_gun_threat",
)
LOCAL_OBSERVATION_NAMES_V2: tuple[str, ...] = (
    LOCAL_OBSERVATION_NAMES + LOCAL_TACTICAL_OBSERVATION_NAMES
)
CONTINUOUS_OBSERVATION_SCHEMAS: dict[str, tuple[str, ...]] = {
    "continuous_local_v1": LOCAL_OBSERVATION_NAMES,
    "continuous_local_v2": LOCAL_OBSERVATION_NAMES_V2,
}


def local_observation(env: WvrVersusEnv, side: int = 0) -> np.ndarray:
    """Rotate relative target position into own heading frame and remove yaw."""
    base = env.base_observation(side)
    own = env.world.own if side == 0 else env.world.target
    yaw = own.yaw_rad
    n = float(base[OBSERVATION_INDEX["relative_north_norm"]])
    e = float(base[OBSERVATION_INDEX["relative_east_norm"]])
    forward = math.cos(yaw) * n + math.sin(yaw) * e
    right = -math.sin(yaw) * n + math.cos(yaw) * e
    values = []
    for name in LOCAL_OBSERVATION_NAMES:
        if name == "relative_north_norm":
            values.append(forward)
        elif name == "relative_east_norm":
            values.append(right)
        else:
            values.append(float(base[OBSERVATION_INDEX[name]]))
    return np.asarray(values, dtype=np.float32)


def continuous_observation(
    env: WvrVersusEnv,
    side: int = 0,
    *,
    schema: str = "continuous_local_v1",
) -> np.ndarray:
    """Return the named continuous-BFM observation for a checkpoint schema.

    V1 deliberately preserves the original 31-feature contract.  V2 appends
    scaled tactical quantities and explicit lead/bearing control cues that are
    derived from the same local sensor track and own aircraft state.
    """
    if schema not in CONTINUOUS_OBSERVATION_SCHEMAS:
        raise ValueError(f"Unknown continuous BFM observation schema {schema!r}")
    base = local_observation(env, side)
    if schema == "continuous_local_v1":
        return base

    tactics = env._tactics(side)
    concepts, target = tactics._perceived()
    station = tactics.base
    own = station.own
    if concepts is None or target is None:
        extra = [
            *([0.0] * len(LOCAL_TACTICAL_OBSERVATION_NAMES)),
        ]
        return np.concatenate((base, np.asarray(extra, dtype=np.float32)))

    relative = target.position_ned_m - own.position_ned_m
    relative_velocity = target.velocity_ned_mps - own.velocity_ned_mps
    horizontal = max(math.hypot(float(relative[0]), float(relative[1])), 1.0)
    bearing_heading = bearing_to_points(own.position_ned_m, target.position_ned_m)
    bearing_fpa = math.atan2(-float(relative[2]), horizontal)
    lead_heading, _, _, lead_fpa = gun_lead_solution(
        own.position_ned_m,
        own.velocity_ned_mps,
        target.position_ned_m,
        target.velocity_ned_mps,
        station.scenario.tactical.gun_muzzle_speed_mps,
    )
    yaw_rate, fpa_rate = sightline_rates(relative, relative_velocity)
    dt = float(station.scenario.decision_interval_s)
    extra = [
        clamp(concepts.range_km / 10.0, 0.0, 1.0),
        clamp(concepts.closure_mps / 400.0, -1.0, 1.0),
        clamp((concepts.speed_mps - 250.0) / 100.0, -1.0, 1.0),
        clamp(concepts.energy_advantage_m / 4000.0, -1.0, 1.0),
        clamp(concepts.angle_off_deg / 180.0, 0.0, 1.0),
        clamp(concepts.gun_lead_error_deg / 180.0, 0.0, 1.0),
        clamp(
            wrap_angle(lead_heading - own.yaw_rad) / station.max_heading_delta_rad,
            -1.0,
            1.0,
        ),
        clamp(
            (lead_fpa - own.pitch_rad) / station.max_flight_path_delta_rad,
            -1.0,
            1.0,
        ),
        clamp((own.altitude_m - 900.0) / 6000.0, 0.0, 1.0),
        clamp(yaw_rate * dt / station.max_heading_delta_rad, -1.0, 1.0),
        clamp(fpa_rate * dt / station.max_flight_path_delta_rad, -1.0, 1.0),
        clamp(
            wrap_angle(bearing_heading - own.yaw_rad)
            / station.max_heading_delta_rad,
            -1.0,
            1.0,
        ),
        clamp(
            (bearing_fpa - own.pitch_rad) / station.max_flight_path_delta_rad,
            -1.0,
            1.0,
        ),
        float(concepts.gun_solution_ready),
        float(concepts.enemy_gun_threat),
    ]
    return np.concatenate((base, np.asarray(extra, dtype=np.float32)))
