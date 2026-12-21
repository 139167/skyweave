"""Coordinate frames, units and physically meaningful geometry helpers."""

from __future__ import annotations

import math

import numpy as np

G0 = 9.80665
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
KT_TO_MPS = 0.5144444444444445
MPS_TO_KT = 1.0 / KT_TO_MPS


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def vector_norm(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector))


def unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = vector_norm(vector)
    if norm < 1e-9:
        return np.zeros(3, dtype=float)
    return vector / norm


def forward_vector(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Return the aircraft forward unit vector in NED coordinates."""
    del roll_rad  # roll does not rotate the body x-axis
    cos_pitch = math.cos(pitch_rad)
    return np.array(
        [
            cos_pitch * math.cos(yaw_rad),
            cos_pitch * math.sin(yaw_rad),
            -math.sin(pitch_rad),
        ],
        dtype=float,
    )


def body_axes(
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return body forward, right and down axes in NED coordinates."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    forward = np.array([cp * cy, cp * sy, -sp], dtype=float)
    right = np.array(
        [
            sr * sp * cy - cr * sy,
            sr * sp * sy + cr * cy,
            sr * cp,
        ],
        dtype=float,
    )
    down = np.array(
        [
            cr * sp * cy + sr * sy,
            cr * sp * sy - sr * cy,
            cr * cp,
        ],
        dtype=float,
    )
    return forward, right, down


def bearing_to_points(origin_ned: np.ndarray, destination_ned: np.ndarray) -> float:
    """Return heading clockwise from north toward a destination point."""
    delta = destination_ned - origin_ned
    return math.atan2(float(delta[1]), float(delta[0]))


def sightline_rates(relative_ned_m: np.ndarray, relative_ned_mps: np.ndarray) -> tuple[float, float]:
    """Derivatives of azimuth (clockwise) and elevation (up), in rad/s."""
    north, east, down = relative_ned_m
    vn, ve, vd = relative_ned_mps
    horizontal = math.hypot(north, east)
    if horizontal < 1e-6:
        # At a vertical or coincident sightline these angles have no unique derivative.
        return 0.0, 0.0
    horizontal_rate = (north * vn + east * ve) / horizontal
    azimuth_rate = (north * ve - east * vn) / horizontal**2
    elevation_rate = (down * horizontal_rate - horizontal * vd) / (horizontal**2 + down**2)
    return float(azimuth_rate), float(elevation_rate)


def lead_pursuit_heading(
    own_position_ned: np.ndarray,
    own_speed_mps: float,
    target_position_ned: np.ndarray,
    target_velocity_ned: np.ndarray,
) -> float:
    """Compute a constant-speed intercept heading.

    Solves |r + v_t * t| = v_own * t for the earliest positive intercept time
    and aims at the predicted target position. Falls back to direct bearing
    when no intercept solution exists.
    """
    relative_position = target_position_ned - own_position_ned
    fallback = bearing_to_points(own_position_ned, target_position_ned)
    a = float(np.dot(target_velocity_ned, target_velocity_ned)) - own_speed_mps**2
    b = 2.0 * float(np.dot(relative_position, target_velocity_ned))
    c = float(np.dot(relative_position, relative_position))

    candidates: list[float] = []
    if abs(a) < 1e-6:
        if abs(b) > 1e-6:
            candidates.append(-c / b)
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant >= 0.0:
            root = math.sqrt(discriminant)
            candidates.extend(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))

    positive_times = [t for t in candidates if t > 0.0]
    if not positive_times:
        return fallback

    intercept_time = min(positive_times)
    aim_point = relative_position + target_velocity_ned * intercept_time
    if vector_norm(aim_point) < 1e-6:
        return fallback
    return math.atan2(float(aim_point[1]), float(aim_point[0]))


def gun_lead_solution(
    own_position_ned: np.ndarray,
    own_velocity_ned: np.ndarray,
    target_position_ned: np.ndarray,
    target_velocity_ned: np.ndarray,
    muzzle_speed_mps: float,
) -> tuple[float, float, float, float]:
    """Solve a gun lead heading considering inherited shooter velocity.

    For a nose-forward aircraft, bullet velocity is
    ``forward * (own_speed + muzzle_speed)``. The intercept equation is solved
    in the world frame against target velocity. Returns
    ``(heading_rad, aim_altitude_m, time_of_flight_s, flight_path_angle_rad)``;
    falls back to direct bearing if no positive intercept solution exists.
    """
    relative_position = target_position_ned - own_position_ned
    bullet_speed = vector_norm(own_velocity_ned) + muzzle_speed_mps
    horizontal_distance = max(math.hypot(float(relative_position[0]), float(relative_position[1])), 1e-6)
    fallback = (
        bearing_to_points(own_position_ned, target_position_ned),
        float(-target_position_ned[2]),
        0.0,
        math.atan2(-float(relative_position[2]), horizontal_distance),
    )
    a = float(np.dot(target_velocity_ned, target_velocity_ned)) - bullet_speed**2
    b = 2.0 * float(np.dot(relative_position, target_velocity_ned))
    c = float(np.dot(relative_position, relative_position))

    candidates: list[float] = []
    if abs(a) < 1e-6:
        if abs(b) > 1e-6:
            candidates.append(-c / b)
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant >= 0.0:
            root = math.sqrt(discriminant)
            candidates.extend(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
    positive_times = [t for t in candidates if t > 0.0]
    if not positive_times:
        return fallback

    time_of_flight = min(positive_times)
    aim_vector = relative_position + target_velocity_ned * time_of_flight
    if vector_norm(aim_vector) < 1e-6:
        return fallback
    heading = math.atan2(float(aim_vector[1]), float(aim_vector[0]))
    aim_altitude = float(-(own_position_ned[2] + aim_vector[2]))
    aim_horizontal = max(
        math.hypot(float(aim_vector[0]), float(aim_vector[1])),
        1e-6,
    )
    flight_path_angle = math.atan2(-float(aim_vector[2]), aim_horizontal)
    return heading, aim_altitude, time_of_flight, flight_path_angle

