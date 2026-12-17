"""Fast 3DoF kinematic backend for planning, debugging and unit tests."""

from __future__ import annotations

import math

from ..decision import FlightTarget
from ..geometry import G0, clamp, forward_vector, wrap_angle
from ..state import AircraftState


class KinematicFDM:
    """Point-mass backend with bounded heading, altitude and speed rates.

    This is deliberately not a high-fidelity model. It provides a fast,
    deterministic 3DoF tier for training loops and interface tests.
    """

    fidelity = "3dof"

    def __init__(
        self,
        max_bank_rad: float = math.radians(82.0),
        max_heading_rate_rad_s: float = 0.60,
        max_load_factor: float = 7.0,
        max_climb_rate_mps: float = 80.0,
        max_accel_mps2: float = 15.0,
        min_altitude_m: float = 150.0,
    ) -> None:
        self.max_bank_rad = max_bank_rad
        self.max_heading_rate_rad_s = max_heading_rate_rad_s
        self.max_load_factor = max_load_factor
        self.max_climb_rate_mps = max_climb_rate_mps
        self.max_accel_mps2 = max_accel_mps2
        self.min_altitude_m = min_altitude_m

    def reset(self, state: AircraftState) -> AircraftState:
        return state.copy()

    def step(self, state: AircraftState, target: FlightTarget, dt: float) -> AircraftState:
        next_state = state.copy()
        if not state.alive or dt <= 0.0:
            return next_state

        speed = max(state.speed_mps, 80.0)
        target_heading = wrap_angle(target.heading_rad)
        heading_error = wrap_angle(target_heading - state.yaw_rad)

        load_limited_rate = (
            G0 * math.sqrt(max(self.max_load_factor**2 - 1.0, 0.0)) / speed
        )
        turn_rate_limit = min(self.max_heading_rate_rad_s, load_limited_rate)
        heading_rate = clamp(
            heading_error / max(dt, 0.25),
            -turn_rate_limit,
            turn_rate_limit,
        )
        heading = wrap_angle(state.yaw_rad + heading_rate * dt)

        if target.flight_path_angle_rad is not None:
            pitch = clamp(target.flight_path_angle_rad, -0.7, 0.7)
        else:
            desired_climb_rate = clamp(
                0.15 * (target.altitude_m - state.altitude_m),
                -self.max_climb_rate_mps,
                self.max_climb_rate_mps,
            )
            pitch = math.asin(clamp(desired_climb_rate / speed, -0.45, 0.45))

        load_factor = math.sqrt(1.0 + (heading_rate * speed / G0) ** 2)
        induced_decel = 0.2 * max(load_factor**2 - 1.0, 0.0)
        target_speed = clamp(target.speed_mps, 80.0, 400.0)
        accel_command = clamp(0.8 * (target_speed - speed), -25.0, self.max_accel_mps2)
        accel = clamp(accel_command - induced_decel, -30.0, self.max_accel_mps2)
        next_speed = clamp(speed + accel * dt, 80.0, 400.0)

        velocity = forward_vector(0.0, pitch, heading) * next_speed
        position = state.position_ned_m + velocity * dt
        altitude = max(self.min_altitude_m, -float(position[2]))
        position[2] = -altitude

        bank = clamp(
            math.atan(heading_rate * next_speed / G0),
            -self.max_bank_rad,
            self.max_bank_rad,
        )
        next_state.position_ned_m = position
        next_state.velocity_ned_mps = velocity
        next_state.yaw_rad = heading
        next_state.pitch_rad = pitch
        next_state.roll_rad = bank
        next_state.load_factor = load_factor
        next_state.fuel_fraction = max(0.0, state.fuel_fraction - 0.00002 * dt)
        return next_state

