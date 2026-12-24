"""JSBSim F-16 6DoF backend with a simple interpretable inner-loop controller."""

from __future__ import annotations

import math

import numpy as np

from ..decision import FlightTarget
from ..geometry import FT_TO_M, G0, clamp, wrap_angle
from ..state import AircraftState

try:  # pragma: no cover - optional dependency covered by integration test
    import jsbsim
except ImportError:  # pragma: no cover
    jsbsim = None


class JSBSimF16FDM:
    """F-16 6DoF backend.

    The backend accepts the same `FlightTarget` action as the 3DoF backend.
    A classical inner loop maps heading/altitude/speed targets to normalized
    JSBSim control commands, keeping the learned decision layer physically
    meaningful and separated from raw stick control.
    """

    fidelity = "6dof"

    def __init__(
        self,
        model_name: str = "f16",
        physics_hz: int = 120,
        controller: str = "v3",
    ) -> None:
        if jsbsim is None:
            raise ImportError(
                "JSBSim is not installed. Install with: pip install -e '.[sim]'"
            )
        if controller not in {"legacy", "v2", "v3"}:
            raise ValueError("Expected JSBSim controller 'legacy', 'v2' or 'v3'")
        self.model_name = model_name
        self.physics_hz = physics_hz
        self.controller = controller
        self._fdm = None
        self._initial_fuel_lbs = 1.0
        self._initial_north_m = 0.0
        self._initial_east_m = 0.0
        self._altitude_integral = 0.0
        self._speed_integral = 0.0
        self._last_speed_mps: float | None = None
        self._last_heading_rad: float | None = None

    def reset(self, state: AircraftState) -> AircraftState:
        self._altitude_integral = 0.0
        self._speed_integral = 0.0
        self._last_speed_mps = None
        self._last_heading_rad = None
        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)
        fdm.set_dt(1.0 / self.physics_hz)
        if not fdm.load_model(self.model_name):
            raise RuntimeError(f"Failed to load JSBSim model: {self.model_name}")

        initial_conditions = {
            "ic/h-sl-ft": state.altitude_m / FT_TO_M,
            "ic/vt-fps": state.speed_mps / FT_TO_M,
            "ic/lat-gc-deg": 0.0,
            "ic/long-gc-deg": 0.0,
            "ic/psi-true-deg": math.degrees(wrap_angle(state.yaw_rad)),
            "ic/theta-deg": math.degrees(state.pitch_rad),
            "ic/phi-deg": math.degrees(state.roll_rad),
            "propulsion/engine/set-running": 1.0,
        }
        for prop, value in initial_conditions.items():
            fdm.set_property_value(prop, value)
        if not fdm.run_ic():
            raise RuntimeError("JSBSim failed to initialize the aircraft.")

        total_fuel = float(fdm.get_property_value("propulsion/total-fuel-lbs"))
        self._initial_fuel_lbs = max(total_fuel, 1.0)
        self._initial_north_m = float(state.position_ned_m[0])
        self._initial_east_m = float(state.position_ned_m[1])
        if state.fuel_fraction < 0.999:
            fdm.set_property_value(
                "propulsion/total-fuel-lbs",
                self._initial_fuel_lbs * clamp(state.fuel_fraction, 0.0, 1.0),
            )
        self._fdm = fdm
        return self._read_state(state)

    def step(self, state: AircraftState, target: FlightTarget, dt: float) -> AircraftState:
        if self._fdm is None:
            raise RuntimeError("Backend must be reset before stepping.")
        if not state.alive or dt <= 0.0:
            return state.copy()

        substeps = max(1, int(round(dt * self.physics_hz)))
        last_target = target
        for _ in range(substeps):
            current = self._read_state(state)
            last_target = self._control_step(current, target)
            self._fdm.run()

        del last_target
        return self._read_state(state)

    def _control_step(self, state: AircraftState, target: FlightTarget) -> FlightTarget:
        if self.controller == "legacy":
            return self._legacy_control_step(state, target)
        return self._v2_control_step(state, target)

    def _legacy_control_step(self, state: AircraftState, target: FlightTarget) -> FlightTarget:
        fdm = self._fdm
        assert fdm is not None

        roll = float(fdm.get_property_value("attitude/roll-rad"))
        pitch = float(fdm.get_property_value("attitude/pitch-rad"))
        heading = wrap_angle(float(fdm.get_property_value("attitude/psi-rad")))
        pitch_rate = float(fdm.get_property_value("velocities/q-rad_sec"))
        altitude_m = float(fdm.get_property_value("position/h-sl-ft")) * FT_TO_M
        speed_mps = float(fdm.get_property_value("velocities/vt-fps")) * FT_TO_M
        climb_rate_mps = -float(fdm.get_property_value("velocities/vd-fps")) * FT_TO_M
        nz = float(fdm.get_property_value("accelerations/Nz"))

        heading_error = wrap_angle(target.heading_rad - heading)
        turn_rate_command = clamp(4.0 * heading_error, -0.40, 0.40)
        bank_command = math.atan2(turn_rate_command * max(speed_mps, 80.0), G0)
        bank_command = clamp(
            bank_command,
            -math.radians(78.0),
            math.radians(78.0),
        )
        aileron = clamp(2.5 * (bank_command - roll), -1.0, 1.0)

        # Nz > 1 pulls the nose up. In the JSBSim F-16 model, negative
        # elevator command increases Nz, hence the minus sign.
        bounded_roll = min(abs(roll), math.radians(80.0))
        coordinated_nz = 1.0 / max(0.15, math.cos(bounded_roll))
        if target.flight_path_angle_rad is not None:
            pitch_error = clamp(target.flight_path_angle_rad - pitch, -0.5, 0.5)
            nz_command = coordinated_nz + 2.0 * pitch_error - 0.25 * pitch_rate
        else:
            altitude_error = target.altitude_m - altitude_m
            climb_command = clamp(0.08 * altitude_error, -60.0, 60.0)
            nz_command = (
                coordinated_nz
                + 0.002 * altitude_error
                + 0.02 * (climb_command - climb_rate_mps)
            )
        nz_command = clamp(nz_command, 0.2, 7.0)
        elevator = clamp(-0.35 * (nz_command - nz), -1.0, 0.44)

        throttle = clamp(0.55 + 0.0025 * (target.speed_mps - speed_mps), 0.0, 1.0)

        fdm.set_property_value("fcs/aileron-cmd-norm", aileron)
        fdm.set_property_value("fcs/elevator-cmd-norm", elevator)
        fdm.set_property_value("fcs/rudder-cmd-norm", 0.0)
        fdm.set_property_value("fcs/throttle-cmd-norm", throttle)
        return target

    def _v2_control_step(self, state: AircraftState, target: FlightTarget) -> FlightTarget:
        """Coupled heading, altitude and speed tracking with rate damping."""
        fdm = self._fdm
        assert fdm is not None
        dt = 1.0 / self.physics_hz

        roll = float(fdm.get_property_value("attitude/roll-rad"))
        pitch = float(fdm.get_property_value("attitude/pitch-rad"))
        heading = wrap_angle(float(fdm.get_property_value("attitude/psi-rad")))
        pitch_rate = float(fdm.get_property_value("velocities/q-rad_sec"))
        roll_rate = float(fdm.get_property_value("velocities/p-rad_sec"))
        altitude_m = float(fdm.get_property_value("position/h-sl-ft")) * FT_TO_M
        speed_mps = max(float(fdm.get_property_value("velocities/vt-fps")) * FT_TO_M, 80.0)
        if self.controller == "v3":
            # The F-16 model leaves velocities/vd-fps at zero; h-dot is live
            # and positive upward in feet per second.
            climb_rate_mps = float(fdm.get_property_value("velocities/h-dot-fps")) * FT_TO_M
        else:
            climb_rate_mps = -float(fdm.get_property_value("velocities/vd-fps")) * FT_TO_M

        heading_rate = (
            0.0
            if self._last_heading_rad is None
            else wrap_angle(heading - self._last_heading_rad) / dt
        )
        self._last_heading_rad = heading
        heading_error = wrap_angle(target.heading_rad - heading)
        turn_rate_command = clamp(4.0 * heading_error - 0.5 * heading_rate, -0.40, 0.40)
        bank_command = clamp(
            math.atan2(turn_rate_command * speed_mps, G0),
            -math.radians(75.0),
            math.radians(75.0),
        )
        aileron = clamp(4.5 * (bank_command - roll) - 1.0 * roll_rate, -1.0, 1.0)

        altitude_error = target.altitude_m - altitude_m
        speed_error = target.speed_mps - speed_mps
        self._altitude_integral = clamp(
            self._altitude_integral + altitude_error * dt, -1500.0, 1500.0
        )
        self._speed_integral = clamp(
            self._speed_integral + speed_error * dt, -80.0, 80.0
        )
        acceleration = (
            0.0
            if self._last_speed_mps is None
            else (speed_mps - self._last_speed_mps) / dt
        )
        self._last_speed_mps = speed_mps

        climb_command = clamp(
            0.06 * altitude_error + 0.0015 * self._altitude_integral, -55.0, 55.0
        )
        gamma = math.asin(clamp(climb_rate_mps / speed_mps, -0.5, 0.5))
        gamma_command = math.asin(clamp(climb_command / speed_mps, -0.35, 0.35))
        if target.flight_path_angle_rad is not None:
            gamma_command = clamp(target.flight_path_angle_rad, -0.35, 0.35)
        bank_compensation = 0.04 * (
            1.0 / max(0.2, math.cos(min(abs(roll), math.radians(80.0)))) - 1.0
        )
        pitch_command = clamp(
            gamma_command + 1.5 * (gamma_command - gamma) + bank_compensation,
            -0.42,
            0.42,
        )
        elevator = clamp(
            -6.0 * (pitch_command - pitch) + 0.8 * pitch_rate, -1.0, 0.44
        )
        throttle = clamp(
            0.44 + 0.015 * speed_error + 0.0005 * self._speed_integral - 0.05 * acceleration,
            0.0,
            1.0,
        )

        fdm.set_property_value("fcs/aileron-cmd-norm", aileron)
        fdm.set_property_value("fcs/elevator-cmd-norm", elevator)
        fdm.set_property_value("fcs/rudder-cmd-norm", 0.0)
        fdm.set_property_value("fcs/throttle-cmd-norm", throttle)
        return target

    def _read_state(self, template: AircraftState) -> AircraftState:
        fdm = self._fdm
        assert fdm is not None
        north_m = self._initial_north_m + float(
            fdm.get_property_value("position/distance-from-start-lat-mt")
        )
        east_m = self._initial_east_m + float(
            fdm.get_property_value("position/distance-from-start-lon-mt")
        )
        altitude_m = float(fdm.get_property_value("position/h-sl-ft")) * FT_TO_M
        velocity_ned_mps = np.array(
            [
                float(fdm.get_property_value("velocities/v-north-fps")),
                float(fdm.get_property_value("velocities/v-east-fps")),
                float(fdm.get_property_value("velocities/v-down-fps")),
            ],
            dtype=float,
        ) * FT_TO_M

        total_fuel = float(fdm.get_property_value("propulsion/total-fuel-lbs"))
        fuel_fraction = clamp(total_fuel / self._initial_fuel_lbs, 0.0, 1.0)
        alive = bool(template.alive and altitude_m > 20.0)
        return AircraftState(
            entity_id=template.entity_id,
            team=template.team,
            position_ned_m=np.array([north_m, east_m, -altitude_m], dtype=float),
            velocity_ned_mps=velocity_ned_mps,
            roll_rad=float(fdm.get_property_value("attitude/roll-rad")),
            pitch_rad=float(fdm.get_property_value("attitude/pitch-rad")),
            yaw_rad=wrap_angle(float(fdm.get_property_value("attitude/psi-rad"))),
            fuel_fraction=fuel_fraction,
            alive=alive,
            mission_status=template.mission_status,
            ammo_fraction=template.ammo_fraction,
            flares=template.flares,
            missiles=template.missiles,
            load_factor=float(fdm.get_property_value("accelerations/Nz")),
        )

