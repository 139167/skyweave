"""Reactive red-force opponent for WVR training."""

from __future__ import annotations

import math

import numpy as np

from .decision import FlightTarget
from .geometry import bearing_to_points, clamp, wrap_angle
from .sensors import SensorConfig, target_in_forward_visual_cone


class ReactiveTargetPolicy:
    """Rule-based red pilot with defensive breaks and counter-attacks.

    In the gun-only WVR phase the red countermeasure is a kinematic break
    turn that increases angle-off and forces an overshoot. When not under
    immediate gun threat, red counter-attacks using pure pursuit.
    """

    def __init__(self) -> None:
        self.break_side: int | None = None
        self.break_heading: float | None = None
        self.break_steps_remaining = 0
        self.break_hold_steps = 6

    def reset(self) -> None:
        self.break_side = None
        self.break_heading = None
        self.break_steps_remaining = 0
        self.break_hold_steps = 6

    def target(self, world, rng: np.random.Generator) -> FlightTarget:
        blue = world.own
        red = world.target
        config = world.scenario.tactical
        blue_concepts = world.concepts()
        can_see_blue = target_in_forward_visual_cone(
            red,
            blue,
            SensorConfig(),
        )

        under_gun_threat = bool(
            can_see_blue
            and (
                blue_concepts.within_gun_envelope
                or (
                    blue_concepts.angle_off_deg < 60.0
                    and blue_concepts.range_km < 3.0
                )
                or (
                    blue_concepts.angle_off_deg < 90.0
                    and blue_concepts.range_km < 1.8
                )
            )
        )

        if self.break_steps_remaining <= 0 and under_gun_threat:
            self.break_side = 1 if rng.random() < 0.5 else -1
            break_angle = float(rng.uniform(math.radians(85.0), math.radians(145.0)))
            self.break_hold_steps = int(rng.integers(5, 9))
            # Commit to a hard break heading instead of continuously orbiting
            # around the attacker. This creates a real overshoot opportunity.
            self.break_heading = wrap_angle(
                red.heading_rad + self.break_side * break_angle
            )
            self.break_steps_remaining = self.break_hold_steps

        if self.break_steps_remaining > 0:
            heading = self.break_heading if self.break_heading is not None else red.heading_rad
            altitude = clamp(
                red.altitude_m + float(rng.normal(0.0, 90.0)),
                config.min_safe_altitude_m + 400.0,
                12000.0,
            )
            speed = clamp(max(red.speed_mps, 235.0), 200.0, 330.0)
            self.break_steps_remaining -= 1
        else:
            self.break_side = None
            self.break_heading = None
            if can_see_blue:
                # Counter-attack only after the red pilot has acquired a
                # forward-cone visual track.
                heading = wrap_angle(
                    bearing_to_points(red.position_ned_m, blue.position_ned_m)
                    + float(rng.normal(0.0, 0.04))
                )
                altitude = clamp(
                    blue.altitude_m + float(rng.normal(0.0, 90.0)),
                    config.min_safe_altitude_m + 400.0,
                    12000.0,
                )
                speed = clamp(max(red.speed_mps, 220.0), 190.0, 320.0)
            else:
                # No reaction to an unseen target: continue the current
                # heading until the pilot reacquires it in the visual cone.
                heading = red.heading_rad
                altitude = red.altitude_m
                speed = red.speed_mps

        return FlightTarget(
            heading_rad=heading,
            altitude_m=altitude,
            speed_mps=speed,
        )

