"""Interpretable rule-based skill experts used as baselines and teachers."""

from __future__ import annotations

import math
from typing import Protocol

from .concepts import TacticalConfig, TacticalConcepts
from .decision import FlightTarget, MissionContext, SkillProposal, SkillSpec
from .geometry import (
    bearing_to_points,
    clamp,
    gun_lead_solution,
    lead_pursuit_heading,
    wrap_angle,
)
from .state import AircraftState


class Skill(Protocol):
    spec: SkillSpec

    def propose(
        self,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal: ...


def _los_angular_rates(
    own: AircraftState,
    target: AircraftState,
) -> tuple[float, float]:
    """Return horizontal and vertical line-of-sight angular rates in rad/s."""
    relative = target.position_ned_m - own.position_ned_m
    relative_velocity = target.velocity_ned_mps - own.velocity_ned_mps
    north, east, down = (float(value) for value in relative)
    vel_north, vel_east, vel_down = (float(value) for value in relative_velocity)
    horizontal = math.hypot(north, east)
    horizontal_sq = max(horizontal * horizontal, 1e-6)
    yaw_rate = (north * vel_east - east * vel_north) / horizontal_sq
    up = -down
    horizontal_rate = (
        north * vel_north + east * vel_east
    ) / max(horizontal, 1e-6)
    fpa_rate = (
        horizontal * (-vel_down) - up * horizontal_rate
    ) / max(horizontal_sq + up * up, 1e-6)
    return yaw_rate, fpa_rate


class CruiseSkill:
    spec = SkillSpec(
        name="CRUISE",
        description="Maintain the assigned heading, altitude and cruise speed.",
        preconditions=("No higher-priority engagement or emergency rule matched.",),
        objectives=("Preserve energy.", "Maintain assigned route."),
        constraints=("flight_envelope", "min_altitude", "fuel_reserve"),
        termination=("A higher-priority rule becomes active.",),
    )

    def propose(
        self,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal:
        del concepts, target
        altitude = max(mission.cruise_altitude_m, config.min_safe_altitude_m + 300.0)
        return SkillProposal(
            skill_name=self.spec.name,
            target=FlightTarget(
                heading_rad=wrap_angle(mission.cruise_heading_rad),
                altitude_m=altitude,
                speed_mps=mission.cruise_speed_mps,
            ),
            confidence=0.7,
            rationale=("No active engagement or emergency condition; maintain planned route.",),
            referenced_concepts=("target_detected", "fuel_fraction", "mission_status"),
        )


class BvrSkill:
    spec = SkillSpec(
        name="BVR",
        description="Maintain radar contact, close to the launch envelope and employ BVR weapons.",
        preconditions=(
            "Target detected by radar.",
            "Range is greater than visual merge range and inside radar range.",
        ),
        objectives=("Maintain radar track.", "Reach BVR launch envelope.", "Preserve energy."),
        constraints=("flight_envelope", "min_altitude", "bvr_launch_envelope"),
        termination=("Visual merge.", "Emergency or defensive rule.", "Target lost."),
    )

    def propose(
        self,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal:
        heading = lead_pursuit_heading(
            own.position_ned_m,
            own.speed_mps,
            target.position_ned_m,
            target.velocity_ned_mps,
        )
        altitude = clamp(
            max(own.altitude_m, mission.cruise_altitude_m),
            config.min_safe_altitude_m + 300.0,
            15000.0,
        )
        launch = concepts.within_bvr_envelope and own.missiles > 0
        rationale = [
            f"Range {concepts.range_km:.1f} km with target aspect {concepts.target_aspect_deg:.1f} deg.",
            "Intercept heading minimizes predicted miss distance.",
        ]
        if launch:
            rationale.append("Target is inside the simplified BVR launch envelope.")
        else:
            rationale.append("Target is outside the launch envelope; continue closure.")
        return SkillProposal(
            skill_name=self.spec.name,
            target=FlightTarget(
                heading_rad=heading,
                altitude_m=altitude,
                speed_mps=max(mission.cruise_speed_mps, 250.0),
            ),
            launch_missile=launch,
            confidence=0.85,
            rationale=tuple(rationale),
            referenced_concepts=(
                "range_km",
                "target_aspect_deg",
                "within_bvr_envelope",
                "target_detected",
            ),
        )


class WvrSkill:
    spec = SkillSpec(
        name="WVR",
        description="Close and point the aircraft for a within-visual-range gun or IR engagement.",
        preconditions=("Target is inside visual merge range or a defensive condition is active.",),
        objectives=(
            "Reduce angle-off.",
            "Maintain energy advantage.",
            "Take a valid gun solution when available.",
        ),
        constraints=("flight_envelope", "min_altitude", "gun_envelope"),
        termination=("Target destroyed.", "Separation.", "Emergency rule.",),
    )

    def propose(
        self,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal:
        heading, aim_altitude, time_of_flight, flight_path_angle = gun_lead_solution(
            own.position_ned_m,
            own.velocity_ned_mps,
            target.position_ned_m,
            target.velocity_ned_mps,
            config.gun_muzzle_speed_mps,
        )
        if mission.task == "ffa_dogfight":
            # Feed-forward the line-of-sight rotation so the aircraft keeps
            # enough turn rate while the target is maneuvering.
            yaw_rate, fpa_rate = _los_angular_rates(own, target)
            heading = wrap_angle(
                heading
                + clamp(
                    yaw_rate * config.decision_interval_s,
                    -0.18,
                    0.18,
                )
            )
            flight_path_angle = clamp(
                flight_path_angle
                + clamp(
                    fpa_rate * config.decision_interval_s,
                    -0.12,
                    0.12,
                ),
                -0.5,
                0.5,
            )
        altitude = clamp(
            max(aim_altitude, config.min_safe_altitude_m + 300.0),
            config.min_safe_altitude_m + 300.0,
            15000.0,
        )
        if not concepts.engagement_active:
            speed = clamp(own.speed_mps, 200.0, 300.0)
        elif concepts.range_km > 3.0:
            speed = clamp(max(own.speed_mps, target.speed_mps + 20.0), 230.0, 300.0)
        else:
            speed = clamp(max(target.speed_mps, 220.0), 220.0, 260.0)
        defensive_break = bool(
            concepts.enemy_gun_threat and not concepts.gun_solution_ready
        )
        overshoot_risk = bool(
            not defensive_break
            and concepts.engagement_active
            and not concepts.gun_solution_ready
            and concepts.range_km < 1.5
            and concepts.closure_mps > 80.0
            and concepts.angle_off_deg < 45.0
        )
        ffa_separation = bool(
            not defensive_break
            and mission.task == "ffa_dogfight"
            and concepts.engagement_active
            and not concepts.gun_solution_ready
            and not concepts.within_gun_envelope
            and concepts.range_km < 0.55
            and (concepts.closure_mps > 80.0 or concepts.angle_off_deg > 35.0)
        )
        if defensive_break:
            attacker_bearing = bearing_to_points(
                own.position_ned_m,
                target.position_ned_m,
            )
            break_side = 1.0 if own.roll_rad >= 0.0 else -1.0
            heading = wrap_angle(attacker_bearing + break_side * math.pi / 2.0)
            flight_path_angle = -0.15
            speed = 280.0
            altitude = clamp(
                own.altitude_m - 400.0,
                config.min_safe_altitude_m + 300.0,
                15000.0,
            )
        elif ffa_separation:
            heading = own.yaw_rad
            flight_path_angle = clamp(own.pitch_rad + 0.15, -0.2, 0.5)
            speed = clamp(max(own.speed_mps, 250.0), 250.0, 300.0)
        elif overshoot_risk:
            flight_path_angle = clamp(flight_path_angle + 0.18, -0.5, 0.5)
            speed = clamp(own.speed_mps - 5.0, 220.0, 300.0)
        rationale = [
            f"Range {concepts.range_km:.2f} km and angle-off {concepts.angle_off_deg:.1f} deg.",
            f"Energy advantage {concepts.energy_advantage_m:.0f} m.",
            (
                f"Gun lead uses muzzle speed {config.gun_muzzle_speed_mps:.0f} m/s "
                f"and {time_of_flight:.2f} s time of flight."
            ),
            "Manage energy toward corner speed while offsetting turn-induced drag.",
        ]
        if defensive_break:
            rationale.append(
                "Defensive break turn and dive to deny the enemy gun solution."
            )
        elif ffa_separation:
            rationale.append(
                "Close-range extension/lag pursuit to avoid a permanent turning fight."
            )
        elif overshoot_risk:
            rationale.append(
                "High yo-yo climb reduces closure and preserves turning room."
            )
        if concepts.gun_solution_ready:
            rationale.append("Gun envelope and lead alignment satisfied.")
        return SkillProposal(
            skill_name=self.spec.name,
            target=FlightTarget(
                heading_rad=heading,
                altitude_m=altitude,
                speed_mps=speed,
                flight_path_angle_rad=flight_path_angle,
            ),
            fire_gun=concepts.gun_solution_ready and own.ammo_fraction > 0.0,
            confidence=0.9,
            rationale=tuple(rationale),
            referenced_concepts=(
                "range_km",
                "angle_off_deg",
                "energy_advantage_m",
                "within_gun_envelope",
                "gun_solution_ready",
                "enemy_gun_threat",
                "closure_mps",
            ),
        )


class DefensiveSkill:
    spec = SkillSpec(
        name="DEFENSIVE",
        description="Beam or notch an incoming missile while preserving energy and altitude margin.",
        preconditions=("Missile inbound warning is active.",),
        objectives=(
            "Reduce missile closure.",
            "Defeat seeker tracking using geometry and countermeasures.",
            "Preserve energy for follow-on engagement.",
        ),
        constraints=("flight_envelope", "min_altitude", "countermeasure_discipline"),
        termination=("Missile warning cleared.", "Emergency rule.",),
    )

    def propose(
        self,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal:
        del mission
        bearing = math.atan2(
            float(target.position_ned_m[1] - own.position_ned_m[1]),
            float(target.position_ned_m[0] - own.position_ned_m[0]),
        )
        beam_heading = wrap_angle(bearing + math.pi / 2.0)
        altitude = max(own.altitude_m - 1200.0, config.min_safe_altitude_m + 300.0)
        return SkillProposal(
            skill_name=self.spec.name,
            target=FlightTarget(
                heading_rad=beam_heading,
                altitude_m=altitude,
                speed_mps=max(own.speed_mps, 250.0),
            ),
            deploy_countermeasure=True,
            confidence=0.95,
            rationale=(
                f"Missile inbound at range {concepts.range_km:.1f} km.",
                "Turn to the beam to increase missile lead and combined closure.",
                "Descend while maintaining a safe altitude floor.",
            ),
            referenced_concepts=("missile_inbound", "rwr_warning", "range_km"),
        )


class EmergencySkill:
    spec = SkillSpec(
        name="EMERGENCY",
        description="Abort the engagement and recover to a safe altitude and egress heading.",
        preconditions=("Fuel reserve is breached or mission status is emergency.",),
        objectives=("Preserve the aircraft.", "Return toward friendly/base heading."),
        constraints=("flight_envelope", "min_altitude", "fuel_reserve"),
        termination=("Aircraft recovered or mission terminated.",),
    )

    def propose(
        self,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal:
        del target
        heading = wrap_angle(mission.base_heading_rad)
        altitude = clamp(max(own.altitude_m, 3500.0), config.min_safe_altitude_m + 500.0, 15000.0)
        return SkillProposal(
            skill_name=self.spec.name,
            target=FlightTarget(heading_rad=heading, altitude_m=altitude, speed_mps=240.0),
            confidence=0.99,
            rationale=(
                f"Fuel fraction {concepts.fuel_fraction:.2f} or mission status {concepts.mission_status}.",
                "Abort engagement and recover toward the assigned base heading.",
            ),
            referenced_concepts=("fuel_fraction", "mission_status", "altitude_m"),
        )


class SkillLibrary:
    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {
            "CRUISE": CruiseSkill(),
            "BVR": BvrSkill(),
            "WVR": WvrSkill(),
            "DEFENSIVE": DefensiveSkill(),
            "EMERGENCY": EmergencySkill(),
        }

    def specs(self) -> dict[str, SkillSpec]:
        return {name: skill.spec for name, skill in self._skills.items()}

    def propose(
        self,
        skill_name: str,
        concepts: TacticalConcepts,
        own: AircraftState,
        target: AircraftState,
        mission: MissionContext,
        config: TacticalConfig,
    ) -> SkillProposal:
        if skill_name not in self._skills:
            raise KeyError(f"Unknown skill: {skill_name}")
        return self._skills[skill_name].propose(concepts, own, target, mission, config)

