"""Simplified semi-active radar-homing BVR missile with continuous illumination."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .geometry import G0, clamp, unit_vector, vector_norm
from .state import AircraftState


@dataclass(frozen=True)
class MissileConfig:
    # Generic medium-range semi-active radar-homing store. The missile has no
    # autonomous radar transmitter: the launch aircraft must keep radar
    # illumination / fire-control datalink custody for every guided step.
    boost_duration_s: float = 3.0
    boost_acceleration_mps2: float = 140.0
    sustain_duration_s: float = 5.0
    sustain_acceleration_mps2: float = 35.0
    drag_coefficient: float = 0.000010
    max_speed_mps: float = 1350.0
    min_speed_mps: float = 170.0
    initial_speed_add_mps: float = 25.0
    nav_gain: float = 3.2
    max_load_factor: float = 28.0
    lifetime_s: float = 75.0
    hit_radius_m: float = 40.0
    # Kept in the config for backward-compatible telemetry fields. A value of
    # zero explicitly disables any autonomous seeker acquisition.
    seeker_range_km: float = 0.0
    seeker_gimbal_deg: float = 0.0
    datalink_range_km: float = 95.0
    notch_dot_threshold: float = 0.28
    # Short-range Doppler-resolution burn-through. Outside this range a
    # stationary-in-range beam can hide in the notch; inside it the radar
    # retains enough angular/range resolution to keep illuminating the target.
    notch_min_range_km: float = 12.0
    notch_break_s: float = 1.5
    chaff_range_km: float = 15.0
    chaff_base_probability: float = 0.08
    chaff_beam_bonus: float = 0.12
    decoy_duration_s: float = 3.0


@dataclass
class MissileState:
    missile_id: int
    owner_index: int
    target_index: int
    position_ned_m: NDArray[np.float64]
    velocity_ned_mps: NDArray[np.float64]
    age_s: float = 0.0
    alive: bool = True
    decoy_timer_s: float = 0.0
    notch_timer_s: float = 0.0
    min_target_range_m: float = math.inf
    last_decoyed: bool = False
    radar_support_lost: bool = False

    @property
    def speed_mps(self) -> float:
        return vector_norm(self.velocity_ned_mps)

    def copy(self) -> "MissileState":
        return MissileState(
            missile_id=self.missile_id,
            owner_index=self.owner_index,
            target_index=self.target_index,
            position_ned_m=np.array(self.position_ned_m, dtype=float, copy=True),
            velocity_ned_mps=np.array(self.velocity_ned_mps, dtype=float, copy=True),
            age_s=self.age_s,
            alive=self.alive,
            decoy_timer_s=self.decoy_timer_s,
            notch_timer_s=self.notch_timer_s,
            min_target_range_m=self.min_target_range_m,
            last_decoyed=self.last_decoyed,
            radar_support_lost=self.radar_support_lost,
        )


@dataclass(frozen=True)
class MissileGuidance:
    guided: bool
    seeker_locked: bool
    datalink_locked: bool
    target_beaming: bool


@dataclass(frozen=True)
class MissileStepOutcome:
    hit: bool
    miss_distance_m: float
    guided: bool
    seeker_locked: bool
    datalink_locked: bool
    deceived: bool
    expired: bool
    range_m: float


class MissileModel:
    """Small deterministic-in-the-loop missile model for training/analysis."""

    def __init__(self, config: MissileConfig | None = None) -> None:
        self.config = config or MissileConfig()

    def launch(
        self,
        *,
        missile_id: int,
        owner_index: int,
        target_index: int,
        shooter: AircraftState,
    ) -> MissileState:
        forward = unit_vector(shooter.forward())
        velocity = shooter.velocity_ned_mps + forward * self.config.initial_speed_add_mps
        return MissileState(
            missile_id=missile_id,
            owner_index=owner_index,
            target_index=target_index,
            position_ned_m=np.array(
                shooter.position_ned_m + forward * 35.0,
                dtype=float,
                copy=True,
            ),
            velocity_ned_mps=np.array(velocity, dtype=float, copy=True),
        )

    def guidance_status(
        self,
        missile: MissileState,
        *,
        shooter: AircraftState,
        target: AircraftState,
        shooter_has_radar_lock: bool,
        dt: float = 0.0,
        update_timers: bool = False,
    ) -> MissileGuidance:
        cfg = self.config
        if not missile.alive or not target.alive:
            return MissileGuidance(False, False, False, False)

        relative = target.position_ned_m - missile.position_ned_m
        range_m = vector_norm(relative)
        range_km = range_m / 1000.0
        los_unit = unit_vector(relative)
        missile_dir = unit_vector(missile.velocity_ned_mps)
        target_speed = max(target.speed_mps, 1e-6)
        target_vel_dir = target.velocity_ned_mps / target_speed
        target_beaming = bool(
            range_km >= cfg.notch_min_range_km
            and abs(float(np.dot(target_vel_dir, los_unit)))
            <= cfg.notch_dot_threshold
        )

        decoy_active = missile.decoy_timer_s > 0.0
        shooter_range_km = (
            vector_norm(target.position_ned_m - shooter.position_ned_m) / 1000.0
        )
        support_present = bool(
            shooter.alive
            and shooter_has_radar_lock
            and shooter_range_km <= cfg.datalink_range_km
        )
        if not support_present:
            # R-27R/ER employment requires continuous STT illumination. In
            # this stricter model, loss of radar support permanently breaks
            # SARH guidance; the round can still coast ballistically by
            # inertia but cannot be re-guided after lock returns.
            missile.radar_support_lost = True
        datalink_locked = bool(
            support_present
            and not missile.radar_support_lost
            and not decoy_active
        )
        # Semi-active homing has no autonomous acquisition: illumination loss
        # makes the missile ballistic immediately, even inside its old active
        # seeker range.
        seeker_locked = False
        guided = datalink_locked
        if update_timers:
            if target_beaming and range_km >= cfg.notch_min_range_km:
                missile.notch_timer_s += dt
            else:
                missile.notch_timer_s = max(0.0, missile.notch_timer_s - dt)
        return MissileGuidance(
            guided=guided,
            seeker_locked=seeker_locked,
            datalink_locked=datalink_locked,
            target_beaming=target_beaming,
        )

    def step(
        self,
        missile: MissileState,
        *,
        shooter: AircraftState,
        target: AircraftState,
        shooter_has_radar_lock: bool,
        dt: float,
        rng: np.random.Generator,
        deploy_countermeasure: bool = False,
    ) -> MissileStepOutcome:
        cfg = self.config
        if not missile.alive:
            return MissileStepOutcome(
                hit=False,
                miss_distance_m=float("inf"),
                guided=False,
                seeker_locked=False,
                datalink_locked=False,
                deceived=False,
                expired=False,
                range_m=0.0,
            )
        if not target.alive:
            missile.alive = False
            return MissileStepOutcome(
                hit=False,
                miss_distance_m=float("inf"),
                guided=False,
                seeker_locked=False,
                datalink_locked=False,
                deceived=False,
                expired=True,
                range_m=0.0,
            )

        current_range = vector_norm(
            target.position_ned_m - missile.position_ned_m
        )
        relative_position = target.position_ned_m - missile.position_ned_m
        relative_velocity = target.velocity_ned_mps - missile.velocity_ned_mps
        relative_speed_sq = float(np.dot(relative_velocity, relative_velocity))
        if relative_speed_sq > 1e-9:
            time_to_cpa = clamp(
                -float(np.dot(relative_position, relative_velocity))
                / relative_speed_sq,
                0.0,
                dt,
            )
        else:
            time_to_cpa = 0.0
        miss_vector = relative_position + relative_velocity * time_to_cpa
        miss_distance = vector_norm(miss_vector)
        guidance = self.guidance_status(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=shooter_has_radar_lock,
            dt=dt,
            update_timers=True,
        )
        if missile.decoy_timer_s > 0.0:
            missile.decoy_timer_s = max(0.0, missile.decoy_timer_s - dt)
        missile.last_decoyed = False
        deceived = False
        if (
            deploy_countermeasure
            and guidance.guided
            and current_range / 1000.0 <= cfg.chaff_range_km
        ):
            los_unit = unit_vector(relative_position)
            target_speed = max(target.speed_mps, 1e-6)
            target_vel_dir = target.velocity_ned_mps / target_speed
            beam_factor = 1.0 - min(
                abs(float(np.dot(target_vel_dir, los_unit))) / 0.7,
                1.0,
            )
            probability = clamp(
                cfg.chaff_base_probability + cfg.chaff_beam_bonus * beam_factor,
                0.0,
                0.95,
            )
            if float(rng.random()) < probability:
                missile.decoy_timer_s = cfg.decoy_duration_s
                missile.last_decoyed = True
                missile.notch_timer_s = 0.0
                guided = False
                seeker_locked = False
                datalink_locked = False
                deceived = True
            else:
                guided = guidance.guided
                seeker_locked = guidance.seeker_locked
                datalink_locked = guidance.datalink_locked
        else:
            guided = guidance.guided
            seeker_locked = guidance.seeker_locked
            datalink_locked = guidance.datalink_locked

        velocity = np.array(missile.velocity_ned_mps, dtype=float, copy=True)
        speed = max(vector_norm(velocity), 1.0)
        velocity_dir = velocity / speed
        navigation_accel = np.zeros(3, dtype=float)
        if guided:
            closing = -float(np.dot(relative_position, relative_velocity)) / max(
                current_range,
                1e-6,
            )
            if closing > 0.0:
                los_rate = np.cross(relative_position, relative_velocity) / max(
                    current_range * current_range,
                    1e-6,
                )
                navigation_accel = (
                    cfg.nav_gain * closing * np.cross(los_rate, velocity_dir)
                )
                nav_norm = vector_norm(navigation_accel)
                max_accel = cfg.max_load_factor * G0
                if nav_norm > max_accel:
                    navigation_accel *= max_accel / nav_norm

        if missile.age_s < cfg.boost_duration_s:
            thrust = cfg.boost_acceleration_mps2
        elif missile.age_s < cfg.boost_duration_s + cfg.sustain_duration_s:
            thrust = cfg.sustain_acceleration_mps2
        else:
            thrust = 0.0
        drag = cfg.drag_coefficient * speed * speed
        speed_next = clamp(
            speed + (thrust - drag) * dt,
            cfg.min_speed_mps,
            cfg.max_speed_mps,
        )
        velocity = velocity_dir * speed_next + navigation_accel * dt
        missile.velocity_ned_mps = velocity
        missile.position_ned_m = missile.position_ned_m + velocity * dt
        missile.age_s += dt
        missile.min_target_range_m = min(missile.min_target_range_m, current_range)

        hit = bool(
            miss_distance <= cfg.hit_radius_m
            and current_range > 0.0
            and target.alive
        )
        expired = False
        if hit:
            missile.alive = False
        elif missile.age_s >= cfg.lifetime_s:
            missile.alive = False
            expired = True

        return MissileStepOutcome(
            hit=hit,
            miss_distance_m=miss_distance,
            guided=guided,
            seeker_locked=seeker_locked,
            datalink_locked=datalink_locked,
            deceived=deceived,
            expired=expired,
            range_m=current_range,
        )
