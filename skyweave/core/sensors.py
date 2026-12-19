"""Explicit onboard radar, visual-track and RWR estimation models.

The simulation referee still uses ground truth for collisions and damage, but
an aircraft configured with these sensors only receives the estimate objects
below. No true target kinematics are copied into sensor-mode observations.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .geometry import bearing_to_points, clamp, unit_vector, vector_norm, wrap_angle
from .state import AircraftState


@dataclass(frozen=True)
class SensorConfig:
    radar_range_km: float = 120.0
    radar_gimbal_deg: float = 60.0
    radar_scan_period_s: float = 2.0
    radar_coast_s: float = 3.0
    radar_max_detection_probability: float = 0.92
    radar_min_detection_probability: float = 0.18
    radar_range_falloff: float = 0.72
    radar_notch_detection_probability: float = 0.04
    # Inside this range the target fills enough of the Doppler cell that the
    # simple pulse-Doppler notch model no longer grants automatic invisibility.
    radar_notch_min_range_km: float = 12.0
    radar_position_sigma_base_m: float = 120.0
    radar_position_sigma_per_km_m: float = 12.0
    radar_velocity_sigma_base_mps: float = 6.0
    radar_velocity_sigma_per_km_mps: float = 0.65
    radar_position_filter_alpha: float = 0.68
    radar_velocity_filter_alpha: float = 0.55
    visual_range_km: float = 10.0
    visual_position_sigma_base_m: float = 5.0
    visual_position_sigma_per_km_m: float = 3.0
    visual_velocity_sigma_base_mps: float = 1.0
    visual_velocity_sigma_per_km_mps: float = 0.6
    visual_position_filter_alpha: float = 0.95
    visual_velocity_filter_alpha: float = 0.90
    rwr_bearing_sigma_deg: float = 6.0
    rwr_launch_memory_s: float = 75.0


@dataclass(frozen=True)
class RadarPerception:
    detected: bool
    locked: bool
    track_position_ned_m: np.ndarray | None
    track_velocity_ned_mps: np.ndarray | None
    age_s: float
    position_sigma_m: float
    velocity_sigma_mps: float
    range_km: float | None
    closure_mps: float | None


@dataclass(frozen=True)
class VisualPerception:
    detected: bool
    track_position_ned_m: np.ndarray | None
    track_velocity_ned_mps: np.ndarray | None
    age_s: float
    position_sigma_m: float
    velocity_sigma_mps: float
    range_km: float | None
    closure_mps: float | None


@dataclass(frozen=True)
class RwrPerception:
    lock_warning: bool
    missile_warning: bool
    warning: bool
    missile_count: int
    missile_bearing_error_rad: float


class RadarSensor:
    """One observer's radar track with finite scan and measurement noise."""

    def __init__(self, config: SensorConfig) -> None:
        self.config = config
        self.position_ned_m: np.ndarray | None = None
        self.velocity_ned_mps: np.ndarray | None = None
        self.last_seen_s: float | None = None
        self.last_scan_s: float | None = None
        self.last_age_s = math.inf
        self.position_sigma_m = math.inf
        self.velocity_sigma_mps = math.inf
        self.valid = False

    def reset(self) -> None:
        self.position_ned_m = None
        self.velocity_ned_mps = None
        self.last_seen_s = None
        self.last_scan_s = None
        self.last_age_s = math.inf
        self.position_sigma_m = math.inf
        self.velocity_sigma_mps = math.inf
        self.valid = False

    def update(
        self,
        *,
        observer: AircraftState,
        target: AircraftState,
        time_s: float,
        dt: float,
        geometric_visibility: bool,
        geometric_lock: bool,
        target_notching: bool,
        rng: np.random.Generator,
    ) -> RadarPerception:
        cfg = self.config
        if self.valid and self.position_ned_m is not None and dt > 0.0:
            assert self.velocity_ned_mps is not None
            self.position_ned_m = (
                self.position_ned_m + self.velocity_ned_mps * dt
            )
            if self.last_seen_s is not None:
                self.last_age_s = time_s - self.last_seen_s
                if self.last_age_s > cfg.radar_coast_s:
                    self.valid = False

        should_scan = bool(
            self.last_scan_s is None
            or time_s - self.last_scan_s >= cfg.radar_scan_period_s - 1e-9
        )
        if should_scan:
            self.last_scan_s = time_s
            if geometric_visibility and observer.alive and target.alive:
                range_km = (
                    vector_norm(target.position_ned_m - observer.position_ned_m)
                    / 1000.0
                )
                normalized_range = clamp(
                    range_km / max(cfg.radar_range_km, 1e-6),
                    0.0,
                    1.0,
                )
                probability = clamp(
                    cfg.radar_max_detection_probability
                    - cfg.radar_range_falloff * normalized_range**2,
                    cfg.radar_min_detection_probability,
                    cfg.radar_max_detection_probability,
                )
                if target_notching:
                    probability = min(
                        probability,
                        cfg.radar_notch_detection_probability,
                    )
                if float(rng.random()) < probability:
                    pos_sigma = (
                        cfg.radar_position_sigma_base_m
                        + cfg.radar_position_sigma_per_km_m * range_km
                    )
                    vel_sigma = (
                        cfg.radar_velocity_sigma_base_mps
                        + cfg.radar_velocity_sigma_per_km_mps * range_km
                    )
                    measured_position = target.position_ned_m + rng.normal(
                        0.0,
                        pos_sigma,
                        size=3,
                    )
                    measured_velocity = target.velocity_ned_mps + rng.normal(
                        0.0,
                        vel_sigma,
                        size=3,
                    )
                    if (
                        self.valid
                        and self.position_ned_m is not None
                        and self.velocity_ned_mps is not None
                    ):
                        self.position_ned_m = (
                            cfg.radar_position_filter_alpha * measured_position
                            + (1.0 - cfg.radar_position_filter_alpha)
                            * self.position_ned_m
                        )
                        self.velocity_ned_mps = (
                            cfg.radar_velocity_filter_alpha * measured_velocity
                            + (1.0 - cfg.radar_velocity_filter_alpha)
                            * self.velocity_ned_mps
                        )
                    else:
                        self.position_ned_m = measured_position
                        self.velocity_ned_mps = measured_velocity
                    self.last_seen_s = time_s
                    self.last_age_s = 0.0
                    self.position_sigma_m = pos_sigma
                    self.velocity_sigma_mps = vel_sigma
                    self.valid = True

        detected = bool(
            self.valid
            and self.position_ned_m is not None
            and self.velocity_ned_mps is not None
            and self.last_seen_s is not None
            and time_s - self.last_seen_s <= cfg.radar_coast_s
        )
        locked = bool(detected and geometric_lock and not target_notching)
        if not detected or self.position_ned_m is None or self.velocity_ned_mps is None:
            return RadarPerception(
                detected=False,
                locked=False,
                track_position_ned_m=None,
                track_velocity_ned_mps=None,
                age_s=math.inf,
                position_sigma_m=math.inf,
                velocity_sigma_mps=math.inf,
                range_km=None,
                closure_mps=None,
            )
        relative = self.position_ned_m - observer.position_ned_m
        range_m = vector_norm(relative)
        los = unit_vector(relative)
        closure = -float(
            np.dot(self.velocity_ned_mps - observer.velocity_ned_mps, los)
        )
        return RadarPerception(
            detected=detected,
            locked=locked,
            track_position_ned_m=np.array(
                self.position_ned_m,
                dtype=float,
                copy=True,
            ),
            track_velocity_ned_mps=np.array(
                self.velocity_ned_mps,
                dtype=float,
                copy=True,
            ),
            age_s=float(time_s - self.last_seen_s)
            if self.last_seen_s is not None
            else math.inf,
            position_sigma_m=float(self.position_sigma_m),
            velocity_sigma_mps=float(self.velocity_sigma_mps),
            range_km=range_m / 1000.0,
            closure_mps=closure,
        )


class VisualSensor:
    """Short-range visual track with range-dependent noise and latency-free update."""

    def __init__(self, config: SensorConfig) -> None:
        self.config = config
        self.position_ned_m: np.ndarray | None = None
        self.velocity_ned_mps: np.ndarray | None = None
        self.last_seen_s: float | None = None
        self.position_sigma_m = math.inf
        self.velocity_sigma_mps = math.inf
        self.valid = False

    def reset(self) -> None:
        self.position_ned_m = None
        self.velocity_ned_mps = None
        self.last_seen_s = None
        self.position_sigma_m = math.inf
        self.velocity_sigma_mps = math.inf
        self.valid = False

    def update(
        self,
        *,
        observer: AircraftState,
        target: AircraftState,
        time_s: float,
        geometric_visibility: bool,
        rng: np.random.Generator,
    ) -> VisualPerception:
        cfg = self.config
        if geometric_visibility and observer.alive and target.alive:
            range_km = (
                vector_norm(target.position_ned_m - observer.position_ned_m)
                / 1000.0
            )
            pos_sigma = (
                cfg.visual_position_sigma_base_m
                + cfg.visual_position_sigma_per_km_m * range_km
            )
            vel_sigma = (
                cfg.visual_velocity_sigma_base_mps
                + cfg.visual_velocity_sigma_per_km_mps * range_km
            )
            measured_position = target.position_ned_m + rng.normal(
                0.0,
                pos_sigma,
                size=3,
            )
            measured_velocity = target.velocity_ned_mps + rng.normal(
                0.0,
                vel_sigma,
                size=3,
            )
            if self.valid and self.position_ned_m is not None and self.velocity_ned_mps is not None:
                self.position_ned_m = (
                    cfg.visual_position_filter_alpha * measured_position
                    + (1.0 - cfg.visual_position_filter_alpha)
                    * self.position_ned_m
                )
                self.velocity_ned_mps = (
                    cfg.visual_velocity_filter_alpha * measured_velocity
                    + (1.0 - cfg.visual_velocity_filter_alpha)
                    * self.velocity_ned_mps
                )
            else:
                self.position_ned_m = measured_position
                self.velocity_ned_mps = measured_velocity
            self.last_seen_s = time_s
            self.position_sigma_m = pos_sigma
            self.velocity_sigma_mps = vel_sigma
            self.valid = True
        else:
            self.valid = False

        if (
            not self.valid
            or self.position_ned_m is None
            or self.velocity_ned_mps is None
            or self.last_seen_s is None
        ):
            return VisualPerception(
                detected=False,
                track_position_ned_m=None,
                track_velocity_ned_mps=None,
                age_s=math.inf,
                position_sigma_m=math.inf,
                velocity_sigma_mps=math.inf,
                range_km=None,
                closure_mps=None,
            )
        relative = self.position_ned_m - observer.position_ned_m
        range_m = vector_norm(relative)
        los = unit_vector(relative)
        closure = -float(
            np.dot(self.velocity_ned_mps - observer.velocity_ned_mps, los)
        )
        return VisualPerception(
            detected=True,
            track_position_ned_m=np.array(
                self.position_ned_m,
                dtype=float,
                copy=True,
            ),
            track_velocity_ned_mps=np.array(
                self.velocity_ned_mps,
                dtype=float,
                copy=True,
            ),
            age_s=float(time_s - self.last_seen_s),
            position_sigma_m=float(self.position_sigma_m),
            velocity_sigma_mps=float(self.velocity_sigma_mps),
            range_km=range_m / 1000.0,
            closure_mps=closure,
        )


class RwrReceiver:
    """Radar-warning receiver with lock tone, launch count and coarse bearing."""

    def __init__(self, config: SensorConfig) -> None:
        self.config = config

    def observe(
        self,
        *,
        own: AircraftState,
        enemy_radar_lock: bool,
        incoming_missiles: list[Any],
        rng: np.random.Generator,
    ) -> RwrPerception:
        if not incoming_missiles:
            return RwrPerception(
                lock_warning=bool(enemy_radar_lock),
                missile_warning=False,
                warning=bool(enemy_radar_lock),
                missile_count=0,
                missile_bearing_error_rad=0.0,
            )
        nearest = min(
            incoming_missiles,
            key=lambda missile: vector_norm(
                missile.position_ned_m - own.position_ned_m
            ),
        )
        bearing_error = wrap_angle(
            bearing_to_points(own.position_ned_m, nearest.position_ned_m)
            - own.yaw_rad
            + float(
                rng.normal(
                    0.0,
                    math.radians(self.config.rwr_bearing_sigma_deg),
                )
            )
        )
        return RwrPerception(
            lock_warning=bool(enemy_radar_lock),
            missile_warning=True,
            warning=True,
            missile_count=len(incoming_missiles),
            missile_bearing_error_rad=float(bearing_error),
        )


class SensorSuite:
    """Two aircraft radar tracks, one visual track and the RWR receiver."""

    def __init__(self, config: SensorConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or SensorConfig()
        self.radars = [RadarSensor(self.config), RadarSensor(self.config)]
        self.visual = VisualSensor(self.config)
        self.rwr = RwrReceiver(self.config)
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for radar in self.radars:
            radar.reset()
        self.visual.reset()

    def update_radars(
        self,
        agents: list[AircraftState],
        *,
        time_s: float,
        dt: float,
    ) -> list[RadarPerception]:
        if len(agents) != 2:
            raise ValueError("SensorSuite radar update expects two aircraft.")
        perceptions: list[RadarPerception] = []
        for index in range(2):
            observer = agents[index]
            target = agents[1 - index]
            relative = target.position_ned_m - observer.position_ned_m
            range_m = vector_norm(relative)
            los = unit_vector(relative)
            angle = math.degrees(
                math.acos(
                    clamp(
                        float(
                            np.dot(
                                unit_vector(observer.forward()),
                                los,
                            )
                        ),
                        -1.0,
                        1.0,
                    )
                )
            )
            target_speed = max(target.speed_mps, 1e-6)
            target_velocity_dir = target.velocity_ned_mps / target_speed
            target_notching = bool(
                range_m / 1000.0 >= self.config.radar_notch_min_range_km
                and abs(float(np.dot(target_velocity_dir, los))) <= 0.28
            )
            geometry = bool(
                observer.alive
                and target.alive
                and range_m / 1000.0 <= self.config.radar_range_km
                and angle <= self.config.radar_gimbal_deg
            )
            perceptions.append(
                self.radars[index].update(
                    observer=observer,
                    target=target,
                    time_s=time_s,
                    dt=dt,
                    geometric_visibility=geometry,
                    geometric_lock=geometry,
                    target_notching=target_notching,
                    rng=self.rng,
                )
            )
        return perceptions

    def update_visual(
        self,
        observer: AircraftState,
        target: AircraftState,
        *,
        time_s: float,
    ) -> VisualPerception:
        range_km = (
            vector_norm(target.position_ned_m - observer.position_ned_m)
            / 1000.0
        )
        visible = bool(
            observer.alive
            and target.alive
            and range_km <= self.config.visual_range_km
        )
        return self.visual.update(
            observer=observer,
            target=target,
            time_s=time_s,
            geometric_visibility=visible,
            rng=self.rng,
        )

    def observe_rwr(
        self,
        *,
        own: AircraftState,
        enemy_radar_lock: bool,
        incoming_missiles: list[Any],
    ) -> RwrPerception:
        return self.rwr.observe(
            own=own,
            enemy_radar_lock=enemy_radar_lock,
            incoming_missiles=incoming_missiles,
            rng=self.rng,
        )


@dataclass
class TrackState:
    valid: bool = False
    lock: bool = False
    position_ned_m: np.ndarray | None = None
    velocity_ned_mps: np.ndarray | None = None
    age_s: float = math.inf
    quality: float = 0.0
    source: str = "none"
    position_sigma_m: float = math.inf
    velocity_sigma_mps: float = math.inf


@dataclass
class RwrState:
    emitter_warning: bool = False
    lock_warning: bool = False
    launch_warning: bool = False
    signal_strength: float = 0.0
    launch_strength: float = 0.0
    bearing_rad: float = 0.0
    launch_bearing_rad: float = 0.0
    contact_age_s: float = math.inf
    launch_age_s: float = math.inf


class RadarRWRModel:
    """Compatibility facade used by BVREnv's sensor-mode observations.

    Each observer owns an independent radar and visual track. RWR state is
    driven by the *other observer's radar track* and explicit launch warnings;
    it contains signal strength and coarse bearing, never missile range,
    seeker lock or datalink status.
    """

    def __init__(
        self,
        config: SensorConfig | None = None,
        *,
        n_observers: int = 2,
    ) -> None:
        if n_observers != 2:
            raise ValueError("RadarRWRModel currently supports two observers.")
        self.config = config or SensorConfig()
        self.radars = [RadarSensor(self.config), RadarSensor(self.config)]
        self.visuals = [VisualSensor(self.config), VisualSensor(self.config)]
        self.tracks = [TrackState(), TrackState()]
        self.rwr = [RwrState(), RwrState()]
        self.rng = np.random.default_rng(0)
        self.time_s = 0.0

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed ^ 0x5A17)
        for radar in self.radars:
            radar.reset()
        for visual in self.visuals:
            visual.reset()
        self.tracks = [TrackState(), TrackState()]
        self.rwr = [RwrState(), RwrState()]
        self.time_s = 0.0

    def update(
        self,
        agents: list[AircraftState],
        *,
        time_s: float,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> list[TrackState]:
        del rng  # Sensor randomness is independent of combat dispersion RNG.
        if len(agents) != 2:
            raise ValueError("RadarRWRModel.update expects two aircraft.")
        self.time_s = float(time_s)
        for index in range(2):
            previous_track = self.tracks[index]
            observer = agents[index]
            target = agents[1 - index]
            relative = target.position_ned_m - observer.position_ned_m
            range_m = vector_norm(relative)
            los = unit_vector(relative)
            angle_deg = math.degrees(
                math.acos(
                    clamp(
                        float(np.dot(unit_vector(observer.forward()), los)),
                        -1.0,
                        1.0,
                    )
                )
            )
            target_speed = max(target.speed_mps, 1e-6)
            target_dir = target.velocity_ned_mps / target_speed
            target_notching = bool(
                range_m / 1000.0 >= self.config.radar_notch_min_range_km
                and abs(float(np.dot(target_dir, los))) <= 0.28
            )
            geometry = bool(
                observer.alive
                and target.alive
                and range_m / 1000.0 <= self.config.radar_range_km
                and angle_deg <= self.config.radar_gimbal_deg
            )
            radar_perception = self.radars[index].update(
                observer=observer,
                target=target,
                time_s=time_s,
                dt=dt,
                geometric_visibility=geometry,
                geometric_lock=geometry,
                target_notching=target_notching,
                rng=self.rng,
            )
            visual_perception = self.visuals[index].update(
                observer=observer,
                target=target,
                time_s=time_s,
                geometric_visibility=bool(
                    observer.alive
                    and target.alive
                    and range_m / 1000.0 <= self.config.visual_range_km
                ),
                rng=self.rng,
            )
            track = TrackState(
                valid=False,
                lock=False,
                position_ned_m=(
                    previous_track.position_ned_m.copy()
                    if previous_track.position_ned_m is not None
                    else None
                ),
                velocity_ned_mps=(
                    previous_track.velocity_ned_mps.copy()
                    if previous_track.velocity_ned_mps is not None
                    else None
                ),
                age_s=(
                    previous_track.age_s + max(0.0, float(dt))
                    if math.isfinite(previous_track.age_s)
                    else math.inf
                ),
                quality=0.0,
                source=(
                    "memory"
                    if previous_track.position_ned_m is not None
                    else "none"
                ),
                position_sigma_m=math.inf,
                velocity_sigma_mps=math.inf,
            )
            if visual_perception.detected:
                track.valid = True
                track.lock = bool(radar_perception.locked)
                track.position_ned_m = visual_perception.track_position_ned_m
                track.velocity_ned_mps = visual_perception.track_velocity_ned_mps
                track.age_s = visual_perception.age_s
                track.position_sigma_m = visual_perception.position_sigma_m
                track.velocity_sigma_mps = visual_perception.velocity_sigma_mps
                track.quality = float(
                    clamp(
                        1.0
                        / (
                            1.0
                            + visual_perception.position_sigma_m / 180.0
                            + visual_perception.velocity_sigma_mps / 80.0
                        ),
                        0.0,
                        1.0,
                    )
                )
                track.source = "visual"
            elif radar_perception.detected:
                track.valid = True
                track.lock = radar_perception.locked
                track.position_ned_m = radar_perception.track_position_ned_m
                track.velocity_ned_mps = radar_perception.track_velocity_ned_mps
                track.age_s = radar_perception.age_s
                track.position_sigma_m = radar_perception.position_sigma_m
                track.velocity_sigma_mps = radar_perception.velocity_sigma_mps
                track.quality = float(
                    clamp(
                        1.0
                        / (
                            1.0
                            + radar_perception.position_sigma_m / 1800.0
                            + radar_perception.velocity_sigma_mps / 90.0
                        ),
                        0.0,
                        1.0,
                    )
                )
                track.source = "radar"
            self.tracks[index] = track

        # RWR receives the other aircraft's radar emission state.
        for index in range(2):
            own = agents[index]
            enemy = agents[1 - index]
            state = self.rwr[index]
            enemy_track = self.tracks[1 - index]
            state.emitter_warning = bool(enemy_track.valid)
            state.lock_warning = bool(enemy_track.lock)
            true_range = vector_norm(
                enemy.position_ned_m - own.position_ned_m
            )
            state.signal_strength = float(
                clamp(
                    1.0 - true_range / (self.config.radar_range_km * 1300.0),
                    0.0,
                    1.0,
                )
            )
            state.bearing_rad = wrap_angle(
                bearing_to_points(own.position_ned_m, enemy.position_ned_m)
                + float(
                    np.random.default_rng(
                        int(self.time_s * 1000) + index
                    ).normal(
                        0.0,
                        math.radians(self.config.rwr_bearing_sigma_deg),
                    )
                )
            )
            state.contact_age_s = 0.0 if state.emitter_warning else math.inf
            if math.isfinite(state.launch_age_s):
                state.launch_age_s += max(0.0, float(dt))
                if state.launch_warning:
                    state.launch_strength *= math.exp(
                        -0.012 * max(0.0, float(dt))
                    )
                if state.launch_age_s > self.config.rwr_launch_memory_s:
                    state.launch_warning = False
                    state.launch_strength = 0.0
                    state.launch_age_s = math.inf
        return self.tracks

    def notify_launch(
        self,
        *,
        target_index: int,
        shooter: AircraftState,
        target: AircraftState,
        time_s: float,
        rng: np.random.Generator | None = None,
    ) -> None:
        del rng
        range_m = vector_norm(
            shooter.position_ned_m - target.position_ned_m
        )
        state = self.rwr[target_index]
        state.launch_warning = True
        state.launch_age_s = 0.0
        state.launch_strength = float(
            clamp(
                1.05 - range_m / 115_000.0,
                0.12,
                1.0,
            )
        )
        state.launch_bearing_rad = wrap_angle(
            bearing_to_points(
                target.position_ned_m,
                shooter.position_ned_m,
            )
            + float(
                np.random.default_rng(
                    int(time_s * 1000) + target_index + 97
                ).normal(
                    0.0,
                    math.radians(self.config.rwr_bearing_sigma_deg),
                )
            )
        )

    def update_incoming(
        self,
        agents: list[AircraftState],
        missiles: list[Any],
        *,
        time_s: float,
    ) -> None:
        """Update RWR launch signal strength from live missile emitters.

        Only strength, coarse bearing and warning age are exposed to the
        aircraft. Missile range/velocity themselves never leave this method.
        """
        for target_index in range(2):
            own = agents[target_index]
            incoming = [
                missile
                for missile in missiles
                if missile.alive and int(missile.target_index) == target_index
            ]
            illuminated_incoming = [
                missile
                for missile in incoming
                if self.tracks[int(missile.owner_index)].lock
            ]
            state = self.rwr[target_index]
            if not illuminated_incoming:
                if state.launch_warning:
                    # Semi-active SARH has no autonomous seeker. Once the
                    # launch aircraft stops illumination, the RWR launch tone
                    # is no longer supported even if the ballistic missile is
                    # still physically in the air.
                    state.launch_warning = False
                    state.launch_strength = 0.0
                    # Retain launch age as a tactical hazard memory. The
                    # missile may reacquire if illumination is restored later.
                continue
            nearest = min(
                illuminated_incoming,
                key=lambda missile: vector_norm(
                    missile.position_ned_m - own.position_ned_m
                ),
            )
            range_km = (
                vector_norm(nearest.position_ned_m - own.position_ned_m)
                / 1000.0
            )
            state.launch_warning = True
            state.launch_strength = float(
                clamp(1.05 - range_km / 75.0, 0.10, 1.0)
            )
            state.launch_bearing_rad = wrap_angle(
                bearing_to_points(
                    own.position_ned_m,
                    nearest.position_ned_m,
                )
                + float(
                    np.random.default_rng(
                        int(time_s * 1000) + target_index + 193
                    ).normal(
                        0.0,
                        math.radians(self.config.rwr_bearing_sigma_deg),
                    )
                )
            )

    def track_snapshot(self, index: int) -> dict[str, Any]:
        track = self.tracks[index]
        return {
            "valid": track.valid,
            "lock": track.lock,
            "position_ned_m": (
                [float(value) for value in track.position_ned_m]
                if track.position_ned_m is not None
                else None
            ),
            "velocity_ned_mps": (
                [float(value) for value in track.velocity_ned_mps]
                if track.velocity_ned_mps is not None
                else None
            ),
            "age_s": (
                float(track.age_s) if math.isfinite(track.age_s) else None
            ),
            "quality": float(track.quality),
            "source": track.source,
            "position_sigma_m": (
                float(track.position_sigma_m)
                if math.isfinite(track.position_sigma_m)
                else None
            ),
            "velocity_sigma_mps": (
                float(track.velocity_sigma_mps)
                if math.isfinite(track.velocity_sigma_mps)
                else None
            ),
        }

    def rwr_snapshot(self, index: int) -> dict[str, Any]:
        data = asdict(self.rwr[index])
        return {
            key: (
                float(value)
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                else value
            )
            for key, value in data.items()
        }

