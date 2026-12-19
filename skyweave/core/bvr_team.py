"""4v4 sensor-only BVR team engagement slice.

Each of four wingmen owns an independent radar, RWR, two SARH rounds and
flight state. Fire-control target assignment is deconflicted across the
formation; confirmed kills are shared by datalink so surviving wingmen
re-assign without ever reading enemy ground-truth positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .bvr import BVREnv
from .bvr_duel import (
    DUEL_OBSERVATION_NAMES,
    OPTION_BEAM_LEFT,
    OPTION_BEAM_RIGHT,
    OPTION_CRANK_LEFT,
    OPTION_CRANK_RIGHT,
    OPTION_DRAG,
    OPTION_LAUNCH_INTERCEPT,
    OPTION_NOTCH_LEFT,
    OPTION_NOTCH_RIGHT,
    OPTION_PRESS_DRY,
)
from .decision import FlightTarget
from .fdm.kinematic import KinematicFDM
from .geometry import (
    G0,
    bearing_to_points,
    clamp,
    forward_vector,
    lead_pursuit_heading,
    unit_vector,
    vector_norm,
    wrap_angle,
)
from .missiles import MissileConfig, MissileModel, MissileState
from .sensors import RadarSensor, SensorConfig, TrackState
from .state import AircraftState


@dataclass
class TeamRwrState:
    emitter_warning: bool = False
    lock_warning: bool = False
    launch_warning: bool = False
    signal_strength: float = 0.0
    launch_strength: float = 0.0
    bearing_rad: float = 0.0
    launch_bearing_rad: float = 0.0
    contact_age_s: float = math.inf
    launch_age_s: float = math.inf


class TeamBVREnv:
    """Symmetric 4v4 BVR environment with explainable option actions."""

    def __init__(
        self,
        *,
        seed: int = 0,
        n_per_side: int = 4,
        max_time_s: float = 210.0,
        sensor_config: SensorConfig | None = None,
        missile_config: MissileConfig | None = None,
        safety_supervisor: bool = True,
    ) -> None:
        if n_per_side < 1:
            raise ValueError("n_per_side must be positive.")
        self.base_seed = int(seed)
        self.n_per_side = int(n_per_side)
        self.n_agents = 2 * self.n_per_side
        self.max_time_s = float(max_time_s)
        self.sensor_config = sensor_config or SensorConfig()
        self.missile_model = MissileModel(missile_config)
        self.safety_supervisor = bool(safety_supervisor)
        self.rwr_reaction_delay_s = 1.0
        self.observation_names = DUEL_OBSERVATION_NAMES
        self.dt = 0.5
        self.rng = np.random.default_rng(seed)
        self.tactical = BVREnv(seed=seed).tactical
        self.radars = [RadarSensor(self.sensor_config) for _ in range(self.n_agents)]
        self.agents: list[AircraftState] = []
        self.fdms: list[KinematicFDM] = []
        self.tracks: list[TrackState] = []
        self.rwr: list[TeamRwrState] = []
        self.targets = [-1] * self.n_agents
        self.missiles: list[MissileState] = []
        self.missile_guidance: dict[int, tuple[bool, bool, bool]] = {}
        self.missile_loss_reported: set[int] = set()
        self.next_missile_id = 1
        self.launch_cooldown = np.zeros(self.n_agents, dtype=float)
        self.countermeasure_cooldown = np.zeros(self.n_agents, dtype=float)
        self.max_missiles = 2
        self.max_flares = 16
        self.time_s = 0.0
        self.done = False
        self.termination_reason: str | None = None
        self.stats = self._empty_stats()

    def _empty_stats(self) -> dict[str, Any]:
        return {
            "launches": np.zeros(self.n_agents, dtype=int),
            "hits": np.zeros(self.n_agents, dtype=int),
            "expired": np.zeros(self.n_agents, dtype=int),
            "guidance_lost": np.zeros(self.n_agents, dtype=int),
            "chaff": np.zeros(self.n_agents, dtype=int),
            "safety_overrides": np.zeros(self.n_agents, dtype=int),
            "guided_steps": np.zeros(self.n_agents, dtype=int),
            "alive_missile_steps": np.zeros(self.n_agents, dtype=int),
            "launches_by_team": np.zeros(2, dtype=int),
        }

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.base_seed = int(seed)
            self.rng = np.random.default_rng(self.base_seed)
        self.agents = []
        self.fdms = []
        self.tracks = [TrackState() for _ in range(self.n_agents)]
        self.rwr = [TeamRwrState() for _ in range(self.n_agents)]
        self.radars = [
            RadarSensor(self.sensor_config) for _ in range(self.n_agents)
        ]
        for index in range(self.n_agents):
            side = index // self.n_per_side
            slot = index % self.n_per_side
            y_offset = (slot - (self.n_per_side - 1) / 2.0) * 3500.0
            x_offset = -y_offset * 1.3
            altitude = 7800.0 + (slot % 2) * 550.0 + float(self.rng.uniform(-180.0, 180.0))
            if side == 0:
                position = np.array(
                    [-42_000.0 + x_offset, y_offset, -altitude],
                    dtype=float,
                )
                yaw = 0.0
                velocity = forward_vector(0.0, 0.0, yaw) * 255.0
            else:
                position = np.array(
                    [42_000.0 - x_offset, y_offset, -altitude],
                    dtype=float,
                )
                yaw = math.pi
                velocity = forward_vector(0.0, 0.0, yaw) * 255.0
            self.agents.append(
                AircraftState(
                    entity_id=f"{'blue' if side == 0 else 'red'}_{slot}",
                    team="blue" if side == 0 else "red",
                    position_ned_m=position,
                    velocity_ned_mps=velocity,
                    yaw_rad=yaw,
                    pitch_rad=0.0,
                    flares=self.max_flares,
                    missiles=self.max_missiles,
                )
            )
            self.fdms.append(KinematicFDM(max_load_factor=7.0))
        self._assign_targets()
        self.missiles = []
        self.missile_guidance = {}
        self.missile_loss_reported = set()
        self.next_missile_id = 1
        self.launch_cooldown[:] = 0.0
        self.countermeasure_cooldown[:] = 0.0
        self.time_s = 0.0
        self.done = False
        self.termination_reason = None
        self.stats = self._empty_stats()
        self._update_sensors(dt=0.0)
        return self.observations(), {
            "observation_names": self.observation_names,
            "targets": list(self.targets),
            "team_sizes": [self.n_per_side, self.n_per_side],
        }

    def _side_indices(self, side: int) -> list[int]:
        start = side * self.n_per_side
        return list(range(start, start + self.n_per_side))

    def _assign_targets(self) -> None:
        for side in (0, 1):
            own = [i for i in self._side_indices(side) if self.agents[i].alive]
            enemy = [
                i
                for i in self._side_indices(1 - side)
                if self.agents[i].alive
            ]
            for order, own_index in enumerate(own):
                new_target = enemy[order % len(enemy)] if enemy else -1
                if self.targets[own_index] != new_target:
                    self.radars[own_index].reset()
                self.targets[own_index] = new_target
            for dead_index in self._side_indices(side):
                if not self.agents[dead_index].alive:
                    self.targets[dead_index] = -1

    def _sensor_geometry(
        self,
        observer_index: int,
        target_index: int,
    ) -> tuple[bool, bool, bool]:
        observer = self.agents[observer_index]
        target = self.agents[target_index]
        relative = target.position_ned_m - observer.position_ned_m
        range_km = vector_norm(relative) / 1000.0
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
            range_km >= self.sensor_config.radar_notch_min_range_km
            and abs(float(np.dot(target_dir, los))) <= 0.28
        )
        geometry = bool(
            observer.alive
            and target.alive
            and range_km <= self.sensor_config.radar_range_km
            and angle_deg <= self.sensor_config.radar_gimbal_deg
        )
        return geometry, geometry, target_notching

    def _update_sensors(self, *, dt: float) -> None:
        self.time_s += dt
        for index in range(self.n_agents):
            target_index = self.targets[index]
            previous = self.tracks[index]
            track = TrackState(
                valid=False,
                lock=False,
                position_ned_m=(
                    previous.position_ned_m.copy()
                    if previous.position_ned_m is not None
                    else None
                ),
                velocity_ned_mps=(
                    previous.velocity_ned_mps.copy()
                    if previous.velocity_ned_mps is not None
                    else None
                ),
                age_s=previous.age_s + max(dt, 0.0),
                source=previous.source,
            )
            if target_index >= 0 and self.agents[index].alive:
                geometry, geometric_lock, notching = self._sensor_geometry(
                    index,
                    target_index,
                )
                perception = self.radars[index].update(
                    observer=self.agents[index],
                    target=self.agents[target_index],
                    time_s=self.time_s,
                    dt=dt,
                    geometric_visibility=geometry,
                    geometric_lock=geometric_lock,
                    target_notching=notching,
                    rng=self.rng,
                )
                if perception.detected and perception.track_position_ned_m is not None:
                    track.valid = True
                    track.lock = perception.locked
                    track.position_ned_m = perception.track_position_ned_m
                    track.velocity_ned_mps = perception.track_velocity_ned_mps
                    track.age_s = perception.age_s
                    track.position_sigma_m = perception.position_sigma_m
                    track.velocity_sigma_mps = perception.velocity_sigma_mps
                    track.quality = clamp(
                        1.0
                        / (
                            1.0
                            + perception.position_sigma_m / 1800.0
                            + perception.velocity_sigma_mps / 90.0
                        ),
                        0.0,
                        1.0,
                    )
                    track.source = "radar"
                    track.scan_mode = perception.scan_mode
                    track.scan_block = perception.scan_block
                    track.track_quality = perception.track_quality
                    track.notch_timer_s = perception.notch_timer_s
                    track.clutter_strength = perception.clutter_strength
            if index < self.n_agents:
                self.tracks[index] = track

        # RWR receiver state and guided-support bookkeeping.
        for index in range(self.n_agents):
            own = self.agents[index]
            state = self.rwr[index]
            if math.isfinite(state.launch_age_s):
                state.launch_age_s += max(dt, 0.0)
            if not own.alive:
                state.emitter_warning = False
                state.lock_warning = False
                state.launch_warning = False
                continue
            emitters = [
                shooter_index
                for shooter_index in self._side_indices(1 - index // self.n_per_side)
                if self.agents[shooter_index].alive
                and self.targets[shooter_index] == index
                and self.tracks[shooter_index].valid
            ]
            locking_shooters = [
                shooter_index
                for shooter_index in emitters
                if self.tracks[shooter_index].lock
            ]
            state.emitter_warning = bool(emitters)
            state.lock_warning = bool(locking_shooters)
            incoming = [
                missile
                for missile in self.missiles
                if missile.alive
                and missile.target_index == index
                and self.missile_guidance.get(
                    missile.missile_id,
                    (False, False, False),
                )[0]
            ]
            state.launch_warning = bool(incoming)
            if incoming:
                nearest = min(
                    incoming,
                    key=lambda missile: vector_norm(
                        missile.position_ned_m - own.position_ned_m
                    ),
                )
                state.launch_strength = float(
                    clamp(
                        1.05
                        - vector_norm(
                            nearest.position_ned_m - own.position_ned_m
                        )
                        / 75_000.0,
                        0.10,
                        1.0,
                    )
                )
                state.launch_bearing_rad = wrap_angle(
                    bearing_to_points(
                        own.position_ned_m,
                        nearest.position_ned_m,
                    )
                    + float(
                        self.rng.normal(
                            0.0,
                            math.radians(self.sensor_config.rwr_bearing_sigma_deg),
                        )
                    )
                )
            else:
                state.launch_strength = 0.0
            emitter = (
                locking_shooters[-1]
                if locking_shooters
                else (emitters[-1] if emitters else None)
            )
            if emitter is not None:
                state.bearing_rad = wrap_angle(
                    bearing_to_points(
                        own.position_ned_m,
                        self.agents[emitter].position_ned_m,
                    )
                    + float(
                        self.rng.normal(
                            0.0,
                            math.radians(self.sensor_config.rwr_bearing_sigma_deg),
                        )
                    )
                )
                state.signal_strength = float(
                    clamp(
                        1.0
                        - vector_norm(
                            self.agents[emitter].position_ned_m
                            - own.position_ned_m
                        )
                        / 156_000.0,
                        0.0,
                        1.0,
                    )
                )
                state.contact_age_s = 0.0
            else:
                state.signal_strength = 0.0
                state.contact_age_s = (
                    state.contact_age_s + max(dt, 0.0)
                    if math.isfinite(state.contact_age_s)
                    else math.inf
                )
        for index in range(self.n_agents):
            outgoing = [
                missile
                for missile in self.missiles
                if missile.alive and missile.owner_index == index
            ]
            if outgoing:
                self.stats["alive_missile_steps"][index] += 1
                if any(
                    self.missile_guidance.get(
                        missile.missile_id,
                        (False, False, False),
                    )[0]
                    for missile in outgoing
                ):
                    self.stats["guided_steps"][index] += 1

    def _track_metrics(self, index: int) -> dict[str, Any] | None:
        track = self.tracks[index]
        if (
            not track.valid
            or track.position_ned_m is None
            or track.velocity_ned_mps is None
        ):
            return None
        own = self.agents[index]
        position = np.asarray(track.position_ned_m, dtype=float)
        velocity = np.asarray(track.velocity_ned_mps, dtype=float)
        relative = position - own.position_ned_m
        range_m = max(vector_norm(relative), 1e-6)
        los = unit_vector(relative)
        bearing = bearing_to_points(own.position_ned_m, position)
        bearing_error = wrap_angle(bearing - own.yaw_rad)
        angle_off = math.degrees(
            math.acos(
                clamp(
                    float(np.dot(unit_vector(own.forward()), los)),
                    -1.0,
                    1.0,
                )
            )
        )
        target_speed = vector_norm(velocity)
        if target_speed > 20.0:
            aspect = math.degrees(
                math.acos(
                    clamp(
                        float(np.dot(unit_vector(velocity), -los)),
                        -1.0,
                        1.0,
                    )
                )
            )
        else:
            aspect = 90.0
        closure = -float(np.dot(velocity - own.velocity_ned_mps, los))
        target_energy = -position[2] + target_speed**2 / (2.0 * G0)
        return {
            "position": position,
            "velocity": velocity,
            "relative": relative,
            "range_m": range_m,
            "range_km": range_m / 1000.0,
            "closure": closure,
            "bearing": bearing,
            "bearing_error": bearing_error,
            "angle_off": angle_off,
            "aspect": aspect,
            "energy_advantage": own.energy_height_m(G0) - target_energy,
        }

    def _launch_ready(self, index: int, metrics: dict[str, Any] | None) -> bool:
        own = self.agents[index]
        if (
            not own.alive
            or own.missiles <= 0
            or not self.tracks[index].lock
            or metrics is None
            or self.launch_cooldown[index] > 0.0
        ):
            return False
        return bool(
            5.0 <= metrics["range_km"] <= 50.0
            and metrics["aspect"] <= 75.0
        )

    def _dlz_quality(
        self,
        index: int,
        metrics: dict[str, Any] | None,
    ) -> float:
        if metrics is None or not self.tracks[index].lock:
            return 0.0
        range_score = clamp(
            1.0 - max(metrics["range_km"] - 10.0, 0.0) / 40.0,
            0.0,
            1.0,
        )
        aspect_score = 1.0 - clamp(metrics["aspect"] / 90.0, 0.0, 1.0)
        closure_score = clamp(metrics["closure"] / 550.0, 0.0, 1.0)
        energy_score = clamp(
            0.5 + metrics["energy_advantage"] / 10_000.0,
            0.0,
            1.0,
        )
        return clamp(
            0.20
            + 0.45 * range_score
            + 0.15 * aspect_score
            + 0.10 * closure_score
            + 0.05 * energy_score
            + 0.05,
            0.0,
            1.0,
        )

    def observations(self) -> np.ndarray:
        observations = np.zeros(
            (self.n_agents, len(self.observation_names)),
            dtype=np.float32,
        )
        self._active_index = 0
        for index in range(self.n_agents):
            self._active_index = index
            values: dict[str, float] = {}
            own = self.agents[index]
            metrics = self._track_metrics(index)
            track = self.tracks[index]
            rwr = self.rwr[index]
            values.update(
                {
                    "own_health": own.health,
                    "fuel_fraction": own.fuel_fraction,
                    "flares_fraction": own.flares / max(self.max_flares, 1),
                    "missiles_fraction": own.missiles / max(self.max_missiles, 1),
                    "own_speed_norm": own.speed_mps / 400.0,
                    "own_altitude_norm": own.altitude_m / 15_000.0,
                    "sin_yaw": math.sin(own.yaw_rad),
                    "cos_yaw": math.cos(own.yaw_rad),
                    "flight_path_angle_norm": own.pitch_rad / 0.7,
                    "load_factor_norm": own.load_factor / 9.0,
                    "target_detected": float(metrics is not None),
                    "radar_lock": float(track.lock),
                    "rwr_warning": float(
                        rwr.emitter_warning
                        or rwr.lock_warning
                        or rwr.launch_warning
                    ),
                    "enemy_radar_lock": float(rwr.lock_warning),
                    "missile_inbound": float(rwr.launch_warning),
                    "within_launch_envelope": float(
                        self._launch_ready(index, metrics)
                    ),
                    "within_visual_range": float(
                        metrics is not None and metrics["range_km"] <= 10.0
                    ),
                    "time_remaining_norm": clamp(
                        (self.max_time_s - self.time_s) / self.max_time_s,
                        0.0,
                        1.0,
                    ),
                    "phase_bvr": 1.0,
                }
            )
            if metrics is not None:
                values.update(
                    {
                        "range_km_norm": metrics["range_km"] / 120.0,
                        "relative_north_norm": metrics["relative"][0] / 120_000.0,
                        "relative_east_norm": metrics["relative"][1] / 120_000.0,
                        "relative_down_norm": metrics["relative"][2] / 20_000.0,
                        "closure_norm": metrics["closure"] / 800.0,
                        "bearing_error_norm": metrics["bearing_error"] / math.pi,
                        "angle_off_norm": metrics["angle_off"] / 180.0,
                        "target_aspect_norm": metrics["aspect"] / 180.0,
                        "relative_altitude_norm": (
                            -metrics["position"][2] - own.altitude_m
                        )
                        / 10_000.0,
                        "relative_speed_norm": (
                            vector_norm(metrics["velocity"]) - own.speed_mps
                        )
                        / 200.0,
                        "energy_advantage_norm": metrics["energy_advantage"]
                        / 20_000.0,
                    }
                )
            else:
                values.update(
                    {
                        "range_km_norm": 1.0,
                        "angle_off_norm": 1.0,
                        "target_aspect_norm": 0.5,
                    }
                )
            rwr_bearing = (
                wrap_angle(
                    (
                        rwr.launch_bearing_rad
                        if rwr.launch_warning
                        else rwr.bearing_rad
                    )
                    - own.yaw_rad
                )
                / math.pi
                if rwr.lock_warning or rwr.launch_warning
                else 0.0
            )
            values.update(
                {
                    "rwr_signal_strength_norm": rwr.signal_strength,
                    "rwr_emitter_bearing_norm": rwr_bearing,
                    "rwr_contact_age_norm": 0.0
                    if rwr.lock_warning
                    else (
                        clamp(rwr.contact_age_s / 10.0, 0.0, 1.0)
                        if math.isfinite(rwr.contact_age_s)
                        else 1.0
                    ),
                    "rwr_launch_age_norm": (
                        clamp(rwr.launch_age_s / 12.0, 0.0, 1.0)
                        if math.isfinite(rwr.launch_age_s)
                        else 1.0
                    ),
                    "rwr_launch_signal_strength_norm": rwr.launch_strength,
                    "radar_track_age_norm": (
                        clamp(track.age_s / 6.0, 0.0, 1.0)
                        if math.isfinite(track.age_s)
                        else 1.0
                    ),
                    "radar_track_quality_est": track.quality if track.valid else 0.0,
                    "target_intercept_turn_cue": (
                        wrap_angle(metrics["bearing"] - own.yaw_rad) / math.pi
                        if metrics is not None
                        else 0.0
                    ),
                    "recommended_speed_cue": clamp(
                        (285.0 - own.speed_mps) / 60.0,
                        -1.0,
                        1.0,
                    ),
                    "launch_ready": float(self._launch_ready(index, metrics)),
                    "countermeasure_ready": float(
                        own.flares > 0
                        and self.countermeasure_cooldown[index] <= 0.0
                    ),
                    "launch_cooldown_norm": self.launch_cooldown[index] / 1.5,
                    "countermeasure_cooldown_norm": (
                        self.countermeasure_cooldown[index] / 1.5
                    ),
                    "previous_heading_action": 0.0,
                    "previous_flight_path_action": 0.0,
                    "previous_speed_action": 0.0,
                    "previous_weapon_action": 0.0,
                }
            )
            dlz = self._dlz_quality(index, metrics)
            outgoing = [
                missile
                for missile in self.missiles
                if missile.alive and missile.owner_index == index
            ]
            own_supported = bool(
                outgoing
                and track.lock
                and any(
                    self.missile_guidance.get(
                        missile.missile_id,
                        (False, False, False),
                    )[0]
                    for missile in outgoing
                )
            )
            values.update(
                {
                    "duel_launch_ready": float(
                        self._launch_ready(index, metrics)
                    ),
                    "duel_dlz_quality": dlz,
                    "duel_est_range_norm": (
                        clamp(metrics["range_km"] / 120.0, 0.0, 1.0)
                        if metrics is not None
                        else 0.0
                    ),
                    "duel_est_closure_norm": (
                        clamp(metrics["closure"] / 800.0, -1.0, 1.0)
                        if metrics is not None
                        else 0.0
                    ),
                    "duel_est_ata_norm": (
                        clamp(metrics["angle_off"] / 180.0, 0.0, 1.0)
                        if metrics is not None
                        else 0.0
                    ),
                    "duel_est_aspect_norm": (
                        clamp(metrics["aspect"] / 180.0, 0.0, 1.0)
                        if metrics is not None
                        else 0.0
                    ),
                    "duel_energy_norm": (
                        clamp(metrics["energy_advantage"] / 10_000.0, -1.0, 1.0)
                        if metrics is not None
                        else 0.0
                    ),
                    "duel_own_outgoing": float(bool(outgoing)),
                    "duel_own_supported": float(own_supported),
                    "duel_rwr_launch_warning": float(rwr.launch_warning),
                    "duel_rwr_search_warning": float(
                        rwr.emitter_warning
                        and not rwr.lock_warning
                        and not rwr.launch_warning
                    ),
                    "duel_rwr_lock_warning": float(
                        rwr.lock_warning and not rwr.launch_warning
                    ),
                    "duel_rwr_strength": rwr.signal_strength,
                    "duel_rwr_bearing_norm": rwr_bearing,
                    "duel_launch_memory_norm": (
                        clamp(rwr.launch_age_s / 75.0, 0.0, 1.0)
                        if math.isfinite(rwr.launch_age_s)
                        else 1.0
                    ),
                    "duel_radar_stt_active": float(track.lock),
                    "duel_radar_scan_block_norm": track.scan_block
                    / max(self.sensor_config.radar_scan_blocks - 1, 1),
                    "duel_radar_notch_timer_norm": clamp(
                        track.notch_timer_s
                        / max(self.sensor_config.radar_notch_break_s, 1e-6),
                        0.0,
                        1.0,
                    ),
                    "duel_ground_clutter_norm": track.clutter_strength,
                }
            )
            for name in self.observation_names:
                values.setdefault(name, 0.0)
            observations[index] = np.asarray(
                [values[name] for name in self.observation_names],
                dtype=np.float32,
            )
        return observations

    def _side_right(self, own: AircraftState, bearing: float) -> bool:
        return wrap_angle(bearing - own.yaw_rad) >= 0.0

    def _safety_option(
        self,
        index: int,
        requested: int,
        metrics: dict[str, Any] | None,
    ) -> int:
        if not self.safety_supervisor:
            return requested
        rwr = self.rwr[index]
        if not (
            rwr.launch_warning
            and math.isfinite(rwr.launch_age_s)
            and rwr.launch_age_s + 1e-9 >= self.rwr_reaction_delay_s
        ):
            return requested
        own = self.agents[index]
        supported = [
            missile
            for missile in self.missiles
            if missile.alive
            and missile.owner_index == index
            and self.missile_guidance.get(
                missile.missile_id,
                (False, False, False),
            )[0]
        ]
        own_age = max((missile.age_s for missile in supported), default=-1.0)
        incoming_age = (
            float(rwr.launch_age_s)
            if math.isfinite(rwr.launch_age_s)
            else 0.0
        )
        if (
            supported
            and self.tracks[index].lock
            and own_age >= incoming_age + 1.0
        ):
            if requested in (OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT):
                return requested
            target_bearing = (
                metrics["bearing"] if metrics is not None else own.yaw_rad
            )
            return (
                OPTION_CRANK_RIGHT
                if self._side_right(own, target_bearing)
                else OPTION_CRANK_LEFT
            )
        if requested in (OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT):
            return requested
        threat_bearing = (
            rwr.launch_bearing_rad
            if rwr.launch_warning
            else own.yaw_rad
        )
        return (
            OPTION_NOTCH_RIGHT
            if self._side_right(own, threat_bearing)
            else OPTION_NOTCH_LEFT
        )

    def _option_to_control(
        self,
        index: int,
        requested_option: int,
    ) -> tuple[FlightTarget, bool, bool, int, float]:
        metrics = self._track_metrics(index)
        option = self._safety_option(index, requested_option, metrics)
        own = self.agents[index]
        rwr = self.rwr[index]
        target_bearing = (
            metrics["bearing"] if metrics is not None else own.yaw_rad
        )
        target_fpa = (
            clamp(
                math.atan2(
                    -float(metrics["relative"][2]),
                    max(math.hypot(float(metrics["relative"][0]), float(metrics["relative"][1])), 1.0),
                ),
                -0.18,
                0.18,
            )
            if metrics is not None
            else own.pitch_rad
        )
        threat_bearing = (
            rwr.launch_bearing_rad
            if rwr.launch_warning
            else (rwr.bearing_rad if rwr.lock_warning else target_bearing)
        )
        speed = clamp(max(own.speed_mps, 285.0), 250.0, 340.0)
        fpa = target_fpa
        side_sign = 1.0 if option in {
            OPTION_CRANK_RIGHT,
            OPTION_BEAM_RIGHT,
            OPTION_NOTCH_RIGHT,
        } else -1.0
        if option in (OPTION_PRESS_DRY, OPTION_LAUNCH_INTERCEPT):
            heading = target_bearing
            speed = clamp(own.speed_mps, 260.0, 310.0)
        elif option in (OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT):
            heading = wrap_angle(target_bearing + side_sign * math.radians(45.0))
            speed = 295.0
        elif option in (OPTION_BEAM_LEFT, OPTION_BEAM_RIGHT):
            heading = wrap_angle(threat_bearing + side_sign * math.pi / 2.0)
            fpa = min(target_fpa, -0.06) if own.altitude_m > 2500.0 else 0.0
            speed = 320.0
        elif option in (OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT):
            heading = wrap_angle(threat_bearing + side_sign * math.pi / 2.0)
            fpa = 0.0
            speed = 325.0
        elif option == OPTION_DRAG:
            heading = wrap_angle(threat_bearing + math.pi)
            fpa = -0.08 if own.altitude_m > 2500.0 else 0.0
            speed = 340.0
        else:
            heading = target_bearing
        dlz = self._dlz_quality(index, metrics)
        launch = bool(
            option == OPTION_LAUNCH_INTERCEPT
            and self._launch_ready(index, metrics)
            and dlz >= 0.90
            and own.missiles > 0
        )
        chaff_capable = option in {
            OPTION_CRANK_LEFT,
            OPTION_CRANK_RIGHT,
            OPTION_NOTCH_LEFT,
            OPTION_NOTCH_RIGHT,
            OPTION_DRAG,
        }
        deploy = bool(
            chaff_capable
            and rwr.launch_warning
            and own.flares > 0
            and self.countermeasure_cooldown[index] <= 0.0
            and rwr.launch_strength >= 0.85
        )
        target = FlightTarget(
            heading_rad=heading,
            altitude_m=own.altitude_m,
            speed_mps=speed,
            flight_path_angle_rad=fpa,
        ).normalized()
        return target, launch, deploy, option, dlz

    def step(
        self,
        requested_options: np.ndarray | list[int],
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called on finished TeamBVREnv")
        options = np.asarray(requested_options, dtype=np.int64).reshape(-1)
        if options.shape != (self.n_agents,):
            raise ValueError(
                f"Expected ({self.n_agents},) options, got {options.shape}"
            )
        events: list[dict[str, Any]] = []
        deploy_flags = [False] * self.n_agents
        effective_options = options.copy()
        for index in range(self.n_agents):
            own = self.agents[index]
            if not own.alive:
                continue
            target, launch, deploy, effective, dlz = self._option_to_control(
                index,
                int(options[index]),
            )
            effective_options[index] = effective
            if effective != int(options[index]):
                self.stats["safety_overrides"][index] += 1
            self.agents[index] = self.fdms[index].step(
                own,
                target,
                self.dt,
            )
            if deploy:
                self.agents[index].flares -= 1
                self.countermeasure_cooldown[index] = 1.5
                deploy_flags[index] = True
                self.stats["chaff"][index] += 1
                events.append(
                    {
                        "type": "countermeasure",
                        "actor": index,
                        "accepted": True,
                        "time_s": self.time_s + self.dt,
                    }
                )
            target_index = self.targets[index]
            if (
                launch
                and target_index >= 0
                and self.agents[target_index].alive
            ):
                missile = self.missile_model.launch(
                    missile_id=self.next_missile_id,
                    owner_index=index,
                    target_index=target_index,
                    shooter=self.agents[index],
                )
                self.next_missile_id += 1
                self.missiles.append(missile)
                self.agents[index].missiles -= 1
                self.launch_cooldown[index] = 1.5
                self.stats["launches"][index] += 1
                self.stats["launches_by_team"][index // self.n_per_side] += 1
                status = self.missile_model.guidance_status(
                    missile,
                    shooter=self.agents[index],
                    target=self.agents[target_index],
                    shooter_has_radar_lock=self.tracks[index].lock,
                )
                self.missile_guidance[missile.missile_id] = (
                    status.guided,
                    status.seeker_locked,
                    status.datalink_locked,
                )
                self.rwr[target_index].launch_warning = True
                self.rwr[target_index].launch_age_s = 0.0
                self.rwr[target_index].launch_strength = float(
                    clamp(
                        1.05
                        - vector_norm(
                            self.agents[index].position_ned_m
                            - self.agents[target_index].position_ned_m
                        )
                        / 115_000.0,
                        0.12,
                        1.0,
                    )
                )
                self.rwr[target_index].launch_bearing_rad = wrap_angle(
                    bearing_to_points(
                        self.agents[target_index].position_ned_m,
                        self.agents[index].position_ned_m,
                    )
                )
                events.append(
                    {
                        "type": "launch",
                        "actor": index,
                        "target": target_index,
                        "missile_id": missile.missile_id,
                        "accepted": True,
                        "time_s": self.time_s + self.dt,
                    }
                )

        self.launch_cooldown = np.maximum(
            0.0,
            self.launch_cooldown - self.dt,
        )
        self.countermeasure_cooldown = np.maximum(
            0.0,
            self.countermeasure_cooldown - self.dt,
        )
        self._update_sensors(dt=self.dt)
        self._advance_missiles(deploy_flags, events)
        self._assign_targets()

        blue_safe = self._team_is_safe(0)
        red_safe = self._team_is_safe(1)
        blue_alive = any(self.agents[i].alive for i in self._side_indices(0))
        red_alive = any(self.agents[i].alive for i in self._side_indices(1))
        if not blue_alive and not red_alive:
            self.done = True
            self.termination_reason = "mutual_kill"
        elif blue_safe or red_safe:
            self.done = True
            if blue_safe and red_safe:
                self.termination_reason = "mutual_kill"
            elif blue_safe:
                self.termination_reason = "blue_win"
            else:
                self.termination_reason = "red_win"
        elif not any(m.alive for m in self.missiles):
            ranges = [
                vector_norm(
                    self.agents[b].position_ned_m
                    - self.agents[r].position_ned_m
                )
                / 1000.0
                for b in self._side_indices(0)
                if self.agents[b].alive
                for r in self._side_indices(1)
                if self.agents[r].alive
            ]
            if ranges and min(ranges) <= 10.0:
                self.done = True
                self.termination_reason = "wvr_merge"
        if self.time_s >= self.max_time_s:
            self.done = True
            self.termination_reason = "timeout"

        rewards = self._team_rewards(events)
        info = {
            "time_s": self.time_s,
            "events": events,
            "requested_options": options.tolist(),
            "effective_options": effective_options.tolist(),
            "targets": list(self.targets),
            "termination_reason": self.termination_reason,
            "alive": [agent.alive for agent in self.agents],
        }
        return (
            self.observations(),
            rewards,
            bool(self.done and self.termination_reason != "timeout"),
            bool(self.done and self.termination_reason == "timeout"),
            info,
        )

    def _advance_missiles(
        self,
        deploy_flags: list[bool],
        events: list[dict[str, Any]],
    ) -> None:
        substeps = 5
        dt = self.dt / substeps
        for substep in range(substeps):
            hit_events: list[dict[str, Any]] = []
            for missile in list(self.missiles):
                if not missile.alive:
                    continue
                target = self.agents[missile.target_index]
                if not target.alive:
                    missile.alive = False
                    continue
                shooter = self.agents[missile.owner_index]
                previous = self.missile_guidance.get(
                    missile.missile_id,
                    (False, False, False),
                )[0]
                tracked_target = self.targets[missile.owner_index]
                support_lock = bool(
                    shooter.alive
                    and tracked_target == missile.target_index
                    and self.tracks[missile.owner_index].lock
                )
                outcome = self.missile_model.step(
                    missile,
                    shooter=shooter,
                    target=target,
                    shooter_has_radar_lock=support_lock,
                    dt=dt,
                    rng=self.rng,
                    deploy_countermeasure=bool(
                        deploy_flags[missile.target_index] and substep == 0
                    ),
                )
                self.missile_guidance[missile.missile_id] = (
                    outcome.guided,
                    outcome.seeker_locked,
                    outcome.datalink_locked,
                )
                if outcome.deceived:
                    events.append(
                        {
                            "type": "decoyed",
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "missile_id": missile.missile_id,
                            "time_s": self.time_s,
                        }
                    )
                if (
                    previous
                    and not outcome.guided
                    and not outcome.deceived
                    and missile.missile_id not in self.missile_loss_reported
                ):
                    self.missile_loss_reported.add(missile.missile_id)
                    self.stats["guidance_lost"][missile.owner_index] += 1
                    events.append(
                        {
                            "type": "guidance_lost",
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "missile_id": missile.missile_id,
                            "time_s": self.time_s,
                        }
                    )
                if outcome.hit:
                    hit_events.append(
                        {
                            "type": "hit",
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "missile_id": missile.missile_id,
                            "time_s": self.time_s,
                        }
                    )
                elif outcome.expired:
                    self.stats["expired"][missile.owner_index] += 1
                    events.append(
                        {
                            "type": "missile_expired",
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "missile_id": missile.missile_id,
                            "time_s": self.time_s,
                        }
                    )
            for hit in hit_events:
                target_index = int(hit["target"])
                if self.agents[target_index].alive:
                    self.agents[target_index].alive = False
                    self.agents[target_index].health = 0.0
                    shooter_index = int(hit["actor"])
                    self.stats["hits"][shooter_index] += 1
                    events.append(hit)

    def _ballistic_harmless(self, missile: MissileState, target_index: int) -> bool:
        if self.missile_guidance.get(missile.missile_id, (False, False, False))[0]:
            return False
        target = self.agents[target_index]
        relative_position = target.position_ned_m - missile.position_ned_m
        relative_velocity = target.velocity_ned_mps - missile.velocity_ned_mps
        speed_sq = float(np.dot(relative_velocity, relative_velocity))
        if speed_sq <= 1e-9:
            closest = vector_norm(relative_position)
        else:
            t_cpa = max(
                0.0,
                -float(np.dot(relative_position, relative_velocity)) / speed_sq,
            )
            closest = vector_norm(
                relative_position + relative_velocity * t_cpa
            )
        return bool(closest > self.missile_model.config.hit_radius_m * 2.0)

    def _team_is_safe(self, side: int) -> bool:
        own_alive = [
            i for i in self._side_indices(side) if self.agents[i].alive
        ]
        enemy_alive = [
            i
            for i in self._side_indices(1 - side)
            if self.agents[i].alive
        ]
        if not own_alive or enemy_alive:
            return False
        for missile in self.missiles:
            if (
                missile.alive
                and missile.owner_index // self.n_per_side == 1 - side
                and missile.target_index in own_alive
            ):
                if not self._ballistic_harmless(missile, missile.target_index):
                    return False
                missile.alive = False
        return True

    def _team_rewards(self, events: list[dict[str, Any]]) -> np.ndarray:
        team_reward = np.zeros(2, dtype=float)
        for side in (0, 1):
            alive = sum(
                int(self.agents[i].alive) for i in self._side_indices(side)
            )
            team_reward[side] += 0.02 * alive
        for event in events:
            event_type = event.get("type")
            actor = int(event.get("actor", 0))
            team = actor // self.n_per_side
            if event_type == "hit":
                team_reward[team] += 220.0
                # Shared team kill credit for surviving wingmen.
                team_reward[team] += 5.0 * (
                    self.n_per_side - 1
                )
            elif event_type == "launch":
                team_reward[team] -= 2.0
            elif event_type == "guidance_lost":
                team_reward[team] -= 12.0
            elif event_type == "missile_expired":
                team_reward[team] -= 8.0
            elif event_type == "countermeasure":
                team_reward[team] -= 0.15
        for index, agent in enumerate(self.agents):
            if agent.alive:
                team_reward[index // self.n_per_side] -= 0.0
            else:
                # Death penalty is charged once to the team; periodic payment
                # is avoided by charging only on hit events below.
                pass
        # Loss is attributed to team at the hit that caused it.
        hit_targets = {
            int(event["target"])
            for event in events
            if event.get("type") == "hit"
        }
        for target in hit_targets:
            team_reward[target // self.n_per_side] -= 180.0
        rewards = np.zeros(self.n_agents, dtype=float)
        for index in range(self.n_agents):
            rewards[index] = team_reward[index // self.n_per_side]
        return rewards

    def close(self) -> None:
        return None


def evaluate_team_bvr(
    policy: Any,
    *,
    episodes: int = 24,
    n_per_side: int = 4,
    seed: int = 140_000,
    max_time_s: float = 210.0,
    safety_supervisor: bool = True,
) -> dict[str, Any]:
    """Evaluate one shared option policy on both 4-ship teams."""
    import torch

    device = next(policy.parameters()).device
    policy.eval()
    env = TeamBVREnv(
        seed=seed,
        n_per_side=n_per_side,
        max_time_s=max_time_s,
        safety_supervisor=safety_supervisor,
    )
    outcomes: dict[str, int] = {}
    team_wins = [0, 0]
    episodes_with_both_launch = 0
    total_steps = 0
    totals = {
        "launches": np.zeros(env.n_agents, dtype=float),
        "hits": np.zeros(env.n_agents, dtype=float),
        "expired": np.zeros(env.n_agents, dtype=float),
        "guidance_lost": np.zeros(env.n_agents, dtype=float),
        "chaff": np.zeros(env.n_agents, dtype=float),
        "safety_overrides": np.zeros(env.n_agents, dtype=float),
        "guided_steps": np.zeros(env.n_agents, dtype=float),
        "alive_missile_steps": np.zeros(env.n_agents, dtype=float),
    }
    for episode in range(episodes):
        observations, _ = env.reset(seed=seed + episode)
        while not env.done:
            with torch.no_grad():
                actions = policy.act(
                    torch.as_tensor(
                        observations,
                        dtype=torch.float32,
                        device=device,
                    ),
                    deterministic=True,
                )[0]
            observations, _rewards, terminated, truncated, _info = env.step(
                actions.cpu().numpy()
            )
            total_steps += 1
            if terminated or truncated:
                break
        reason = str(env.termination_reason)
        outcomes[reason] = outcomes.get(reason, 0) + 1
        if reason == "blue_win":
            team_wins[0] += 1
        elif reason == "red_win":
            team_wins[1] += 1
        if (
            env.stats["launches_by_team"][0] > 0
            and env.stats["launches_by_team"][1] > 0
        ):
            episodes_with_both_launch += 1
        for key in totals:
            totals[key] += env.stats[key]
    per_episode = {
        key: float(np.sum(values) / max(episodes, 1))
        for key, values in totals.items()
    }
    launches_by_team = [
        float(
            sum(
                totals["launches"][i]
                for i in env._side_indices(side)
            )
            / max(episodes, 1)
        )
        for side in (0, 1)
    ]
    hits_by_team = [
        float(
            sum(totals["hits"][i] for i in env._side_indices(side))
            / max(episodes, 1)
        )
        for side in (0, 1)
    ]
    alive_steps = totals["alive_missile_steps"]
    guided_steps = totals["guided_steps"]
    support_ratio = float(
        np.sum(guided_steps) / max(np.sum(alive_steps), 1.0)
    )
    env.close()
    return {
        "episodes": episodes,
        "n_per_side": n_per_side,
        "blue_team_win_rate": team_wins[0] / max(episodes, 1),
        "red_team_win_rate": team_wins[1] / max(episodes, 1),
        "termination_counts": outcomes,
        "both_teams_launched_rate": episodes_with_both_launch
        / max(episodes, 1),
        "blue_launches_per_episode": launches_by_team[0],
        "red_launches_per_episode": launches_by_team[1],
        "blue_hits_per_episode": hits_by_team[0],
        "red_hits_per_episode": hits_by_team[1],
        "blue_shot_pk": hits_by_team[0] / launches_by_team[0]
        if launches_by_team[0]
        else 0.0,
        "red_shot_pk": hits_by_team[1] / launches_by_team[1]
        if launches_by_team[1]
        else 0.0,
        "chaff_per_aircraft_episode": per_episode["chaff"]
        / max(env.n_agents, 1),
        "safety_overrides_per_aircraft_episode": per_episode[
            "safety_overrides"
        ]
        / max(env.n_agents, 1),
        "illumination_support_ratio": support_ratio,
        "mean_decision_steps": total_steps / max(episodes, 1),
    }
