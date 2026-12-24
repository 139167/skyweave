"""Discrete, sensor-only WVR/BFM tactical-option environment."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .decision import FlightTarget
from .geometry import (
    bearing_to_points,
    clamp,
    gun_lead_solution,
    lead_pursuit_heading,
    sightline_rates,
    unit_vector,
    vector_norm,
    wrap_angle,
)
from .gym_env import AirCombatEnv, AircraftStation, OBSERVATION_INDEX, OBSERVATION_NAMES
from .sensors import SensorConfig
from .simulation import SCENARIOS
from .state import AircraftState

OPTION_LEAD = 0
OPTION_PURE = 1
OPTION_LAG = 2
OPTION_HIGH_YOYO = 3
OPTION_EXTEND = 4
OPTION_BREAK_LEFT = 5
OPTION_BREAK_RIGHT = 6
OPTION_ENERGY_CLIMB = 7
OPTION_SEARCH = 8
WVR_OPTION_NAMES: tuple[str, ...] = (
    "LEAD_PURSUIT",
    "PURE_PURSUIT",
    "LAG_PURSUIT",
    "HIGH_YOYO",
    "EXTEND_ACCELERATE",
    "BREAK_LEFT",
    "BREAK_RIGHT",
    "ENERGY_CLIMB",
    "SEARCH",
)
WVR_N_OPTIONS = len(WVR_OPTION_NAMES)

WVR_TACTIC_FEATURE_NAMES: tuple[str, ...] = (
    "tactic_range_norm",
    "tactic_closure_norm",
    "tactic_corner_speed_error",
    "tactic_energy_advantage_norm",
    "tactic_angle_off_norm",
    "tactic_lead_error_norm",
    "tactic_signed_heading_cue",
    "tactic_signed_fpa_cue",
    "tactic_own_gun_solution",
    "tactic_enemy_gun_threat",
    "tactic_altitude_margin_norm",
    "tactic_los_yaw_rate_norm",
    "tactic_los_fpa_rate_norm",
    "tactic_time_since_contact_norm",
    "tactic_last_seen_bearing_error_norm",
    "tactic_last_seen_bearing_valid",
    "tactic_track_age_norm",
    *(f"tactic_previous_{name}" for name in WVR_OPTION_NAMES),
)
WVR_TACTICS_OBSERVATION_NAMES: tuple[str, ...] = (
    OBSERVATION_NAMES + WVR_TACTIC_FEATURE_NAMES
)

# v2 is the public contract for existing checkpoints. v3 keeps the horizontal
# plane level and expresses position along the observer's heading and right.
_V3_BASE_NAMES = tuple(name for name in OBSERVATION_NAMES if name not in {"yaw_sin", "yaw_cos"})
_V3_BASE_INDICES = [OBSERVATION_INDEX[name] for name in _V3_BASE_NAMES]
_V3_RENAMED = {
    "relative_north_norm": "relative_forward_horizontal_norm",
    "relative_east_norm": "relative_right_horizontal_norm",
    "tactic_los_yaw_rate_norm": "tactic_los_azimuth_rate_norm",
    "tactic_los_fpa_rate_norm": "tactic_los_elevation_rate_norm",
    "tactic_track_age_norm": "tactic_continuous_contact_norm",
}
WVR_V3_OBSERVATION_NAMES = tuple(
    _V3_RENAMED.get(name, name)
    for name in _V3_BASE_NAMES + WVR_TACTIC_FEATURE_NAMES
)
WVR_V4_OBSERVATION_NAMES = WVR_V3_OBSERVATION_NAMES + ("tactic_memory_only",)
WVR_OBSERVATION_SCHEMAS = {
    "v2": WVR_TACTICS_OBSERVATION_NAMES,
    "v3": WVR_V3_OBSERVATION_NAMES,
    "v4": WVR_V4_OBSERVATION_NAMES,
}


def _heading_frame(base: NDArray[np.float32], yaw: float) -> NDArray[np.float32]:
    n = float(base[OBSERVATION_INDEX["relative_north_norm"]])
    e = float(base[OBSERVATION_INDEX["relative_east_norm"]])
    c, s = math.cos(yaw), math.sin(yaw)
    result = base[_V3_BASE_INDICES]
    result[_V3_BASE_NAMES.index("relative_north_norm")] = c * n + s * e
    result[_V3_BASE_NAMES.index("relative_east_norm")] = -s * n + c * e
    return result


@dataclass(frozen=True)
class WvrTacticRewardConfig:
    gamma: float = 0.995
    potential_coef: float = 0.75
    win_bonus: float = 160.0
    death_penalty: float = -160.0
    mutual_penalty: float = -60.0
    timeout_penalty: float = -160.0
    altitude_loss_penalty: float = -160.0
    burst_penalty: float = -0.05
    option_switch_penalty: float = -0.50
    corner_speed_mps: float = 250.0
    gun_solution_bonus_per_step: float = 0.05
    reacquisition_bonus: float = 2.0
    min_option_hold_steps: int = 2


class WvrTactics:
    """Per-station observation memory, option rules and reward accounting."""

    def __init__(
        self, base: AircraftStation, reward_config: WvrTacticRewardConfig | None = None,
        *, observation_schema: str = "v2",
    ) -> None:
        super().__init__()
        if observation_schema not in WVR_OBSERVATION_SCHEMAS:
            raise ValueError(f"Unknown WVR observation schema {observation_schema!r}")
        if observation_schema == "v4" and base.observation_mode != "sensor":
            raise ValueError("WVR v4 requires sensor observations")
        self.observation_schema = observation_schema
        self.observation_names = WVR_OBSERVATION_SCHEMAS[observation_schema]
        self.base = base
        self.reward_config = reward_config or WvrTacticRewardConfig()
        self._init_tactical_state()

    def reset_tactics(self) -> None:
        self._init_tactical_state()
        self._previous_phi = self._potential()
        if not self.contact:
            self.previous_option = OPTION_SEARCH
        elif not self.engagement_active:
            self.previous_option = OPTION_PURE
        else:
            self.previous_option = OPTION_LEAD

    def finish_option(self, option: int, done: bool, fired: bool) -> dict[str, float]:
        """Commit one executed option. The caller supplies its terminal scoring rule."""
        self._done = done
        cfg = self.reward_config
        phi_next = 0.0 if self._done else self._potential()
        terms = {
            "potential_shaping": cfg.potential_coef
            * (cfg.gamma * phi_next - self._previous_phi),
            "option_switch": (
                cfg.option_switch_penalty
                if option != self.previous_option
                else 0.0
            ),
            "burst": 0.0,
            "gun_solution": 0.0,
            "reacquire": 0.0,
            "terminal": 0.0,
        }
        self._previous_phi = phi_next
        if option == self.previous_option:
            self.option_hold_steps += 1
        else:
            self.option_hold_steps = 0
        self.previous_option = option
        if fired:
            terms["burst"] = cfg.burst_penalty
        if not self._done:
            concepts_next, _ = self._perceived()
            if (
                self.contact
                and self.engagement_active
                and concepts_next is not None
                and concepts_next.gun_solution_ready
            ):
                terms["gun_solution"] = cfg.gun_solution_bonus_per_step
            if (
                self._reacquired_at_time_s
                == float(self.base.world.time_s)
            ):
                terms["reacquire"] = cfg.reacquisition_bonus
        return terms

    def _init_tactical_state(self) -> None:
        self.previous_option = OPTION_LEAD
        self.last_seen_bearing_rad: float | None = None
        self.last_contact_time_s: float | None = None
        self.track_start_time_s: float | None = None
        self.time_since_contact_s = 0.0
        self.track_age_s = 0.0
        self.contact = False
        self.engagement_active = False
        self.lost_track = False
        self._reacquired_at_time_s = -math.inf
        self.option_hold_steps = 0
        self._previous_phi = 0.0
        self._done = False

    def _step_interval_s(self) -> float:
        return float(self.base.scenario.decision_interval_s)

    def _update_track(self, concepts: Any | None, target: Any | None) -> None:
        now = float(self.base.world.time_s)
        in_contact = concepts is not None and target is not None
        self.contact = in_contact
        self.engagement_active = bool(concepts is not None and concepts.engagement_active)
        if self.observation_schema == "v4":
            sensor = self.base.visual_sensor
            self.last_contact_time_s = sensor.last_seen_s
            self.last_seen_bearing_rad = sensor.last_seen_bearing_rad
            self.track_start_time_s = sensor.track_started_s
            self.lost_track = not in_contact and sensor.last_seen_s is not None
            self.time_since_contact_s = (
                now - sensor.last_seen_s if sensor.last_seen_s is not None else 0.0
            )
            self.track_age_s = (
                now - sensor.track_started_s if sensor.track_started_s is not None else 0.0
            )
            self._reacquired_at_time_s = sensor.reacquired_s
            return
        if in_contact:
            own = self.base.own
            self.last_seen_bearing_rad = bearing_to_points(
                own.position_ned_m,
                target.position_ned_m,
            )
            if self.observation_schema == "v3":
                # Sampling drives duration even when the caller skips or repeats reads.
                self.track_start_time_s = (
                    self.base.visual_sensor.track_started_s
                    if self.base.observation_mode == "sensor" else 0.0
                )
                start = self.track_start_time_s
                self.track_age_s = max(0.0, now - start) if start is not None else 0.0
            else:
                # Preserve the historical half-step and zero-time behavior for v2.
                if (
                    self.last_contact_time_s is None
                    or now - self.last_contact_time_s > 0.5 * self._step_interval_s() + 1e-6
                ):
                    self.track_start_time_s = now
                self.track_age_s = max(0.0, now - float(self.track_start_time_s or now))
            if self.lost_track:
                self.lost_track = False
                self._reacquired_at_time_s = now
            self.last_contact_time_s = now
            self.time_since_contact_s = 0.0
        else:
            self.track_start_time_s = None
            self.track_age_s = 0.0
            if self.last_contact_time_s is not None:
                self.time_since_contact_s = max(
                    0.0,
                    now - self.last_contact_time_s,
                )
                self.lost_track = True
            else:
                self.time_since_contact_s = 0.0

    def _perceived(
        self,
    ) -> tuple[Any | None, Any | None]:
        concepts, target = self.base.perceived_pair()
        self._update_track(concepts, target)
        return concepts, target

    def _corner_speed(self, concepts: Any | None) -> float:
        cfg = self.reward_config
        if concepts is None:
            return 250.0
        if concepts.range_km > 2.8:
            return 310.0
        if concepts.range_km > 1.2:
            return cfg.corner_speed_mps + 20.0
        return cfg.corner_speed_mps

    def _flight_target(
        self,
        option: int,
        concepts: Any | None,
        target: Any | None,
    ) -> FlightTarget:
        own = self.base.own
        if not self.contact or concepts is None or target is None:
            return FlightTarget(
                heading_rad=wrap_angle(own.yaw_rad + 0.55),
                altitude_m=own.altitude_m,
                speed_mps=250.0,
                flight_path_angle_rad=0.0,
            ).normalized()
        relative = target.position_ned_m - own.position_ned_m
        bearing = bearing_to_points(own.position_ned_m, target.position_ned_m)
        horizontal = max(math.hypot(float(relative[0]), float(relative[1])), 1.0)
        target_fpa = clamp(
            math.atan2(-float(relative[2]), horizontal),
            -0.20,
            0.20,
        )
        corner = self._corner_speed(concepts)
        if not self.engagement_active:
            return FlightTarget(
                heading_rad=wrap_angle(bearing),
                altitude_m=clamp(own.altitude_m, 900.0, 15_000.0),
                speed_mps=clamp(corner, 160.0, 340.0),
                flight_path_angle_rad=clamp(target_fpa, -0.4, 0.4),
            ).normalized()
        lead_heading, _, _, lead_fpa = gun_lead_solution(
            own.position_ned_m,
            own.velocity_ned_mps,
            target.position_ned_m,
            target.velocity_ned_mps,
            self.base.scenario.tactical.gun_muzzle_speed_mps,
        )
        if option == OPTION_LEAD:
            heading = lead_heading
            fpa = clamp(lead_fpa, -0.25, 0.25)
            speed = corner
        elif option == OPTION_PURE:
            heading = bearing
            fpa = target_fpa
            speed = corner + 5.0
        elif option == OPTION_LAG:
            lag_point = target.position_ned_m - target.velocity_ned_mps * 0.45
            heading = bearing_to_points(own.position_ned_m, lag_point)
            fpa = clamp(
                math.atan2(
                    -float(lag_point[2] - own.position_ned_m[2]),
                    max(
                        math.hypot(
                            float(lag_point[0] - own.position_ned_m[0]),
                            float(lag_point[1] - own.position_ned_m[1]),
                        ),
                        1.0,
                    ),
                ),
                -0.18,
                0.18,
            )
            speed = corner + 8.0
        elif option == OPTION_HIGH_YOYO:
            heading = lead_heading
            fpa = clamp(lead_fpa + 0.18, -0.25, 0.40)
            speed = clamp(max(own.speed_mps - 5.0, 220.0), 220.0, 300.0)
        elif option == OPTION_EXTEND:
            heading = wrap_angle(bearing + math.pi)
            fpa = 0.02
            speed = 315.0
        elif option in {OPTION_BREAK_LEFT, OPTION_BREAK_RIGHT}:
            side = -1.0 if option == OPTION_BREAK_LEFT else 1.0
            heading = wrap_angle(bearing + side * math.pi / 2.0)
            fpa = -0.15 if own.altitude_m > 2500.0 else 0.0
            speed = max(corner, 245.0)
        elif option == OPTION_ENERGY_CLIMB:
            heading = bearing
            fpa = 0.12 if own.altitude_m < 11_000.0 else 0.02
            speed = 300.0
        elif option == OPTION_SEARCH:
            heading = bearing
            fpa = target_fpa
            speed = corner
        else:
            heading = bearing
            fpa = target_fpa
            speed = corner
        return FlightTarget(
            heading_rad=wrap_angle(heading),
            altitude_m=clamp(own.altitude_m, 900.0, 15_000.0),
            speed_mps=clamp(speed, 160.0, 340.0),
            flight_path_angle_rad=clamp(fpa, -0.4, 0.4),
        ).normalized()

    def _option_to_action(self, option: int) -> NDArray[np.float32]:
        concepts, target = self._perceived()
        desired = self._flight_target(option, concepts, target)
        own = self.base.own
        action = np.array(
            [
                wrap_angle(desired.heading_rad - own.yaw_rad)
                / self.base.max_heading_delta_rad,
                (
                    float(desired.flight_path_angle_rad or 0.0)
                    - own.pitch_rad
                )
                / self.base.max_flight_path_delta_rad,
                (desired.speed_mps - own.speed_mps)
                / self.base.max_speed_delta_mps,
            ],
            dtype=np.float32,
        )
        return np.clip(action, -1.0, 1.0)

    def _potential(self) -> float:
        concepts, _target = self._perceived()
        if concepts is None or not concepts.engagement_active:
            return 0.0
        cfg = self.reward_config
        range_score = math.exp(-max(concepts.range_km, 0.0) / 2.8)
        nose_score = 1.0 - clamp(concepts.angle_off_deg / 180.0, 0.0, 1.0)
        lead_score = math.exp(
            -((concepts.gun_lead_error_deg / 18.0) ** 2)
        )
        offense = 0.8 * range_score + 0.7 * nose_score + 1.21 * lead_score
        if concepts.gun_solution_ready:
            offense += 3.0
        speed_quality = math.exp(
            -(
                (
                    concepts.speed_mps
                    - self._corner_speed(concepts)
                )
                / 70.0
            )
            ** 2
        )
        energy = 0.35 * math.tanh(
            concepts.energy_advantage_m / 1200.0
        )
        threat = 0.0
        if concepts.enemy_gun_threat:
            threat -= 2.2
        if concepts.angle_off_deg > 130.0 and concepts.range_km < 1.5:
            threat -= 0.5
        altitude = 0.0
        if concepts.altitude_m < 1500.0:
            altitude = -0.8 * clamp(
                (1500.0 - concepts.altitude_m) / 900.0,
                0.0,
                1.0,
            )
        return float(
            offense + 0.65 * speed_quality + energy + threat + altitude
        )

    def _canonical_option(self, requested: int) -> int:
        concepts, _target = self._perceived()
        if not self.contact or concepts is None:
            return OPTION_SEARCH
        if not self.engagement_active:
            return OPTION_PURE
        if requested == OPTION_SEARCH:
            return OPTION_LEAD
        previous = int(self.previous_option)
        cfg = self.reward_config
        if (
            requested != previous
            and self.option_hold_steps < cfg.min_option_hold_steps
        ):
            preempt = bool(concepts.enemy_gun_threat) or previous in {
                OPTION_SEARCH,
                OPTION_PURE,
            }
            if not preempt:
                return previous
        return requested

    def _observation(self, previous_option: int | None = None) -> NDArray[np.float32]:
        concepts, target = self._perceived()
        if self.observation_schema == "v4" and concepts is None:
            base = self.base._sensor_observation()
            # The referee's merge flag depends on an aircraft outside the field of view.
            base[OBSERVATION_INDEX["engagement_active"]] = 0.0
        elif concepts is None:
            base = np.zeros(len(OBSERVATION_NAMES), dtype=np.float32)
        else:
            base = np.asarray(
                self.base._observation(concepts),
                dtype=np.float32,
            )
        own = self.base.own
        if self.observation_schema != "v2":
            base = _heading_frame(base, own.yaw_rad)
        if concepts is None or target is None:
            range_norm = 1.0
            closure_norm = 0.0
            speed_err = 0.0
            energy_norm = 0.0
            angle_norm = 1.0
            lead_norm = 1.0
            heading_cue = 0.0
            fpa_cue = 0.0
            own_solution = 0.0
            enemy_threat = 0.0
            yaw_rate_norm = 0.0
            fpa_rate_norm = 0.0
        else:
            range_norm = clamp(concepts.range_km / 10.0, 0.0, 1.0)
            closure_norm = clamp(concepts.closure_mps / 400.0, -1.0, 1.0)
            speed_err = clamp(
                (concepts.speed_mps - self._corner_speed(concepts)) / 100.0,
                -1.0,
                1.0,
            )
            energy_norm = clamp(
                concepts.energy_advantage_m / 4000.0,
                -1.0,
                1.0,
            )
            angle_norm = clamp(concepts.angle_off_deg / 180.0, 0.0, 1.0)
            lead_norm = clamp(concepts.gun_lead_error_deg / 180.0, 0.0, 1.0)
            lead_heading, _, _, lead_fpa = gun_lead_solution(
                own.position_ned_m,
                own.velocity_ned_mps,
                target.position_ned_m,
                target.velocity_ned_mps,
                self.base.scenario.tactical.gun_muzzle_speed_mps,
            )
            heading_cue = clamp(
                wrap_angle(lead_heading - own.yaw_rad)
                / self.base.max_heading_delta_rad,
                -1.0,
                1.0,
            )
            fpa_cue = clamp(
                (lead_fpa - own.pitch_rad)
                / self.base.max_flight_path_delta_rad,
                -1.0,
                1.0,
            )
            relative = target.position_ned_m - own.position_ned_m
            relative_velocity = (
                target.velocity_ned_mps - own.velocity_ned_mps
            )
            if self.observation_schema != "v2":
                yaw_rate, fpa_rate = sightline_rates(relative, relative_velocity)
            else:
                # v2 used signed world components of the angular velocity.
                r2 = max(float(np.dot(relative, relative)), 1e-6)
                los_rate = np.cross(relative, relative_velocity) / r2
                yaw_rate, fpa_rate = -float(los_rate[2]), float(los_rate[0])
            yaw_rate_norm = clamp(
                yaw_rate
                * self.base.scenario.decision_interval_s
                / self.base.max_heading_delta_rad,
                -1.0,
                1.0,
            )
            fpa_rate_norm = clamp(
                fpa_rate
                * self.base.scenario.decision_interval_s
                / self.base.max_flight_path_delta_rad,
                -1.0,
                1.0,
            )
            own_solution = float(concepts.gun_solution_ready)
            enemy_threat = float(concepts.enemy_gun_threat)
        altitude_margin = clamp(
            (own.altitude_m - 900.0) / 6000.0,
            0.0,
            1.0,
        )
        time_since_contact_norm = clamp(
            self.time_since_contact_s / 30.0,
            0.0,
            1.0,
        )
        last_seen_valid = 0.0
        last_seen_error_norm = 0.0
        if self.last_seen_bearing_rad is not None:
            last_seen_valid = 1.0
            last_seen_error_norm = clamp(
                wrap_angle(self.last_seen_bearing_rad - own.yaw_rad)
                / math.pi,
                -1.0,
                1.0,
            )
        track_age_norm = clamp(self.track_age_s / 15.0, 0.0, 1.0)
        previous = np.zeros(WVR_N_OPTIONS, dtype=np.float32)
        previous[self.previous_option if previous_option is None else previous_option] = 1.0
        extra = np.asarray(
            [
                range_norm,
                closure_norm,
                speed_err,
                energy_norm,
                angle_norm,
                lead_norm,
                heading_cue,
                fpa_cue,
                own_solution,
                enemy_threat,
                altitude_margin,
                yaw_rate_norm,
                fpa_rate_norm,
                time_since_contact_norm,
                last_seen_error_norm,
                last_seen_valid,
                track_age_norm,
                *previous.tolist(),
            ],
            dtype=np.float32,
        )
        if self.observation_schema == "v4":
            return np.concatenate((base, extra, np.array([self.lost_track], dtype=np.float32)))
        return np.concatenate((base, extra))


class WvrTacticsEnv(WvrTactics, gym.Env):
    """Sensor-only BFM over stable, human-readable maneuver primitives."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        seed: int = 0,
        randomize: bool = True,
        observation_mode: str = "sensor",
        observation_schema: str = "v2",
        sensor_config: SensorConfig | None = None,
        reward_config: WvrTacticRewardConfig | None = None,
        max_time_s: float | None = None,
        curriculum_mix: bool = False,
        start_kind: str | None = None,
    ) -> None:
        self.seed_value = int(seed)
        self.randomize = bool(randomize)
        if start_kind not in {
            None,
            "standard",
            "defensive",
            "offensive",
            "merge",
            "low_energy",
        }:
            raise ValueError(f"Unknown WVR start_kind {start_kind!r}")
        self.curriculum_mix = bool(curriculum_mix)
        self.start_kind = start_kind
        self._curriculum_rng = np.random.default_rng(seed)
        base = AirCombatEnv(
            SCENARIOS["wvr"],
            randomize=randomize,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        super().__init__(base, reward_config, observation_schema=observation_schema)
        if max_time_s is not None:
            self.base._base_scenario = replace(
                self.base._base_scenario,
                max_time_s=float(max_time_s),
            )
        self.action_space = spaces.Discrete(WVR_N_OPTIONS)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.observation_names),),
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed_value = int(seed)
            self._curriculum_rng = np.random.default_rng(int(seed) + 991)
        self.base.reset(seed=self.seed_value)
        selected_kind = (
            str(options.get("start_kind"))
            if options and options.get("start_kind")
            else self.start_kind
        )
        if selected_kind is None and self.curriculum_mix:
            selected_kind = str(
                self._curriculum_rng.choice(
                    [
                        "standard",
                        "defensive",
                        "offensive",
                        "merge",
                        "low_energy",
                    ]
                )
            )
        if selected_kind not in {None, "standard"}:
            self._reset_curriculum_state(selected_kind)
        self.reset_tactics()
        return self._observation(), {
            "observation_names": self.observation_names,
            "option_names": WVR_OPTION_NAMES,
            "observation_mode": self.base.observation_mode,
            "policy_observation_uses_ground_truth_target": bool(
                self.base.observation_mode == "privileged"
            ),
            "start_kind": selected_kind or "standard",
        }

    def _reset_curriculum_state(self, kind: str) -> None:
        altitude = 6500.0
        if kind == "defensive":
            own_pos = np.array([0.0, 0.0, -altitude])
            target_pos = np.array([-3000.0, 0.0, -altitude])
            own_vel = np.array([235.0, 0.0, 0.0])
            target_vel = np.array([260.0, 0.0, 0.0])
            own_yaw, target_yaw = 0.0, 0.0
        elif kind == "offensive":
            own_pos = np.array([-950.0, 0.0, -altitude])
            target_pos = np.array([0.0, 0.0, -altitude])
            own_vel = np.array([255.0, 0.0, 0.0])
            target_vel = np.array([245.0, 0.0, 0.0])
            own_yaw, target_yaw = 0.0, 0.0
        elif kind == "merge":
            own_pos = np.array([-700.0, 0.0, -altitude])
            target_pos = np.array([700.0, 0.0, -altitude])
            own_vel = np.array([255.0, 0.0, 0.0])
            target_vel = np.array([-255.0, 0.0, 0.0])
            own_yaw, target_yaw = 0.0, math.pi
        else:
            own_pos = np.array([-1400.0, 180.0, -altitude])
            target_pos = np.array([-250.0, -120.0, -altitude])
            own_vel = np.array([165.0, 15.0, 0.0])
            target_vel = np.array([250.0, -25.0, 0.0])
            own_yaw = math.atan2(own_vel[1], own_vel[0])
            target_yaw = math.atan2(target_vel[1], target_vel[0])
        own = AircraftState(
            entity_id="blue",
            team="blue",
            position_ned_m=own_pos,
            velocity_ned_mps=own_vel,
            yaw_rad=own_yaw,
            ammo_fraction=1.0,
        )
        target = AircraftState(
            entity_id="red",
            team="red",
            position_ned_m=target_pos,
            velocity_ned_mps=target_vel,
            yaw_rad=target_yaw,
            ammo_fraction=1.0,
        )
        self.base.reset_from_state(
            own,
            target,
            seed=self.seed_value,
            max_time_s=self.base._base_scenario.max_time_s,
            require_merge=False,
            reactive_target=True,
            objective="wvr_guns",
        )

    def step(
        self,
        option: int,
        *,
        override_action: NDArray[np.float32] | None = None,
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("step() called on finished WvrTacticsEnv")
        requested_option = int(option)
        if not 0 <= requested_option < WVR_N_OPTIONS:
            raise ValueError(f"Invalid WVR option {requested_option}")
        option = self._canonical_option(requested_option)
        action = (
            self._option_to_action(option)
            if override_action is None
            else np.clip(
                np.asarray(override_action, dtype=np.float32).reshape(3),
                -1.0,
                1.0,
            )
        )
        _base_obs, _base_reward, terminated, truncated, base_info = (
            self.base.step(action)
        )
        self._done = bool(terminated or truncated)
        cfg = self.reward_config
        terms = self.finish_option(
            option, self._done, bool((base_info.get("gun_event") or {}).get("blue_fired"))
        )
        if self._done:
            reason = str(base_info.get("termination_reason"))
            if reason == "gun_hit":
                terms["terminal"] = cfg.win_bonus
            elif reason == "blue_shot_down":
                terms["terminal"] = cfg.death_penalty
            elif reason in {"mutual_gun_hit", "mutual_gun_solution"}:
                terms["terminal"] = cfg.mutual_penalty
            elif reason == "timeout":
                terms["terminal"] = cfg.timeout_penalty
            elif "altitude_loss" in reason:
                terms["terminal"] = cfg.altitude_loss_penalty
        reward = float(sum(terms.values()))
        info = {
            **base_info,
            "wvr_option": option,
            "wvr_option_name": WVR_OPTION_NAMES[option],
            "wvr_requested_option": requested_option,
            "tactic_action": action.tolist(),
            "tactic_reward_terms": terms,
            "total_reward": reward,
            "observation_names": self.observation_names,
            "option_names": WVR_OPTION_NAMES,
        }
        return (
            self._observation(),
            reward,
            bool(terminated),
            bool(truncated),
            info,
        )

    def close(self) -> None:
        self.base.close()


def wvr_ace_option_for_state(concepts, target, own) -> int:
    """Teacher BFM policy: lead, energy, overshoot control, defensive break."""
    if concepts is None or target is None:
        return OPTION_SEARCH
    if not concepts.engagement_active:
        return OPTION_PURE
    if concepts.gun_solution_ready:
        return OPTION_LEAD
    if concepts.enemy_gun_threat:
        attacker_bearing = bearing_to_points(
            own.position_ned_m,
            target.position_ned_m,
        )
        left = wrap_angle(attacker_bearing - math.pi / 2.0)
        right = wrap_angle(attacker_bearing + math.pi / 2.0)
        return (
            OPTION_BREAK_LEFT
            if abs(wrap_angle(left - own.yaw_rad))
            <= abs(wrap_angle(right - own.yaw_rad))
            else OPTION_BREAK_RIGHT
        )
    if (
        concepts.range_km < 1.5
        and concepts.closure_mps > 80.0
        and concepts.angle_off_deg < 45.0
    ):
        return OPTION_HIGH_YOYO
    if concepts.speed_mps < 195.0:
        return OPTION_ENERGY_CLIMB
    return OPTION_LEAD


def wvr_ace_option_for_observation(env: WvrTacticsEnv) -> int:
    concepts, target = env._perceived()
    return wvr_ace_option_for_state(concepts, target, env.base.world.own)


def wvr_ace_option_for_versus(env: WvrVersusEnv, side: int) -> int:
    """ACE teacher decision inside a symmetric two-seat WVR environment."""
    tactics = env._tactics(side)
    concepts, target = tactics._perceived()
    own = env.world.own if side == 0 else env.world.target
    return wvr_ace_option_for_state(concepts, target, own)
