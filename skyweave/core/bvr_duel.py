"""Option-based sensor-only 1v1 BVR duel environment.

This environment intentionally removes the WVR hand-off subsidy.  It trains a
discrete tactical selector over interpretable options (intercept, crank,
beam, notch, drag) while stable low-level controllers execute the maneuver.
All observations come from the sensor-only model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .bvr import (
    BVRRewardConfig,
    BVREnv,
    SENSOR_BVR_OBSERVATION_NAMES,
)
from .geometry import (
    bearing_to_points,
    clamp,
    forward_vector,
    lead_pursuit_heading,
    unit_vector,
    vector_norm,
    wrap_angle,
)
from .decision import FlightTarget
from .sensors import SensorConfig

OPTION_PRESS_DRY = 0
OPTION_LAUNCH_INTERCEPT = 1
OPTION_CRANK_LEFT = 2
OPTION_CRANK_RIGHT = 3
OPTION_BEAM_LEFT = 4
OPTION_BEAM_RIGHT = 5
OPTION_NOTCH_LEFT = 6
OPTION_NOTCH_RIGHT = 7
OPTION_DRAG = 8

OPTION_NAMES: tuple[str, ...] = (
    "PRESS_DRY",
    "LAUNCH_INTERCEPT",
    "CRANK_SUPPORT_L",
    "CRANK_SUPPORT_R",
    "BEAM_L",
    "BEAM_R",
    "NOTCH_L",
    "NOTCH_R",
    "DRAG_EXTEND",
)
N_OPTIONS = len(OPTION_NAMES)

DUEL_FEATURE_NAMES: tuple[str, ...] = (
    "duel_launch_ready",
    "duel_dlz_quality",
    "duel_est_range_norm",
    "duel_est_closure_norm",
    "duel_est_ata_norm",
    "duel_est_aspect_norm",
    "duel_energy_norm",
    "duel_own_outgoing",
    "duel_own_supported",
    "duel_own_missile_age_norm",
    "duel_rwr_launch_warning",
    "duel_rwr_strength",
    "duel_rwr_bearing_norm",
    "duel_launch_memory_norm",
    "duel_rwr_search_warning",
    "duel_rwr_lock_warning",
    "duel_radar_stt_active",
    "duel_radar_scan_block_norm",
    "duel_radar_notch_timer_norm",
    "duel_ground_clutter_norm",
    *(f"duel_previous_{name}" for name in OPTION_NAMES),
)
DUEL_OBSERVATION_NAMES: tuple[str, ...] = (
    SENSOR_BVR_OBSERVATION_NAMES + DUEL_FEATURE_NAMES
)

BVR_LOCAL_SENSOR_OBSERVATION_NAMES: tuple[str, ...] = tuple(
    (
        "relative_forward_norm"
        if name == "relative_north_norm"
        else "relative_right_norm"
        if name == "relative_east_norm"
        else name
    )
    for name in SENSOR_BVR_OBSERVATION_NAMES
    if name not in {"sin_yaw", "cos_yaw"}
)
BVR_DUEL_LOCAL_OBSERVATION_NAMES: tuple[str, ...] = (
    BVR_LOCAL_SENSOR_OBSERVATION_NAMES + DUEL_FEATURE_NAMES
)
BVR_DUEL_OBSERVATION_SCHEMAS: dict[str, tuple[str, ...]] = {
    "bvr_world_v2": DUEL_OBSERVATION_NAMES,
    "bvr_local_v1": BVR_DUEL_LOCAL_OBSERVATION_NAMES,
}

OPPONENT_PROFILES: tuple[str, ...] = (
    "ace_crank",
    "aggressive",
    "defensive",
    "drag",
)


@dataclass(frozen=True)
class OptionDuelRewardConfig:
    gamma: float = 0.995
    potential_weight: float = 1.0
    hit_bonus: float = 55.0
    damage_penalty: float = -55.0
    kill_bonus: float = 300.0
    death_penalty: float = -250.0
    mutual_penalty: float = -120.0
    timeout_penalty: float = -250.0
    merge_penalty: float = -60.0
    missile_defeated_bonus: float = 18.0
    wasted_missile_penalty: float = -8.0
    illumination_break_penalty: float = -12.0
    unavoidable_illumination_break_penalty: float = -2.0
    support_step_bonus: float = 0.10
    support_reward_max_steps: int = 40
    invalid_launch_penalty: float = -2.0
    launch_quality_scale: float = 12.0
    launch_cost: float = -2.0
    option_switch_penalty: float = -0.50
    effective_chaff_bonus: float = 0.0
    chaff_cost: float = -0.15
    wasted_chaff_penalty: float = -1.0
    decoyed_enemy_missile_bonus: float = 15.0


class BVRDuelEnv(gym.Env):
    """Pure BVR duel with discrete tactical options and no WVR reward."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        seed: int = 0,
        randomize: bool = True,
        max_time_s: float = 360.0,
        sensor_config: SensorConfig | None = None,
        reward_config: OptionDuelRewardConfig | None = None,
        launch_dlz_threshold: float = 0.90,
        learner_index: int = 0,
        safety_supervisor: bool = True,
        scenario_mix: bool = False,
        start_kind: str | None = None,
        observation_schema: str = "bvr_world_v2",
    ) -> None:
        super().__init__()
        if learner_index not in {0, 1}:
            raise ValueError("learner_index must be 0 (blue) or 1 (red).")
        self.learner_index = int(learner_index)
        self.opponent_index = 1 - self.learner_index
        self.seed_value = int(seed)
        self.rng = np.random.default_rng(seed)
        self.reward_config = reward_config or OptionDuelRewardConfig()
        self.launch_dlz_threshold = float(launch_dlz_threshold)
        self.safety_supervisor = bool(safety_supervisor)
        self.rwr_reaction_delay_s = 1.0
        valid_kinds = {
            None,
            "standard",
            "head_on",
            "lookdown_low",
            "flank_offset",
            "high_low_energy",
            "close_merge",
            "low_altitude",
        }
        if start_kind not in valid_kinds:
            raise ValueError(f"Unknown BVR start kind {start_kind!r}")
        if observation_schema not in BVR_DUEL_OBSERVATION_SCHEMAS:
            raise ValueError(
                f"Unknown BVR duel observation schema {observation_schema!r}"
            )
        self.observation_schema = observation_schema
        self.observation_names = BVR_DUEL_OBSERVATION_SCHEMAS[observation_schema]
        self.scenario_mix = bool(scenario_mix)
        self.start_kind = start_kind
        self.env = BVREnv(
            seed=seed,
            randomize=randomize,
            max_time_s=max_time_s,
            observation_mode="sensor",
            sensor_config=sensor_config,
            countermeasure_cooldown_s=1.5,
            # The wrapper owns all duel rewards; specialist reward terms must
            # not leak WVR-transition value into the BVR objective.
            reward_config=BVRRewardConfig(
                time_step_penalty=0.0,
                action_smoothness_coef=0.0,
                control_effort_coef=0.0,
                heading_reversal_penalty=0.0,
                weapon_switch_coef=0.0,
                weapon_mode_change_penalty=0.0,
                radar_track_reward=0.0,
                first_launch_bonus=0.0,
                repeat_launch_bonus=0.0,
                rejected_launch_penalty=0.0,
                missile_hit_bonus=0.0,
                kill_bonus=0.0,
                death_penalty=0.0,
                missile_defeated_bonus=0.0,
                illumination_support_bonus=0.0,
                illumination_break_penalty=0.0,
                wasted_missile_penalty=0.0,
                notch_bonus=0.0,
                decoy_bonus=0.0,
                defense_response_bonus=0.0,
                wasted_chaff_penalty=0.0,
                wvr_transition_bonus=0.0,
                timeout_penalty=0.0,
            ),
        )
        self.action_space = spaces.Discrete(N_OPTIONS)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.observation_names),),
            dtype=np.float32,
        )
        self.opponent_profile = "ace_crank"
        self.opponent_side = 1
        self.opponent_option = OPTION_PRESS_DRY
        self.opponent_option_timer = 0.0
        self.previous_option = OPTION_PRESS_DRY
        self._previous_potential = 0.0
        self._done = False
        self.reward_terms: dict[str, float] = {}
        self._support_steps: dict[str, int] = {}
        self._chaff_used_age: dict[int, float | None] = {
            0: None,
            1: None,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[NDArray[np.float32], dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(int(seed) + 1_000_003)
        options = options or {}
        self.env.reset(seed=self.seed_value)
        selected_kind = (
            str(options.get("start_kind"))
            if options.get("start_kind")
            else self.start_kind
        )
        if selected_kind is None and self.scenario_mix:
            selected_kind = str(
                self.rng.choice(
                    [
                        "standard",
                        "head_on",
                        "lookdown_low",
                        "flank_offset",
                        "high_low_energy",
                        "close_merge",
                        "low_altitude",
                    ]
                )
            )
        if selected_kind not in {None, "standard"}:
            self._apply_start_kind(selected_kind)
        requested_profile = options.get("opponent_profile")
        if requested_profile is not None:
            if str(requested_profile) not in OPPONENT_PROFILES:
                raise ValueError(f"Unknown opponent profile {requested_profile!r}")
            self.opponent_profile = str(requested_profile)
        else:
            self.opponent_profile = str(self.rng.choice(OPPONENT_PROFILES))
        requested_side = options.get("opponent_side")
        self.opponent_side = (
            int(requested_side)
            if requested_side is not None
            else (1 if self.rng.random() < 0.5 else -1)
        )
        self.previous_option = OPTION_PRESS_DRY
        self.opponent_option = OPTION_PRESS_DRY
        self.opponent_option_timer = 0.0
        self._done = False
        self._previous_potential = self._potential()
        self.reward_terms = {}
        self._support_steps = {}
        self._chaff_used_age = {0: None, 1: None}
        return self._observation(), {
            "observation_names": self.observation_names,
            "option_names": OPTION_NAMES,
            "opponent_profile": self.opponent_profile,
            "opponent_side": self.opponent_side,
            "learner_index": self.learner_index,
            "opponent_index": self.opponent_index,
            "start_kind": selected_kind or "standard",
            "bvr_step_info": {},
        }

    def _apply_start_kind(self, kind: str) -> None:
        env = self.env
        blue = env.agents[0]
        red = env.agents[1]
        if kind == "head_on":
            blue_pos = np.array([-40_000.0, 0.0, -8000.0])
            red_pos = np.array([40_000.0, 0.0, -8000.0])
            blue_speed, red_speed = 260.0, 260.0
            blue_yaw, red_yaw = 0.0, math.pi
        elif kind == "lookdown_low":
            blue_pos = np.array([-35_000.0, 0.0, -9200.0])
            red_pos = np.array([35_000.0, 2500.0, -1800.0])
            blue_speed, red_speed = 275.0, 245.0
            blue_yaw = 0.0
            red_yaw = math.pi
        elif kind == "flank_offset":
            blue_pos = np.array([-38_000.0, -9000.0, -8500.0])
            red_pos = np.array([32_000.0, 11_000.0, -8000.0])
            blue_speed, red_speed = 265.0, 255.0
            blue_yaw, red_yaw = 0.24, -2.82
        elif kind == "high_low_energy":
            blue_pos = np.array([-42_000.0, 0.0, -9800.0])
            red_pos = np.array([42_000.0, 0.0, -6200.0])
            blue_speed, red_speed = 300.0, 220.0
            blue_yaw, red_yaw = 0.0, math.pi
        elif kind == "close_merge":
            blue_pos = np.array([-14_000.0, 0.0, -7800.0])
            red_pos = np.array([14_000.0, 0.0, -7800.0])
            blue_speed, red_speed = 260.0, 260.0
            blue_yaw, red_yaw = 0.0, math.pi
        else:  # low_altitude
            blue_pos = np.array([-31_000.0, 0.0, -3200.0])
            red_pos = np.array([31_000.0, 0.0, -1800.0])
            blue_speed, red_speed = 270.0, 250.0
            blue_yaw, red_yaw = 0.0, math.pi
        blue.position_ned_m = blue_pos
        blue.velocity_ned_mps = forward_vector(0.0, 0.0, blue_yaw) * blue_speed
        blue.yaw_rad = blue_yaw
        blue.pitch_rad = 0.0
        blue.alive = True
        blue.health = 1.0
        red.position_ned_m = red_pos
        red.velocity_ned_mps = forward_vector(0.0, 0.0, red_yaw) * red_speed
        red.yaw_rad = red_yaw
        red.pitch_rad = 0.0
        red.alive = True
        red.health = 1.0
        env.sensor_model.reset(seed=int(self.rng.integers(0, 2**32 - 1)))
        env._update_radar_locks(dt=0.0)

    def step(
        self,
        option: int,
        *,
        opponent_option: int | None = None,
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("step() called on finished BVRDuelEnv")
        option = int(option)
        if not 0 <= option < N_OPTIONS:
            raise ValueError(f"Invalid option {option}")
        requested_option = option
        if self.safety_supervisor:
            option = self._supervised_option(option)
        incoming_guided_at_start = any(
            self.env.missile_guidance_flags(m.missile_id).guided
            for m in self.env.incoming_missiles_for(self.learner_index)
        )
        learner_rwr = self.env.sensor_model.rwr[self.learner_index]
        own_supported_ages = [
            float(missile.age_s)
            for missile in self.env.outgoing_missiles_for(self.learner_index)
            if self.env.missile_guidance_flags(missile.missile_id).guided
        ]
        own_supported_age = (
            max(own_supported_ages) if own_supported_ages else -1.0
        )
        incoming_age = (
            float(learner_rwr.launch_age_s)
            if math.isfinite(learner_rwr.launch_age_s)
            else 0.0
        )
        incoming_urgent_at_start = bool(
            learner_rwr.launch_warning
            and math.isfinite(learner_rwr.launch_age_s)
            and incoming_age >= 1.0
            and own_supported_age < incoming_age + 1.0
        )
        learner_action, dlz_quality = self._option_to_action(
            self.learner_index,
            option,
        )
        if opponent_option is None:
            if self.opponent_option_timer <= 0.0:
                self.opponent_option = self._scripted_opponent_option()
                self.opponent_option_timer = {
                    "ace_crank": 2.0,
                    "aggressive": 3.0,
                    "defensive": 1.0,
                    "drag": 0.8,
                }.get(self.opponent_profile, 1.5)
            resolved_opponent_option = self.opponent_option
        else:
            resolved_opponent_option = int(opponent_option)
            if not 0 <= resolved_opponent_option < N_OPTIONS:
                raise ValueError(
                    f"Invalid opponent option {resolved_opponent_option}"
                )
            if self.safety_supervisor:
                resolved_opponent_option = self._supervised_option_for(
                    self.opponent_index,
                    resolved_opponent_option,
                )
            self.opponent_option = resolved_opponent_option
        opponent_action, _ = self._option_to_action(
            self.opponent_index,
            resolved_opponent_option,
        )
        blue_action = (
            learner_action
            if self.learner_index == 0
            else opponent_action
        )
        red_action = (
            opponent_action
            if self.learner_index == 0
            else learner_action
        )
        (
            _base_observation,
            _base_reward,
            _base_terminated,
            _base_truncated,
            base_info,
        ) = self.env.step(
            blue_action,
            opponent_action=red_action,
        )
        self._done = bool(self.env.done)
        if opponent_option is None:
            self.opponent_option_timer = max(
                0.0,
                self.opponent_option_timer
                - self.env.tactical.decision_interval_s,
            )
        previous_option = self.previous_option
        self.previous_option = option
        reward_terms = self._reward_components(
            base_info,
            option=option,
            previous_option=previous_option,
            dlz_quality=dlz_quality,
            incoming_guided_at_start=incoming_guided_at_start,
            incoming_urgent_at_start=incoming_urgent_at_start,
        )
        self.reward_terms = reward_terms
        reward = float(sum(reward_terms.values()))
        terminated = bool(
            self._done and self.env.termination_reason != "timeout"
        )
        truncated = bool(
            self._done and self.env.termination_reason == "timeout"
        )
        info = {
            "observation_names": DUEL_OBSERVATION_NAMES,
            "option": option,
            "requested_option": requested_option,
            "safety_override": option != requested_option,
            "option_name": OPTION_NAMES[option],
            "opponent_option": resolved_opponent_option,
            "opponent_option_name": OPTION_NAMES[resolved_opponent_option],
            "opponent_profile": self.opponent_profile,
            "learner_index": self.learner_index,
            "opponent_index": self.opponent_index,
            "dlz_quality": dlz_quality,
            "duel_reward_terms": reward_terms,
            "total_reward": reward,
            "bvr_step_info": base_info,
            "termination_reason": self.env.termination_reason,
        }
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            info,
        )

    def _supervised_option(self, requested_option: int) -> int:
        return self._supervised_option_for(
            self.learner_index,
            requested_option,
        )

    def _supervised_option_for(
        self,
        index: int,
        requested_option: int,
    ) -> int:
        """Explainable last-resort defence shield for live RWR launch alerts."""
        rwr = self.env.sensor_model.rwr[index]
        # Search and lock warnings are informational. A missile warning
        # starts a short reaction window; the pilot may choose when to turn.
        if not (
            rwr.launch_warning
            and math.isfinite(rwr.launch_age_s)
            and rwr.launch_age_s + 1e-9 >= self.rwr_reaction_delay_s
        ):
            return requested_option
        own = self.env.agents[index]
        own_outgoing = self.env.outgoing_missiles_for(index)
        supported_missiles = [
            missile
            for missile in own_outgoing
            if self.env.missile_guidance_flags(
                missile.missile_id
            ).guided
        ]
        own_supported = bool(supported_missiles)
        crank_options = {OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT}
        beam_options = {OPTION_BEAM_LEFT, OPTION_BEAM_RIGHT}
        notch_options = {OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT}
        own_age = (
            max(float(missile.age_s) for missile in supported_missiles)
            if supported_missiles
            else -1.0
        )
        incoming_age = (
            float(rwr.launch_age_s)
            if math.isfinite(rwr.launch_age_s)
            else 0.0
        )
        # Only trade survival for illumination when our supported missile has
        # a clear head start over the incoming round. Otherwise defend.
        if (
            own_supported
            and self.env.radar_lock[index]
            and own_age >= incoming_age + 1.0
        ):
            if requested_option in crank_options:
                return requested_option
            metrics = self.env._sensor_target_metrics(index)
            target_bearing = (
                bearing_to_points(
                    own.position_ned_m,
                    np.asarray(metrics["position_ned_m"], dtype=float),
                )
                if metrics is not None
                else own.yaw_rad
            )
            return (
                OPTION_CRANK_RIGHT
                if wrap_angle(target_bearing - own.yaw_rad) >= 0.0
                else OPTION_CRANK_LEFT
            )
        if requested_option in beam_options | notch_options:
            return requested_option
        threat_bearing = rwr.launch_bearing_rad
        return (
            OPTION_BEAM_RIGHT
            if wrap_angle(threat_bearing - own.yaw_rad) >= 0.0
            else OPTION_BEAM_LEFT
        )

    # ------------------------------------------------------------------
    # Option controllers (stable, explainable primitives)
    # ------------------------------------------------------------------
    def _dlz_quality(self, index: int) -> float:
        metrics = self.env._sensor_target_metrics(index)
        if metrics is None:
            return 0.0
        range_km = float(metrics["range_km"])
        aspect = float(metrics["target_aspect_deg"])
        closure = float(metrics["closure_mps"])
        energy = float(metrics["energy_advantage_m"])
        range_score = clamp(1.0 - max(range_km - 10.0, 0.0) / 40.0, 0.0, 1.0)
        aspect_score = 1.0 - clamp(aspect / 90.0, 0.0, 1.0)
        closure_score = clamp(closure / 550.0, 0.0, 1.0)
        energy_score = clamp(0.5 + energy / 10000.0, 0.0, 1.0)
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

    def _target_bearing_and_fpa(
        self,
        index: int,
    ) -> tuple[float, float, bool]:
        own = self.env.agents[index]
        metrics = self.env._sensor_target_metrics(index)
        if metrics is not None:
            position = np.asarray(metrics["position_ned_m"], dtype=float)
            velocity = np.asarray(metrics["velocity_ned_mps"], dtype=float)
            relative = position - own.position_ned_m
            horizontal = max(math.hypot(float(relative[0]), float(relative[1])), 1.0)
            heading = lead_pursuit_heading(
                own.position_ned_m,
                own.speed_mps,
                position,
                velocity,
            )
            fpa = clamp(math.atan2(-float(relative[2]), horizontal), -0.18, 0.18)
            return heading, fpa, True
        track = self.env.sensor_model.tracks[index]
        if track.position_ned_m is not None:
            bearing = bearing_to_points(
                own.position_ned_m,
                track.position_ned_m,
            )
            return bearing, own.pitch_rad, False
        rwr = self.env.sensor_model.rwr[index]
        if rwr.emitter_warning or rwr.launch_warning:
            return rwr.bearing_rad, 0.0, False
        return own.yaw_rad, own.pitch_rad, False

    def _chaff_release_ready(self, index: int) -> bool:
        rwr = self.env.sensor_model.rwr[index]
        own = self.env.agents[index]
        launch_age = rwr.launch_age_s
        if not rwr.launch_warning:
            self._chaff_used_age[index] = None
            return False
        if not (
            math.isfinite(launch_age)
            and 0.5 <= launch_age <= 15.0
            and rwr.launch_strength >= 0.60
        ):
            return False
        if (
            own.flares <= 0
            or self.env.countermeasure_cooldown_s[index] > 0.0
        ):
            return False
        used_age = self._chaff_used_age[index]
        if used_age is not None and launch_age >= used_age:
            return False
        return True

    def _option_to_action(
        self,
        index: int,
        option: int,
    ) -> tuple[NDArray[np.float32], float]:
        env = self.env
        own = env.agents[index]
        if not own.alive:
            return np.zeros(4, dtype=np.float32), 0.0
        rwr = env.sensor_model.rwr[index]
        target_bearing, target_fpa, target_available = (
            self._target_bearing_and_fpa(index)
        )
        threat_bearing = (
            rwr.launch_bearing_rad
            if rwr.launch_warning
            else (rwr.bearing_rad if rwr.emitter_warning else target_bearing)
        )
        speed = clamp(max(own.speed_mps, 285.0), 250.0, 340.0)
        fpa = target_fpa
        side_sign = 1.0 if option in {
            OPTION_CRANK_RIGHT,
            OPTION_BEAM_RIGHT,
            OPTION_NOTCH_RIGHT,
        } else -1.0
        if option in {OPTION_PRESS_DRY, OPTION_LAUNCH_INTERCEPT}:
            heading = target_bearing
            speed = clamp(own.speed_mps, 260.0, 310.0)
        elif option in {OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT}:
            heading = wrap_angle(target_bearing + side_sign * math.radians(45.0))
            speed = 295.0
        elif option in {OPTION_BEAM_LEFT, OPTION_BEAM_RIGHT}:
            heading = wrap_angle(threat_bearing + side_sign * math.pi / 2.0)
            fpa = 0.0
            speed = clamp(own.speed_mps, 250.0, 330.0)
        elif option in {OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT}:
            heading = wrap_angle(threat_bearing + side_sign * math.pi / 2.0)
            fpa = -0.10 if own.altitude_m > 2500.0 else 0.0
            speed = 325.0
        elif option == OPTION_DRAG:
            heading = wrap_angle(threat_bearing + math.pi)
            fpa = -0.08 if own.altitude_m > 2500.0 else 0.0
            speed = 340.0
        else:
            heading = target_bearing

        dlz_quality = self._dlz_quality(index)
        launch = bool(
            option == OPTION_LAUNCH_INTERCEPT
            and env.launch_ready_for(index)
            and own.missiles > 0
            and dlz_quality >= self.launch_dlz_threshold
        )
        chaff_ready = self._chaff_release_ready(index)
        deploy = bool(
            option in {OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT}
            and chaff_ready
        )
        if deploy:
            self._chaff_used_age[index] = rwr.launch_age_s
        weapon = 1.0 if deploy else (-1.0 if launch else 0.0)
        action = env.flight_target_to_action(
            index,
            FlightTarget(
                heading_rad=heading,
                altitude_m=own.altitude_m,
                speed_mps=speed,
                flight_path_angle_rad=fpa,
            ),
            weapon=weapon,
        )
        return np.asarray(action, dtype=np.float32), dlz_quality

    def _scripted_opponent_option(self) -> int:
        env = self.env
        opponent_index = self.opponent_index
        rwr = env.sensor_model.rwr[opponent_index]
        launch_age = rwr.launch_age_s
        own_outgoing = bool(env.outgoing_missiles_for(opponent_index))

        def defending(hold_s: float, reaction_s: float) -> bool:
            return bool(
                rwr.launch_warning
                and math.isfinite(launch_age)
                and launch_age + 1e-9 >= reaction_s
                and launch_age < hold_s
            )

        left_crank = (
            OPTION_CRANK_LEFT
            if self.opponent_side < 0
            else OPTION_CRANK_RIGHT
        )
        left_beam = (
            OPTION_BEAM_LEFT if self.opponent_side < 0 else OPTION_BEAM_RIGHT
        )
        left_notch = (
            OPTION_NOTCH_LEFT if self.opponent_side < 0 else OPTION_NOTCH_RIGHT
        )
        ready_to_fire = bool(
            env.launch_ready_for(opponent_index)
            and self._dlz_quality(opponent_index)
            >= self.launch_dlz_threshold
        )
        if self.opponent_profile == "ace_crank":
            if defending(34.0, 0.5):
                return left_notch
            if own_outgoing:
                return left_crank
            if ready_to_fire and not own_outgoing:
                return OPTION_LAUNCH_INTERCEPT
            return OPTION_PRESS_DRY
        if self.opponent_profile == "aggressive":
            if defending(12.0, 1.5):
                return left_notch
            if own_outgoing:
                return left_crank
            if ready_to_fire and not own_outgoing:
                return OPTION_LAUNCH_INTERCEPT
            return OPTION_PRESS_DRY
        if self.opponent_profile == "defensive":
            if defending(48.0, 0.5):
                return OPTION_DRAG
            if own_outgoing:
                return left_crank
            if ready_to_fire and not own_outgoing:
                return OPTION_LAUNCH_INTERCEPT
            return OPTION_PRESS_DRY
        if self.opponent_profile == "drag":
            if defending(38.0, 1.0):
                return OPTION_DRAG
            if own_outgoing:
                return left_crank
            if ready_to_fire and not own_outgoing:
                return OPTION_LAUNCH_INTERCEPT
            return OPTION_PRESS_DRY
        return OPTION_PRESS_DRY

    # ------------------------------------------------------------------
    # Rewards and observations
    # ------------------------------------------------------------------
    def _potential(self) -> float:
        env = self.env
        own_index = self.learner_index
        metrics = env._sensor_target_metrics(own_index)
        if metrics is None or not env.radar_lock[own_index]:
            offense = -0.5
            energy = 0.0
        else:
            dlz = self._dlz_quality(own_index)
            offense = 1.2 * (dlz - 0.45) + 0.3 * clamp(
                float(metrics["closure_mps"]) / 500.0,
                -0.5,
                1.0,
            )
            energy = 0.3 * math.tanh(
                float(metrics["energy_advantage_m"]) / 3500.0
            )
        own_outgoing = env.outgoing_missiles_for(own_index)
        if own_outgoing:
            supported = any(
                env.missile_guidance_flags(m.missile_id).guided
                for m in own_outgoing
            )
            support = 1.6 if supported else -2.0
        else:
            support = 0.0
        rwr = env.sensor_model.rwr[own_index]
        if rwr.launch_warning:
            threat = -2.2 * (0.4 + float(rwr.launch_strength))
        elif math.isfinite(rwr.launch_age_s):
            threat = -0.45
        else:
            threat = 0.0
        return float(offense + support + threat + energy)

    def _reward_components(
        self,
        info: dict,
        *,
        option: int,
        previous_option: int,
        dlz_quality: float,
        incoming_guided_at_start: bool,
        incoming_urgent_at_start: bool,
    ) -> dict[str, float]:
        cfg = self.reward_config
        terms: dict[str, float] = {
            "potential_shaping": 0.0,
            "launch_quality": 0.0,
            "launch_cost": 0.0,
            "invalid_launch": 0.0,
            "hit": 0.0,
            "damage": 0.0,
            "missile_defeated": 0.0,
            "wasted_missile": 0.0,
            "illumination_break": 0.0,
            "support_time": 0.0,
            "decoy": 0.0,
            "chaff": 0.0,
            "option_switch": 0.0,
            "terminal": 0.0,
        }
        phi_next = 0.0 if self._done else self._potential()
        terms["potential_shaping"] = cfg.potential_weight * (
            cfg.gamma * phi_next - self._previous_potential
        )
        self._previous_potential = phi_next
        if option != previous_option:
            terms["option_switch"] = cfg.option_switch_penalty
        own_index = self.learner_index
        opponent_index = self.opponent_index
        if not self._done:
            for missile in self.env.outgoing_missiles_for(own_index):
                if not self.env.missile_guidance_flags(
                    missile.missile_id
                ).guided:
                    continue
                if not self.env.radar_lock[own_index]:
                    continue
                count = int(self._support_steps.get(missile.missile_id, 0))
                if count < cfg.support_reward_max_steps:
                    self._support_steps[missile.missile_id] = count + 1
                    terms["support_time"] = cfg.support_step_bonus
                    break
        for event in info.get("missile_events", []):
            event_type = event.get("type")
            actor = event.get("actor")
            target = event.get("target")
            if event_type == "launch" and actor == own_index:
                if event.get("accepted"):
                    terms["launch_quality"] = cfg.launch_quality_scale * (
                        dlz_quality - 0.5
                    )
                    terms["launch_cost"] = cfg.launch_cost
                else:
                    terms["invalid_launch"] = cfg.invalid_launch_penalty
            elif event_type == "hit":
                if actor == own_index:
                    terms["hit"] = cfg.hit_bonus
                elif target == own_index:
                    terms["damage"] = cfg.damage_penalty
            elif event_type == "missile_expired":
                if target == own_index:
                    terms["missile_defeated"] = cfg.missile_defeated_bonus
                elif actor == own_index:
                    terms["wasted_missile"] = cfg.wasted_missile_penalty
            elif event_type == "guidance_lost" and actor == own_index:
                terms["illumination_break"] = (
                    cfg.unavoidable_illumination_break_penalty
                    if incoming_urgent_at_start
                    else cfg.illumination_break_penalty
                )
            elif event_type == "decoyed":
                if target == own_index:
                    terms["decoy"] = cfg.decoyed_enemy_missile_bonus
                elif actor == own_index:
                    terms["decoy"] = 0.0
            elif (
                event_type == "countermeasure"
                and actor == own_index
                and event.get("accepted")
            ):
                terms["chaff"] = cfg.chaff_cost + (
                    cfg.effective_chaff_bonus
                    if incoming_guided_at_start
                    else 0.0
                )
        reason = self.env.termination_reason
        if self._done:
            learner_direct_win = reason == (
                "blue_win" if own_index == 0 else "blue_shot_down"
            )
            opponent_altitude_loss = reason == (
                "blue_win_red_altitude_loss"
                if own_index == 0
                else "blue_altitude_loss"
            )
            learner_direct_death = reason == (
                "blue_shot_down" if own_index == 0 else "blue_win"
            )
            learner_altitude_death = reason == (
                "blue_altitude_loss"
                if own_index == 0
                else "blue_win_red_altitude_loss"
            )
            if learner_direct_win:
                terms["terminal"] = cfg.kill_bonus
            elif opponent_altitude_loss:
                # An opponent-controlled drag that hits the floor is a
                # survival outcome, not a BVR kill or a successful merge.
                terms["terminal"] = 20.0
            elif learner_direct_death or learner_altitude_death:
                terms["terminal"] = cfg.death_penalty
            elif reason in {"mutual_kill", "mutual_altitude_loss"}:
                terms["terminal"] = cfg.mutual_penalty
            elif reason == "wvr_transition":
                terms["terminal"] = cfg.merge_penalty
            elif reason == "timeout":
                terms["terminal"] = cfg.timeout_penalty
        return {key: float(value) for key, value in terms.items()}

    def _observation(self) -> NDArray[np.float32]:
        return self._observation_for(
            self.learner_index,
            self.previous_option,
        )

    def _observation_for(
        self,
        own_index: int,
        previous_option: int,
        *,
        observation_schema: str | None = None,
    ) -> NDArray[np.float32]:
        schema = observation_schema or self.observation_schema
        if schema not in BVR_DUEL_OBSERVATION_SCHEMAS:
            raise ValueError(f"Unknown BVR duel observation schema {schema!r}")
        base = np.asarray(self.env._observation(own_index), dtype=np.float32)
        env = self.env
        metrics = env._sensor_target_metrics(own_index)
        rwr = env.sensor_model.rwr[own_index]
        radar_track = env.sensor_model.tracks[own_index]
        own_outgoing = env.outgoing_missiles_for(own_index)
        # Own fire-control custody is onboard telemetry. Incoming missile
        # guidance is deliberately absent: the pilot only has RWR warning and
        # launch-memory age, never the seeker/datalink flag.
        own_supported = bool(own_outgoing and env.radar_lock[own_index])
        own_missile_age_norm = (
            max(0.0, min(1.0, float(max(m.age_s for m in own_outgoing)) / 75.0))
            if own_outgoing
            else 1.0
        )
        dlz = self._dlz_quality(own_index)
        if metrics is not None:
            est_range = clamp(float(metrics["range_km"]) / 120.0, 0.0, 1.0)
            est_closure = clamp(float(metrics["closure_mps"]) / 800.0, -1.0, 1.0)
            est_ata = clamp(float(metrics["angle_off_deg"]) / 180.0, 0.0, 1.0)
            est_aspect = clamp(float(metrics["target_aspect_deg"]) / 180.0, 0.0, 1.0)
            energy = clamp(float(metrics["energy_advantage_m"]) / 10000.0, -1.0, 1.0)
        else:
            est_range = est_closure = est_ata = est_aspect = energy = 0.0
        rwr_bearing = (
            wrap_angle(rwr.bearing_rad - env.agents[own_index].yaw_rad)
            / math.pi
            if rwr.emitter_warning or rwr.launch_warning
            else 0.0
        )
        launch_memory = (
            clamp(rwr.launch_age_s / 75.0, 0.0, 1.0)
            if math.isfinite(rwr.launch_age_s)
            else 1.0
        )
        previous = np.zeros(N_OPTIONS, dtype=np.float32)
        previous[previous_option] = 1.0
        extra = np.asarray(
            [
                float(env.launch_ready_for(own_index)),
                dlz,
                est_range,
                est_closure,
                est_ata,
                est_aspect,
                energy,
                float(bool(own_outgoing)),
                float(own_supported),
                own_missile_age_norm,
                float(rwr.launch_warning),
                float(rwr.signal_strength if rwr.emitter_warning else 0.0),
                rwr_bearing,
                launch_memory,
                float(
                    rwr.emitter_warning
                    and not rwr.lock_warning
                    and not rwr.launch_warning
                ),
                float(rwr.lock_warning and not rwr.launch_warning),
                float(radar_track.lock),
                float(
                    radar_track.scan_block
                    / max(env.sensor_model.config.radar_scan_blocks - 1, 1)
                ),
                clamp(
                    radar_track.notch_timer_s
                    / max(
                        env.sensor_model.config.radar_notch_break_s,
                        1e-6,
                    ),
                    0.0,
                    1.0,
                ),
                clamp(radar_track.clutter_strength, 0.0, 1.0),
                *previous.tolist(),
            ],
            dtype=np.float32,
        )
        if schema == "bvr_local_v1":
            own = env.agents[own_index]
            source = {
                name: float(base[index])
                for index, name in enumerate(SENSOR_BVR_OBSERVATION_NAMES)
            }
            north = source["relative_north_norm"]
            east = source["relative_east_norm"]
            cosine, sine = math.cos(own.yaw_rad), math.sin(own.yaw_rad)
            source["relative_forward_norm"] = cosine * north + sine * east
            source["relative_right_norm"] = -sine * north + cosine * east
            base = np.asarray(
                [source[name] for name in BVR_LOCAL_SENSOR_OBSERVATION_NAMES],
                dtype=np.float32,
            )
        observation = np.concatenate([base, extra]).astype(np.float32)
        expected_dim = len(BVR_DUEL_OBSERVATION_SCHEMAS[schema])
        if observation.shape != (expected_dim,):
            raise RuntimeError(
                f"Duel observation dimension mismatch: {observation.shape}"
            )
        return observation

    def close(self) -> None:
        self.env.close()


def ace_option_for_observation(
    env: BVRDuelEnv,
    *,
    side: int = 1,
) -> int:
    """Discrete doctrine expert used only for BC warm start.

    It follows onboard track, RWR warning, launch memory and own weapon state.
    Incoming missile seeker/datalink truth and target ground truth are never
    read. The defensive choice is sticky to avoid one-step left/right or
    defend/attack chattering.
    """
    del side
    base_env = env.env
    own_index = env.learner_index
    own_outgoing = base_env.outgoing_missiles_for(own_index)
    supported_missiles = [
        missile
        for missile in own_outgoing
        if base_env.missile_guidance_flags(missile.missile_id).guided
    ]
    own_supported = bool(supported_missiles)
    rwr = base_env.sensor_model.rwr[own_index]
    own = base_env.agents[own_index]
    launch_age = rwr.launch_age_s
    # RWR tiers: search paint and hard lock do not automatically trigger a
    # break. After a launch warning, wait one decision interval before
    # committing to a defensive turn so beam/chaff timing can be learned.
    launch_reaction_delay_s = 1.0
    defense_active = bool(
        rwr.launch_warning
        and math.isfinite(launch_age)
        and launch_age + 1e-9 >= launch_reaction_delay_s
    )
    previous = int(env.previous_option)
    beam_options = {OPTION_BEAM_LEFT, OPTION_BEAM_RIGHT}
    notch_options = {OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT}
    crank_options = {OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT}

    def right_of_nose(bearing_rad: float) -> bool:
        return wrap_angle(bearing_rad - own.yaw_rad) >= 0.0

    # F-pole / crank-support: when both sides have shots in flight, a pilot
    # supports the own SARH missile from a 45-degree crank instead of beaming
    # and immediately making the own shot ballistic. This is the key
    # counter-launch behaviour that prevents mutual chaff-and-notch waste.
    own_age = (
        max(float(missile.age_s) for missile in supported_missiles)
        if supported_missiles
        else -1.0
    )
    incoming_age = float(launch_age) if math.isfinite(launch_age) else 0.0
    if (
        defense_active
        and own_outgoing
        and own_supported
        and own_age >= incoming_age + 1.0
    ):
        if previous in crank_options:
            return previous
        metrics = base_env._sensor_target_metrics(own_index)
        if metrics is not None:
            target_bearing = bearing_to_points(
                own.position_ned_m,
                np.asarray(metrics["position_ned_m"], dtype=float),
            )
        else:
            target_bearing = own.yaw_rad
        return (
            OPTION_CRANK_RIGHT
            if right_of_nose(target_bearing)
            else OPTION_CRANK_LEFT
        )

    if defense_active:
        threat_bearing = (
            rwr.launch_bearing_rad
            if rwr.launch_warning
            else (rwr.bearing_rad if rwr.emitter_warning else own.yaw_rad)
        )
        if env._chaff_release_ready(own_index):
            return (
                OPTION_NOTCH_RIGHT
                if right_of_nose(threat_bearing)
                else OPTION_NOTCH_LEFT
            )
        if previous in beam_options:
            return previous
        return (
            OPTION_BEAM_RIGHT
            if right_of_nose(threat_bearing)
            else OPTION_BEAM_LEFT
        )

    if own_outgoing and own_supported:
        if previous in crank_options:
            return previous
        metrics = base_env._sensor_target_metrics(own_index)
        if metrics is not None:
            target_bearing = bearing_to_points(
                own.position_ned_m,
                np.asarray(metrics["position_ned_m"], dtype=float),
            )
        else:
            target_bearing = own.yaw_rad
        return (
            OPTION_CRANK_RIGHT
            if right_of_nose(target_bearing)
            else OPTION_CRANK_LEFT
        )

    if (
        base_env.launch_ready_for(own_index)
        and env._dlz_quality(own_index) >= env.launch_dlz_threshold
        and (not own_outgoing or not own_supported)
    ):
        return OPTION_LAUNCH_INTERCEPT
    if own_outgoing:
        if previous in crank_options:
            return previous
        metrics = base_env._sensor_target_metrics(own_index)
        if metrics is not None:
            target_bearing = bearing_to_points(
                own.position_ned_m,
                np.asarray(metrics["position_ned_m"], dtype=float),
            )
        else:
            target_bearing = own.yaw_rad
        return (
            OPTION_CRANK_RIGHT
            if right_of_nose(target_bearing)
            else OPTION_CRANK_LEFT
        )
    return OPTION_PRESS_DRY

