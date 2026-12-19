"""1v1 beyond-visual-range environment with semi-active radar-homing missiles.

The environment is a deliberately transparent training vertical slice:

* both aircraft use the existing 3-DoF kinematic flight model;
* the generic missile model models boost, sustain, drag, proportional
  navigation and fire-control datalink command guidance; the shooter radar
  must continuously illuminate the target, and there is no autonomous seeker;
* observation is privileged ground truth in this first version, while the
  named sensor flags and missile-state channels make clear which information
  a later radar/RWR/ECM layer must estimate;
* when the aircraft reach visual range with no unresolved missiles in flight,
  the episode ends with ``wvr_transition`` for a later hand-off to the WVR
  policy.

The fourth action dimension is a quantized weapon command rather than a
continuous throttle axis. This keeps missile release and countermeasure use
auditable in replay traces and reward attribution.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .concepts import SensorPicture, TacticalConfig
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
from .missiles import MissileConfig, MissileGuidance, MissileModel, MissileState
from .sensors import RadarRWRModel, SensorConfig
from .state import AircraftState

DEFAULT_MAX_HEADING_DELTA_RAD = 0.20
DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD = 0.25
DEFAULT_MAX_SPEED_DELTA_MPS = 10.0
DEFAULT_FLIGHT_ACTION_FILTER_ALPHA = 0.55

WEAPON_LAUNCH_THRESHOLD = -0.8
WEAPON_DEPLOY_THRESHOLD = 0.8

BVR_PRIVILEGED_OBSERVATION_NAMES: tuple[str, ...] = (
    "own_health",
    "fuel_fraction",
    "flares_fraction",
    "missiles_fraction",
    "own_speed_norm",
    "own_altitude_norm",
    "sin_yaw",
    "cos_yaw",
    "flight_path_angle_norm",
    "load_factor_norm",
    "range_km_norm",
    "relative_north_norm",
    "relative_east_norm",
    "relative_down_norm",
    "closure_norm",
    "bearing_error_norm",
    "angle_off_norm",
    "target_aspect_norm",
    "relative_altitude_norm",
    "relative_speed_norm",
    "energy_advantage_norm",
    "target_detected",
    "radar_lock",
    "enemy_radar_lock",
    "rwr_warning",
    "missile_inbound",
    "within_launch_envelope",
    "within_visual_range",
    "active_incoming_missile_count_norm",
    "nearest_incoming_range_norm",
    "nearest_incoming_closure_norm",
    "incoming_bearing_error_norm",
    "incoming_sarh_illumination",
    "incoming_datalink_locked",
    "incoming_beam_quality",
    "active_outgoing_missile_count_norm",
    "nearest_outgoing_range_norm",
    "outgoing_sarh_illumination",
    "outgoing_datalink_locked",
    "launch_ready",
    "countermeasure_ready",
    "launch_cooldown_norm",
    "countermeasure_cooldown_norm",
    "time_remaining_norm",
    "beam_turn_cue",
    "beam_fpa_cue",
    "target_intercept_turn_cue",
    "recommended_speed_cue",
    "phase_bvr",
    "previous_heading_action",
    "previous_flight_path_action",
    "previous_speed_action",
    "previous_weapon_action",
)

_SENSOR_OBSERVATION_REPLACEMENTS = {
    "active_incoming_missile_count_norm": "rwr_signal_strength_norm",
    "nearest_incoming_range_norm": "rwr_emitter_bearing_norm",
    "nearest_incoming_closure_norm": "rwr_contact_age_norm",
    "incoming_bearing_error_norm": "rwr_launch_age_norm",
    "incoming_sarh_illumination": "rwr_launch_signal_strength_norm",
    "incoming_datalink_locked": "radar_track_age_norm",
    "incoming_beam_quality": "radar_track_quality_est",
}
SENSOR_BVR_OBSERVATION_NAMES: tuple[str, ...] = tuple(
    _SENSOR_OBSERVATION_REPLACEMENTS.get(name, name)
    for name in BVR_PRIVILEGED_OBSERVATION_NAMES
)
BVR_OBSERVATION_NAMES: tuple[str, ...] = BVR_PRIVILEGED_OBSERVATION_NAMES


@dataclass(frozen=True)
class BVRRewardConfig:
    """Explicit, per-term reward weights for the BVR learner.

    The rewards are intentionally dominated by weapon outcomes. Dense terms
    only pay for observable custody (radar track), effective defensive
    responses and confirmed defeats of incoming guidance. Every term is logged
    separately in ``info["reward_terms"]``.
    """

    time_step_penalty: float = -0.005
    action_smoothness_coef: float = 0.03
    control_effort_coef: float = 0.002
    heading_reversal_penalty: float = -0.08
    heading_reversal_threshold: float = 0.55
    weapon_switch_coef: float = 0.01
    weapon_mode_change_penalty: float = -0.03
    radar_track_reward: float = 0.02
    first_launch_bonus: float = 3.0
    repeat_launch_bonus: float = 0.5
    rejected_launch_penalty: float = -0.20
    missile_hit_bonus: float = 80.0
    kill_bonus: float = 100.0
    death_penalty: float = -180.0
    missile_defeated_bonus: float = 6.0
    illumination_support_bonus: float = 0.06
    illumination_break_penalty: float = -1.5
    wasted_missile_penalty: float = -4.0
    notch_bonus: float = 3.0
    decoy_bonus: float = 3.0
    defense_response_bonus: float = 0.15
    wasted_chaff_penalty: float = -0.08
    wvr_transition_bonus: float = 0.25
    timeout_penalty: float = -80.0


@dataclass
class BVRStepState:
    """Intermediate physical/event record used for rewards and trace output."""

    previous_action: NDArray[np.float32] | None
    action_targets: list[FlightTarget]
    weapon_modes: list[str]
    had_incoming_at_start: bool
    guided_incoming_at_start: bool
    nearest_incoming_range_m: float | None
    deploy_flags: list[bool]
    events: list[dict[str, Any]]
    crashed_indices: set[int]


class BVRRulePilot:
    """Interpretable rule pilot used as baseline, teacher and default red.

    Priority:

    1. If an incoming missile is active, beam/chaff unless this aircraft has an
       older semi-active missile already in flight. In that first-shot case it
       preserves radar illumination and releases chaff.
    2. Otherwise fly a lead-pursuit intercept and launch when radar custody and
       the semi-active launch envelope are both valid.
    """

    name = "bvr_rule"

    def action(self, env: "BVREnv", index: int = 0) -> NDArray[np.float32]:
        own = env.agents[index]
        if not own.alive or env.done:
            return np.zeros(4, dtype=np.float32)
        if env.observation_mode == "sensor":
            return self._sensor_action(env, index)

        incoming = env.incoming_missiles_for(index)
        guided_incoming = [
            missile
            for missile in incoming
            if env.missile_guidance_flags(missile.missile_id).guided
        ]
        own_outgoing = env.outgoing_missiles_for(index)
        threat = (
            min(
                guided_incoming,
                key=lambda missile: vector_norm(
                    own.position_ned_m - missile.position_ned_m
                ),
            )
            if guided_incoming
            else None
        )
        keep_illuminating = bool(
            threat is not None
            and own_outgoing
            and min(m.age_s for m in own_outgoing) >= threat.age_s + 0.1
        )
        if threat is not None and not keep_illuminating:
            heading, flight_path = env.beam_guidance_for(index, threat)
            speed = clamp(max(own.speed_mps, 290.0), 250.0, 340.0)
            deploy = bool(
                own.flares > 0
                and env.countermeasure_cooldown_s[index] <= 0.0
                and vector_norm(own.position_ned_m - threat.position_ned_m)
                <= env.missile_model.config.chaff_range_km * 1000.0
            )
            target = FlightTarget(
                heading_rad=heading,
                altitude_m=own.altitude_m,
                speed_mps=speed,
                flight_path_angle_rad=flight_path,
            )
            return env.flight_target_to_action(
                index,
                target,
                weapon=1.0 if deploy else 0.0,
            )

        target_aircraft = env.agents[1 - index]
        if not target_aircraft.alive:
            return np.zeros(4, dtype=np.float32)
        heading = lead_pursuit_heading(
            own.position_ned_m,
            own.speed_mps,
            target_aircraft.position_ned_m,
            target_aircraft.velocity_ned_mps,
        )
        relative = target_aircraft.position_ned_m - own.position_ned_m
        horizontal = max(math.hypot(float(relative[0]), float(relative[1])), 1.0)
        flight_path = clamp(
            math.atan2(-float(relative[2]), horizontal),
            -0.15,
            0.15,
        )
        target = FlightTarget(
            heading_rad=heading,
            altitude_m=max(
                target_aircraft.altitude_m,
                env.tactical.min_safe_altitude_m + 300.0,
            ),
            speed_mps=285.0,
            flight_path_angle_rad=flight_path,
        )
        launch = bool(
            env.launch_ready_for(index)
            and own.missiles > 0
            and not own_outgoing
        )
        deploy = bool(
            keep_illuminating
            and threat is not None
            and own.flares > 0
            and env.countermeasure_cooldown_s[index] <= 0.0
            and vector_norm(own.position_ned_m - threat.position_ned_m)
            <= env.missile_model.config.chaff_range_km * 1000.0
        )
        return env.flight_target_to_action(
            index,
            target,
            weapon=1.0 if deploy else (-1.0 if launch else 0.0),
        )

    def _sensor_action(
        self,
        env: "BVREnv",
        index: int,
    ) -> NDArray[np.float32]:
        """Rule pilot restricted to radar-track and RWR estimates."""
        own = env.agents[index]
        rwr = env.sensor_model.rwr[index]
        own_outgoing = env.outgoing_missiles_for(index)
        launch_memory_active = bool(
            rwr.launch_warning
            or (
                math.isfinite(rwr.launch_age_s)
                and rwr.launch_age_s
                < env.sensor_model.config.rwr_launch_memory_s
            )
        )
        keep_illuminating = bool(
            launch_memory_active
            and own_outgoing
            and math.isfinite(rwr.launch_age_s)
            and min(m.age_s for m in own_outgoing)
            >= rwr.launch_age_s + 0.1
        )
        if launch_memory_active and not keep_illuminating:
            heading, flight_path = env.sensor_beam_guidance_for(index)
            target = FlightTarget(
                heading_rad=heading,
                altitude_m=own.altitude_m,
                speed_mps=clamp(max(own.speed_mps, 290.0), 250.0, 340.0),
                flight_path_angle_rad=flight_path,
            )
            # RWR has signal strength but not range. Chaff is reserved for
            # high signal strength rather than granted a magic distance.
            deploy = bool(
                own.flares > 0
                and env.countermeasure_cooldown_s[index] <= 0.0
                and 0.78 <= rwr.launch_strength <= 0.90
            )
            return env.flight_target_to_action(
                index,
                target,
                weapon=1.0 if deploy else 0.0,
            )

        metrics = env._sensor_target_metrics(index)
        if metrics is None:
            track = env.sensor_model.tracks[index]
            if track.position_ned_m is not None:
                search_heading = bearing_to_points(
                    own.position_ned_m,
                    track.position_ned_m,
                )
            elif env.sensor_model.rwr[index].emitter_warning:
                search_heading = env.sensor_model.rwr[index].bearing_rad
            else:
                search_heading = own.yaw_rad
            target = FlightTarget(
                heading_rad=search_heading,
                altitude_m=own.altitude_m,
                speed_mps=clamp(max(own.speed_mps, 280.0), 250.0, 320.0),
                flight_path_angle_rad=own.pitch_rad,
            )
            return env.flight_target_to_action(
                index,
                target,
                weapon=0.0,
            )

        estimated_position = np.asarray(
            metrics["position_ned_m"],
            dtype=float,
        )
        estimated_velocity = np.asarray(
            metrics["velocity_ned_mps"],
            dtype=float,
        )
        heading = lead_pursuit_heading(
            own.position_ned_m,
            own.speed_mps,
            estimated_position,
            estimated_velocity,
        )
        relative = estimated_position - own.position_ned_m
        horizontal = max(
            math.hypot(float(relative[0]), float(relative[1])),
            1.0,
        )
        flight_path = clamp(
            math.atan2(-float(relative[2]), horizontal),
            -0.15,
            0.15,
        )
        target = FlightTarget(
            heading_rad=heading,
            altitude_m=max(
                float(metrics["target_altitude_m"]),
                env.tactical.min_safe_altitude_m + 300.0,
            ),
            speed_mps=285.0,
            flight_path_angle_rad=flight_path,
        )
        launch = bool(
            env.launch_ready_for(index)
            and own.missiles > 0
            and not own_outgoing
        )
        deploy = bool(
            keep_illuminating
            and rwr.launch_warning
            and own.flares > 0
            and env.countermeasure_cooldown_s[index] <= 0.0
            and 0.78 <= rwr.launch_strength <= 0.90
        )
        return env.flight_target_to_action(
            index,
            target,
            weapon=1.0 if deploy else (-1.0 if launch else 0.0),
        )


class BVRRandomPilot:
    """Uniform random baseline over the four normalized action dimensions."""

    name = "bvr_random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def action(self, env: "BVREnv", index: int = 0) -> NDArray[np.float32]:
        del env, index
        return self.rng.uniform(-1.0, 1.0, size=4).astype(np.float32)


class BVRRulePolicyAdapter:
    """Common callable interface for evaluation code."""

    name = "bvr_rule"

    def __init__(self) -> None:
        self.pilot = BVRRulePilot()

    def act(
        self,
        env: "BVREnv",
        observation: NDArray[np.float32] | None = None,
        *,
        deterministic: bool = True,
    ) -> NDArray[np.float32]:
        del observation, deterministic
        return self.pilot.action(env, 0)

    __call__ = act


class BVRRandomPolicyAdapter:
    """Deterministic-seeded random policy wrapper for baseline evaluation."""

    name = "bvr_random"

    def __init__(self, seed: int = 0) -> None:
        self.pilot = BVRRandomPilot(seed)

    def act(
        self,
        env: "BVREnv",
        observation: NDArray[np.float32] | None = None,
        *,
        deterministic: bool = True,
    ) -> NDArray[np.float32]:
        del observation, deterministic
        return self.pilot.action(env, 0)

    __call__ = act


class BVREnv(gym.Env):
    """Two-aircraft 1v1 BVR environment.

    Action (4,): ``[heading_delta, flight_path_delta, speed_delta,
    weapon_command]``. The first three dimensions pass through an actuator
    low-pass (alpha 0.55) before conversion to physical flight targets. The
    fourth is quantized with wide confidence thresholds:

    * ``weapon_command <= -0.8`` requests a missile launch;
    * ``weapon_command >= +0.8`` requests one countermeasure packet;
    * values in between keep the current weapon state.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        seed: int = 0,
        randomize: bool = True,
        max_time_s: float = 360.0,
        tactical: TacticalConfig | None = None,
        missile_config: MissileConfig | None = None,
        sensor_config: SensorConfig | None = None,
        reward_config: BVRRewardConfig | None = None,
        observation_mode: str = "privileged",
        max_launch_range_km: float = 50.0,
        min_launch_range_km: float = 5.0,
        radar_gimbal_deg: float = 60.0,
        launch_cooldown_s: float = 1.5,
        countermeasure_cooldown_s: float = 1.0,
        max_missiles: int = 2,
        max_flares: int = 16,
        max_heading_delta_rad: float = DEFAULT_MAX_HEADING_DELTA_RAD,
        max_flight_path_delta_rad: float = DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
        max_speed_delta_mps: float = DEFAULT_MAX_SPEED_DELTA_MPS,
        flight_action_filter_alpha: float = DEFAULT_FLIGHT_ACTION_FILTER_ALPHA,
    ) -> None:
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.randomize = bool(randomize)
        self.max_time_s = float(max_time_s)
        self.tactical = tactical or TacticalConfig(
            radar_range_km=120.0,
            visual_range_km=10.0,
            bvr_min_range_km=15.0,
            rwr_cone_deg=60.0,
            min_safe_altitude_m=600.0,
            decision_interval_s=0.5,
        )
        if observation_mode not in {"privileged", "sensor"}:
            raise ValueError(
                "observation_mode must be 'privileged' or 'sensor'."
            )
        self.observation_mode = observation_mode
        self.observation_names = (
            SENSOR_BVR_OBSERVATION_NAMES
            if self.observation_mode == "sensor"
            else BVR_PRIVILEGED_OBSERVATION_NAMES
        )
        self.missile_model = MissileModel(missile_config)
        self.sensor_model = RadarRWRModel(sensor_config, n_observers=2)
        self.reward_config = reward_config or BVRRewardConfig()
        self.max_launch_range_km = float(max_launch_range_km)
        self.min_launch_range_km = float(min_launch_range_km)
        self.radar_gimbal_deg = float(radar_gimbal_deg)
        self.launch_cooldown_limit_s = float(launch_cooldown_s)
        self.countermeasure_cooldown_limit_s = float(countermeasure_cooldown_s)
        self.max_missiles = int(max_missiles)
        self.max_flares = int(max_flares)
        self.max_heading_delta_rad = float(max_heading_delta_rad)
        self.max_flight_path_delta_rad = float(max_flight_path_delta_rad)
        self.max_speed_delta_mps = float(max_speed_delta_mps)
        if not 0.0 < flight_action_filter_alpha <= 1.0:
            raise ValueError(
                "flight_action_filter_alpha must lie in (0, 1]."
            )
        self.flight_action_filter_alpha = float(flight_action_filter_alpha)
        self.rule_pilot = BVRRulePilot()

        self.agents: list[AircraftState] = []
        self.fdms: list[KinematicFDM] = []
        self.missiles: list[MissileState] = []
        self.next_missile_id = 1
        self.radar_lock = np.zeros(2, dtype=bool)
        self.launch_cooldown_s = np.zeros(2, dtype=float)
        self.countermeasure_cooldown_s = np.zeros(2, dtype=float)
        self.launch_count_by_owner = np.zeros(2, dtype=int)
        self.shot_down_by: dict[int, int] = {}
        self._missile_guidance: dict[int, tuple[bool, bool, bool]] = {}
        self._missile_guidance_previous: dict[int, bool] = {}
        self._missile_loss_reported: set[int] = set()
        self._last_action = np.zeros(4, dtype=np.float32)
        self._last_raw_action = np.zeros(4, dtype=np.float32)
        self._filtered_flight_actions = np.zeros((2, 3), dtype=np.float64)
        self._has_last_action = False
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason: str | None = None

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.observation_names),),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Reset and public helpers
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        del options
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.randomize:
            separation_m = float(self.rng.uniform(65_000.0, 95_000.0))
            own_altitude_m = float(self.rng.uniform(6500.0, 10_000.0))
            target_altitude_m = float(self.rng.uniform(6500.0, 10_000.0))
            lateral_m = float(self.rng.uniform(-6000.0, 6000.0))
            own_yaw = float(self.rng.uniform(-0.15, 0.15))
            target_yaw = wrap_angle(math.pi + float(self.rng.uniform(-0.15, 0.15)))
            own_speed = float(self.rng.uniform(230.0, 300.0))
            target_speed = float(self.rng.uniform(230.0, 300.0))
        else:
            separation_m = 80_000.0
            own_altitude_m = 8000.0
            target_altitude_m = 8000.0
            lateral_m = 0.0
            own_yaw = 0.0
            target_yaw = math.pi
            own_speed = 260.0
            target_speed = 260.0

        own_position = np.array(
            [-0.5 * separation_m, -0.5 * lateral_m, -own_altitude_m],
            dtype=float,
        )
        target_position = np.array(
            [0.5 * separation_m, 0.5 * lateral_m, -target_altitude_m],
            dtype=float,
        )
        self.agents = [
            AircraftState(
                entity_id="blue",
                team="blue",
                position_ned_m=own_position,
                velocity_ned_mps=forward_vector(0.0, 0.0, own_yaw) * own_speed,
                yaw_rad=own_yaw,
                pitch_rad=0.0,
                flares=self.max_flares,
                missiles=self.max_missiles,
            ),
            AircraftState(
                entity_id="red",
                team="red",
                position_ned_m=target_position,
                velocity_ned_mps=forward_vector(0.0, 0.0, target_yaw)
                * target_speed,
                yaw_rad=target_yaw,
                pitch_rad=0.0,
                flares=self.max_flares,
                missiles=self.max_missiles,
            ),
        ]
        self.fdms = [KinematicFDM(max_load_factor=7.0) for _ in range(2)]
        self.missiles = []
        self.next_missile_id = 1
        self.launch_cooldown_s[:] = 0.0
        self.countermeasure_cooldown_s[:] = 0.0
        self.launch_count_by_owner[:] = 0
        self.shot_down_by = {}
        self._missile_guidance = {}
        self._missile_guidance_previous = {}
        self._missile_loss_reported = set()
        self._last_action = np.zeros(4, dtype=np.float32)
        self._last_raw_action = np.zeros(4, dtype=np.float32)
        self._filtered_flight_actions[:] = 0.0
        self._has_last_action = False
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        self.sensor_model.reset(seed=int(self.rng.integers(0, 2**32 - 1)))
        self._update_radar_locks(dt=0.0)

        observation = self._observation(0)
        return observation, self._info(
            reward_terms={},
            events=[],
            weapon_modes=["hold", "hold"],
            action_targets=None,
            step_state=None,
        )

    def action_to_weapon_mode(self, value: float) -> str:
        if value <= WEAPON_LAUNCH_THRESHOLD:
            return "launch"
        if value >= WEAPON_DEPLOY_THRESHOLD:
            return "deploy"
        return "hold"

    def flight_target_to_action(
        self,
        index: int,
        target: FlightTarget,
        *,
        weapon: float = 0.0,
    ) -> NDArray[np.float32]:
        own = self.agents[index]
        target_fpa = (
            target.flight_path_angle_rad
            if target.flight_path_angle_rad is not None
            else math.asin(
                clamp(
                    (target.altitude_m - own.altitude_m)
                    / max(target.speed_mps * 15.0, 1.0),
                    -0.45,
                    0.45,
                )
            )
        )
        return np.array(
            [
                clamp(
                    wrap_angle(target.heading_rad - own.yaw_rad)
                    / self.max_heading_delta_rad,
                    -1.0,
                    1.0,
                ),
                clamp(
                    (target_fpa - own.pitch_rad)
                    / self.max_flight_path_delta_rad,
                    -1.0,
                    1.0,
                ),
                clamp(
                    (target.speed_mps - own.speed_mps) / self.max_speed_delta_mps,
                    -1.0,
                    1.0,
                ),
                clamp(float(weapon), -1.0, 1.0),
            ],
            dtype=np.float32,
        )

    def rule_action(self, index: int = 0) -> NDArray[np.float32]:
        return self.rule_pilot.action(self, index)

    def incoming_missiles_for(self, target_index: int) -> list[MissileState]:
        return [
            missile
            for missile in self.missiles
            if missile.alive and missile.target_index == target_index
        ]

    def outgoing_missiles_for(self, owner_index: int) -> list[MissileState]:
        return [
            missile
            for missile in self.missiles
            if missile.alive and missile.owner_index == owner_index
        ]

    def missile_guidance_flags(self, missile_id: int) -> MissileGuidance:
        guided, seeker, datalink = self._missile_guidance.get(
            missile_id,
            (False, False, False),
        )
        return MissileGuidance(
            guided=guided,
            seeker_locked=seeker,
            datalink_locked=datalink,
            target_beaming=False,
        )

    def launch_ready_for(self, index: int) -> bool:
        return bool(self._launch_envelope(index) and self.launch_cooldown_s[index] <= 0.0)

    def beam_guidance_for(
        self,
        index: int,
        threat: MissileState,
    ) -> tuple[float, float]:
        """Return a 3-D beam tangent heading/FPA closest to current motion."""
        own = self.agents[index]
        los = unit_vector(own.position_ned_m - threat.position_ned_m)
        up = np.array([0.0, 0.0, -1.0], dtype=float)
        tangent = np.cross(los, up)
        if vector_norm(tangent) < 0.2:
            tangent = np.cross(los, np.array([1.0, 0.0, 0.0], dtype=float))
        tangent = unit_vector(tangent)
        own_forward = unit_vector(own.forward())
        if float(np.dot(tangent, own_forward)) < 0.0:
            tangent = -tangent
        heading = math.atan2(float(tangent[1]), float(tangent[0]))
        flight_path = clamp(
            math.asin(clamp(-float(tangent[2]), -1.0, 1.0)),
            -0.25,
            0.25,
        )
        return heading, flight_path

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(
        self,
        action: NDArray[np.float32],
        *,
        opponent_action: NDArray[np.float32] | None = None,
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called on a finished BVREnv; call reset().")
        learner_action = np.asarray(action, dtype=float).reshape(-1)
        if learner_action.shape != (4,):
            raise ValueError(
                f"Expected action shape (4,), got {learner_action.shape}"
            )
        learner_action = np.clip(learner_action, -1.0, 1.0)
        raw_actions = [
            learner_action.astype(np.float32),
            (
                self.rule_action(1)
                if opponent_action is None
                else np.clip(
                    np.asarray(opponent_action, dtype=np.float32).reshape(4),
                    -1.0,
                    1.0,
                )
            ),
        ]
        previous_action = (
            self._last_action.copy() if self._has_last_action else None
        )
        actions: list[NDArray[np.float32]] = []
        alpha = self.flight_action_filter_alpha
        for index, raw_action in enumerate(raw_actions):
            raw_array = np.asarray(raw_action, dtype=np.float64).reshape(-1)
            previous_filtered = self._filtered_flight_actions[index]
            filtered = (
                alpha * raw_array[:3]
                + (1.0 - alpha) * previous_filtered
            )
            self._filtered_flight_actions[index] = filtered
            actions.append(
                np.array(
                    [
                        filtered[0],
                        filtered[1],
                        filtered[2],
                        raw_array[3],
                    ],
                    dtype=np.float32,
                )
            )
        self._last_raw_action = raw_actions[0].astype(np.float32)
        self._last_action = actions[0]
        self._has_last_action = True

        incoming_at_start = self.incoming_missiles_for(0)
        had_incoming_at_start = bool(incoming_at_start)
        guided_incoming_at_start = any(
            self.missile_guidance_flags(missile.missile_id).guided
            for missile in incoming_at_start
        )
        nearest_incoming_range = (
            min(
                vector_norm(
                    self.agents[0].position_ned_m - missile.position_ned_m
                )
                for missile in incoming_at_start
            )
            if incoming_at_start
            else None
        )

        weapon_modes = [
            self.action_to_weapon_mode(float(actions[index][3]))
            for index in range(2)
        ]
        action_targets = [
            self._action_to_flight_target(index, actions[index])
            for index in range(2)
        ]
        for index in range(2):
            if self.agents[index].alive:
                self.agents[index] = self.fdms[index].step(
                    self.agents[index],
                    action_targets[index].normalized(),
                    self.tactical.decision_interval_s,
                )

        self.time_s += self.tactical.decision_interval_s
        self.step_count += 1
        self.launch_cooldown_s = np.maximum(
            0.0,
            self.launch_cooldown_s - self.tactical.decision_interval_s,
        )
        self.countermeasure_cooldown_s = np.maximum(
            0.0,
            self.countermeasure_cooldown_s - self.tactical.decision_interval_s,
        )

        events: list[dict[str, Any]] = []
        crashed: set[int] = set()
        for index in range(2):
            agent = self.agents[index]
            if agent.alive and agent.altitude_m <= self.tactical.min_safe_altitude_m:
                agent.alive = False
                agent.health = 0.0
                crashed.add(index)
                events.append(
                    {
                        "type": "altitude_loss",
                        "actor": index,
                        "time_s": self.time_s,
                    }
                )

        deploy_flags = [False, False]
        self._update_radar_locks(dt=self.tactical.decision_interval_s)

        if all(agent.alive for agent in self.agents):
            for index in range(2):
                mode = weapon_modes[index]
                if mode == "deploy":
                    accepted, reason = self._accept_countermeasure(index)
                    events.append(
                        {
                            "type": "countermeasure",
                            "actor": index,
                            "accepted": accepted,
                            "reason": reason,
                            "time_s": self.time_s,
                        }
                    )
                    deploy_flags[index] = accepted
                elif mode == "launch":
                    accepted, reason, missile = self._accept_launch(index)
                    events.append(
                        {
                            "type": "launch",
                            "actor": index,
                            "target": 1 - index,
                            "accepted": accepted,
                            "reason": reason,
                            "missile_id": (
                                missile.missile_id if missile is not None else None
                            ),
                            "time_s": self.time_s,
                        }
                    )

        if self.observation_mode == "sensor":
            for event in events:
                if event["type"] == "launch" and event.get("accepted"):
                    actor = int(event["actor"])
                    target_index = int(event["target"])
                    self.sensor_model.notify_launch(
                        target_index=target_index,
                        shooter=self.agents[actor],
                        target=self.agents[target_index],
                        time_s=self.time_s,
                        rng=self.rng,
                    )

        self._advance_missiles(deploy_flags, events)
        self._apply_damage(events)
        self._deactivate_orphaned_missiles()
        self._check_termination(crashed, events)

        step_state = BVRStepState(
            previous_action=previous_action,
            action_targets=action_targets,
            weapon_modes=weapon_modes,
            had_incoming_at_start=had_incoming_at_start,
            guided_incoming_at_start=guided_incoming_at_start,
            nearest_incoming_range_m=nearest_incoming_range,
            deploy_flags=deploy_flags,
            events=events,
            crashed_indices=crashed,
        )
        reward_terms = self._reward_components(step_state)
        reward = float(sum(reward_terms.values()))

        observation = self._observation(0)
        info = self._info(
            reward_terms=reward_terms,
            events=events,
            weapon_modes=weapon_modes,
            action_targets=action_targets,
            step_state=step_state,
        )
        info["total_reward"] = reward
        info["raw_control_action"] = [
            float(value) for value in raw_actions[0]
        ]
        info["applied_control_action"] = [
            float(value) for value in actions[0]
        ]
        terminated = bool(
            self.done and self.termination_reason not in {"timeout"}
        )
        truncated = bool(
            self.done and self.termination_reason == "timeout"
        )
        return observation, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Physics and events
    # ------------------------------------------------------------------
    def _action_to_flight_target(
        self,
        index: int,
        action: NDArray[np.float32],
    ) -> FlightTarget:
        own = self.agents[index]
        return FlightTarget(
            heading_rad=wrap_angle(
                own.heading_rad + float(action[0]) * self.max_heading_delta_rad
            ),
            altitude_m=clamp(
                own.altitude_m,
                self.tactical.min_safe_altitude_m + 150.0,
                15_000.0,
            ),
            speed_mps=clamp(
                own.speed_mps + float(action[2]) * self.max_speed_delta_mps,
                100.0,
                380.0,
            ),
            flight_path_angle_rad=clamp(
                own.pitch_rad + float(action[1]) * self.max_flight_path_delta_rad,
                -0.7,
                0.7,
            ),
        ).normalized()

    def _accept_countermeasure(self, index: int) -> tuple[bool, str]:
        own = self.agents[index]
        if self.countermeasure_cooldown_s[index] > 0.0:
            return False, "countermeasure_cooldown"
        if own.flares <= 0:
            return False, "no_countermeasures"
        own.flares -= 1
        self.countermeasure_cooldown_s[index] = (
            self.countermeasure_cooldown_limit_s
        )
        return True, "deployed"

    def _accept_launch(
        self,
        index: int,
    ) -> tuple[bool, str, MissileState | None]:
        own = self.agents[index]
        target = self.agents[1 - index]
        if own.missiles <= 0:
            return False, "no_missiles", None
        if self.launch_cooldown_s[index] > 0.0:
            return False, "launch_cooldown", None
        if not target.alive:
            return False, "target_not_alive", None
        if not self.radar_lock[index]:
            return False, "no_radar_lock", None
        if self.observation_mode == "sensor":
            metrics = self._sensor_target_metrics(index)
            if metrics is None:
                return False, "no_radar_track", None
            range_km = float(metrics["range_km"])
            target_aspect_deg = float(metrics["target_aspect_deg"])
        else:
            range_km = (
                vector_norm(target.position_ned_m - own.position_ned_m)
                / 1000.0
            )
            target_aspect_deg = self._target_aspect_deg(index)
        if range_km > self.max_launch_range_km:
            return False, "outside_max_launch_range", None
        if range_km < self.min_launch_range_km:
            return False, "inside_min_launch_range", None
        if target_aspect_deg > 75.0:
            return False, "target_aspect_too_high", None
        if not self._launch_envelope(index):
            return False, "outside_launch_envelope", None

        missile = self.missile_model.launch(
            missile_id=self.next_missile_id,
            owner_index=index,
            target_index=1 - index,
            shooter=own,
        )
        self.next_missile_id += 1
        self.missiles.append(missile)
        own.missiles -= 1
        self.launch_cooldown_s[index] = self.launch_cooldown_limit_s
        self.launch_count_by_owner[index] += 1
        status = self.missile_model.guidance_status(
            missile,
            shooter=own,
            target=target,
            shooter_has_radar_lock=self.radar_lock[index],
        )
        self._missile_guidance[missile.missile_id] = (
            status.guided,
            status.seeker_locked,
            status.datalink_locked,
        )
        self._missile_guidance_previous[missile.missile_id] = status.guided
        return True, "launched", missile

    def _advance_missiles(
        self,
        deploy_flags: list[bool],
        events: list[dict[str, Any]],
    ) -> None:
        substeps = max(
            1,
            int(round(self.tactical.decision_interval_s / 0.1)),
        )
        dt = self.tactical.decision_interval_s / substeps
        for substep in range(substeps):
            for missile in list(self.missiles):
                if not missile.alive:
                    continue
                target = self.agents[missile.target_index]
                shooter = self.agents[missile.owner_index]
                previous_guided = self._missile_guidance_previous.get(
                    missile.missile_id,
                    False,
                )
                # One released packet can be observed by every incoming seeker
                # during the first integration slice, then drifts/disperses.
                deploy = bool(deploy_flags[missile.target_index] and substep == 0)
                outcome = self.missile_model.step(
                    missile,
                    shooter=shooter,
                    target=target,
                    shooter_has_radar_lock=bool(
                        self.radar_lock[missile.owner_index]
                    ),
                    dt=dt,
                    rng=self.rng,
                    deploy_countermeasure=deploy,
                )
                self._missile_guidance[missile.missile_id] = (
                    outcome.guided,
                    outcome.seeker_locked,
                    outcome.datalink_locked,
                )

                if outcome.deceived:
                    events.append(
                        {
                            "type": "decoyed",
                            "missile_id": missile.missile_id,
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "time_s": self.time_s,
                            "range_km": outcome.range_m / 1000.0,
                        }
                    )
                if (
                    previous_guided
                    and not outcome.guided
                    and not outcome.deceived
                    and missile.missile_id not in self._missile_loss_reported
                ):
                    cause = self._guidance_loss_cause(
                        missile,
                        outcome,
                    )
                    self._missile_loss_reported.add(missile.missile_id)
                    events.append(
                        {
                            "type": "guidance_lost",
                            "missile_id": missile.missile_id,
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "cause": cause,
                            "time_s": self.time_s,
                            "range_km": outcome.range_m / 1000.0,
                        }
                    )
                if outcome.hit:
                    events.append(
                        {
                            "type": "hit",
                            "missile_id": missile.missile_id,
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "time_s": self.time_s,
                            "miss_distance_m": outcome.miss_distance_m,
                        }
                    )
                elif outcome.expired:
                    events.append(
                        {
                            "type": "missile_expired",
                            "missile_id": missile.missile_id,
                            "actor": missile.owner_index,
                            "target": missile.target_index,
                            "time_s": self.time_s,
                            "min_target_range_m": missile.min_target_range_m,
                        }
                    )
                self._missile_guidance_previous[missile.missile_id] = (
                    outcome.guided
                )

    def _guidance_loss_cause(self, missile: MissileState, outcome: Any) -> str:
        target = self.agents[missile.target_index]
        relative = target.position_ned_m - missile.position_ned_m
        los = unit_vector(relative)
        target_speed = max(target.speed_mps, 1e-6)
        target_dir = target.velocity_ned_mps / target_speed
        beaming = (
            vector_norm(relative) / 1000.0
            >= self.missile_model.config.notch_min_range_km
            and abs(float(np.dot(target_dir, los)))
            <= self.missile_model.config.notch_dot_threshold
        )
        if beaming and not outcome.seeker_locked and not outcome.datalink_locked:
            return "notch"
        if not self.agents[missile.owner_index].alive:
            return "shooter_lost"
        if not self.radar_lock[missile.owner_index]:
            return "radar_lock_lost"
        return "datalink_lost"

    def _apply_damage(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            if event["type"] != "hit":
                continue
            target_index = int(event["target"])
            if self.agents[target_index].alive:
                self.agents[target_index].health = 0.0
                self.agents[target_index].alive = False
                self.shot_down_by[target_index] = int(event["actor"])

    def _deactivate_orphaned_missiles(self) -> None:
        for missile in self.missiles:
            if missile.alive and not self.agents[missile.target_index].alive:
                missile.alive = False

    def _ballistic_miss_is_harmless(
        self,
        missile: MissileState,
        survivor_index: int,
    ) -> bool:
        if self.missile_guidance_flags(missile.missile_id).guided:
            return False
        survivor = self.agents[survivor_index]
        relative_position = (
            survivor.position_ned_m - missile.position_ned_m
        )
        relative_velocity = (
            survivor.velocity_ned_mps - missile.velocity_ned_mps
        )
        speed_sq = float(np.dot(relative_velocity, relative_velocity))
        if speed_sq <= 1e-9:
            closest_range = vector_norm(relative_position)
        else:
            time_to_cpa = max(
                0.0,
                -float(np.dot(relative_position, relative_velocity)) / speed_sq,
            )
            closest_range = vector_norm(
                relative_position + relative_velocity * time_to_cpa
            )
        return bool(
            closest_range
            > self.missile_model.config.hit_radius_m * 2.0
        )

    def _check_termination(
        self,
        crashed: set[int],
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        own_alive = self.agents[0].alive
        target_alive = self.agents[1].alive
        if self.time_s >= self.max_time_s:
            self.done = True
            self.termination_reason = "timeout"
            return
        if not own_alive or not target_alive:
            if not own_alive and not target_alive:
                self.done = True
                if 0 in crashed or 1 in crashed:
                    self.termination_reason = "mutual_altitude_loss"
                else:
                    self.termination_reason = "mutual_kill"
                return

            survivor_index = 0 if own_alive else 1
            dead_index = 1 - survivor_index
            # A dead shooter's final SARH round may still coast into the
            # survivor. Do not award victory merely because the enemy died
            # first; continue until every remaining hostile missile either
            # hits, expires, or is provably a ballistic miss.
            remaining_threats = [
                missile
                for missile in self.missiles
                if missile.alive
                and missile.owner_index == dead_index
                and missile.target_index == survivor_index
            ]
            unresolved = False
            for missile in remaining_threats:
                if self._ballistic_miss_is_harmless(
                    missile,
                    survivor_index,
                ):
                    missile.alive = False
                    if events is not None:
                        events.append(
                            {
                                "type": "missile_harmless",
                                "missile_id": missile.missile_id,
                                "actor": missile.owner_index,
                                "target": missile.target_index,
                                "reason": "ballistic_cpa_outside_hit_radius",
                                "time_s": self.time_s,
                            }
                        )
                else:
                    unresolved = True
            if unresolved:
                return

            self.done = True
            if not own_alive:
                self.termination_reason = (
                    "blue_altitude_loss" if 0 in crashed else "blue_shot_down"
                )
            else:
                self.termination_reason = (
                    "blue_win_red_altitude_loss"
                    if 1 in crashed
                    else "blue_win"
                )
            return
        range_m = vector_norm(
            self.agents[1].position_ned_m - self.agents[0].position_ned_m
        )
        active_missiles = any(missile.alive for missile in self.missiles)
        if (
            range_m / 1000.0 <= self.tactical.visual_range_km
            and not active_missiles
        ):
            self.done = True
            self.termination_reason = "wvr_transition"
            return

    # ------------------------------------------------------------------
    # Radar, geometry and observation
    # ------------------------------------------------------------------
    def _target_beaming_against(
        self,
        observer_index: int,
        target_index: int,
    ) -> bool:
        observer = self.agents[observer_index]
        target = self.agents[target_index]
        relative = target.position_ned_m - observer.position_ned_m
        range_km = vector_norm(relative) / 1000.0
        los = unit_vector(relative)
        speed = max(target.speed_mps, 1e-6)
        velocity_dir = target.velocity_ned_mps / speed
        return bool(
            range_km >= self.missile_model.config.notch_min_range_km
            and abs(float(np.dot(velocity_dir, los)))
            <= self.missile_model.config.notch_dot_threshold
        )

    def _update_radar_locks(self, dt: float | None = None) -> None:
        if self.observation_mode == "sensor":
            step_dt = (
                self.tactical.decision_interval_s if dt is None else float(dt)
            )
            self.sensor_model.update(
                self.agents,
                time_s=self.time_s,
                dt=step_dt,
                rng=self.rng,
            )
            self.sensor_model.update_incoming(
                self.agents,
                self.missiles,
                time_s=self.time_s,
            )
            for index in range(2):
                self.radar_lock[index] = bool(
                    self.sensor_model.tracks[index].lock
                )
            return
        for index in range(2):
            observer = self.agents[index]
            target = self.agents[1 - index]
            if not observer.alive or not target.alive:
                self.radar_lock[index] = False
                continue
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
            self.radar_lock[index] = bool(
                range_km <= self.tactical.radar_range_km
                and angle_deg <= self.radar_gimbal_deg
                and not self._target_beaming_against(index, 1 - index)
            )
        # Privileged control still keeps a shadow sensor picture so replay and
        # telemetry can inspect either aircraft's onboard view without changing
        # the privileged policy's physics or observations.
        step_dt = (
            self.tactical.decision_interval_s if dt is None else float(dt)
        )
        self.sensor_model.update(
            self.agents,
            time_s=self.time_s,
            dt=step_dt,
            rng=self.rng,
        )
        self.sensor_model.update_incoming(
            self.agents,
            self.missiles,
            time_s=self.time_s,
        )

    def _sensor_target_metrics(
        self,
        index: int,
    ) -> dict[str, float | np.ndarray] | None:
        """Return geometry derived only from the observer's estimated track."""
        if self.observation_mode != "sensor":
            return None
        own = self.agents[index]
        track = self.sensor_model.tracks[index]
        if (
            not track.valid
            or track.position_ned_m is None
        ):
            return None
        estimated_position = np.asarray(
            track.position_ned_m,
            dtype=float,
        )
        estimated_velocity = np.asarray(
            track.velocity_ned_mps,
            dtype=float,
        )
        relative = estimated_position - own.position_ned_m
        range_m = max(vector_norm(relative), 1e-6)
        los = unit_vector(relative)
        bearing_error = wrap_angle(
            bearing_to_points(own.position_ned_m, estimated_position)
            - own.yaw_rad
        )
        angle_off_deg = math.degrees(
            math.acos(
                clamp(
                    float(np.dot(unit_vector(own.forward()), los)),
                    -1.0,
                    1.0,
                )
            )
        )
        target_speed = vector_norm(estimated_velocity)
        if target_speed > 20.0:
            target_forward = unit_vector(estimated_velocity)
            aspect_dot = float(np.dot(target_forward, -los))
            target_aspect_deg = math.degrees(
                math.acos(clamp(aspect_dot, -1.0, 1.0))
            )
        else:
            target_aspect_deg = 90.0
        relative_velocity = estimated_velocity - own.velocity_ned_mps
        closure = -float(np.dot(relative_velocity, los))
        estimated_altitude = float(-estimated_position[2])
        estimated_energy = (
            estimated_altitude + target_speed * target_speed / (2.0 * G0)
        )
        energy_advantage = own.energy_height_m(G0) - estimated_energy
        return {
            "position_ned_m": estimated_position,
            "velocity_ned_mps": estimated_velocity,
            "relative_ned_m": relative,
            "range_m": range_m,
            "range_km": range_m / 1000.0,
            "los": los,
            "closure_mps": closure,
            "bearing_error_rad": bearing_error,
            "angle_off_deg": angle_off_deg,
            "target_aspect_deg": target_aspect_deg,
            "target_altitude_m": estimated_altitude,
            "target_speed_mps": target_speed,
            "energy_advantage_m": energy_advantage,
        }

    def sensor_beam_guidance_for(self, index: int) -> tuple[float, float]:
        """Beam cue from RWR bearing only (azimuth; no elevation or range)."""
        state = self.sensor_model.rwr[index]
        if not state.launch_warning:
            return self.agents[index].yaw_rad, 0.0
        bearing = state.launch_bearing_rad
        own = self.agents[index]
        candidates = [
            wrap_angle(bearing + math.pi / 2.0),
            wrap_angle(bearing - math.pi / 2.0),
        ]
        heading = min(
            candidates,
            key=lambda candidate: abs(wrap_angle(candidate - own.yaw_rad)),
        )
        return heading, 0.0

    def _target_aspect_deg(self, index: int) -> float:
        own = self.agents[index]
        target = self.agents[1 - index]
        relative = target.position_ned_m - own.position_ned_m
        los_from_target = -unit_vector(relative)
        return math.degrees(
            math.acos(
                clamp(
                    float(np.dot(unit_vector(target.forward()), los_from_target)),
                    -1.0,
                    1.0,
                )
            )
        )

    def _launch_envelope(self, index: int) -> bool:
        own = self.agents[index]
        target = self.agents[1 - index]
        if not own.alive or not target.alive or own.missiles <= 0:
            return False
        if not self.radar_lock[index]:
            return False
        if self.observation_mode == "sensor":
            metrics = self._sensor_target_metrics(index)
            if metrics is None:
                return False
            range_km = float(metrics["range_km"])
            target_aspect_deg = float(metrics["target_aspect_deg"])
            return bool(
                self.min_launch_range_km <= range_km <= self.max_launch_range_km
                and target_aspect_deg <= 75.0
            )
        range_km = vector_norm(target.position_ned_m - own.position_ned_m) / 1000.0
        return bool(
            self.min_launch_range_km <= range_km <= self.max_launch_range_km
            and self._target_aspect_deg(index) <= 75.0
        )

    def _target_detected(self, index: int) -> bool:
        if self.observation_mode == "sensor":
            return bool(self.sensor_model.tracks[index].valid)
        target = self.agents[index]
        other = self.agents[1 - index]
        return bool(
            target.alive
            and other.alive
            and vector_norm(other.position_ned_m - target.position_ned_m) / 1000.0
            <= self.tactical.radar_range_km
        )

    def _sensor_picture(self, index: int) -> SensorPicture:
        if self.observation_mode == "sensor":
            rwr = self.sensor_model.rwr[index]
            track = self.sensor_model.tracks[index]
            return SensorPicture(
                target_detected=bool(track.valid),
                radar_lock=bool(self.radar_lock[index]),
                rwr_warning=bool(
                    rwr.emitter_warning
                    or rwr.lock_warning
                    or rwr.launch_warning
                ),
                missile_inbound=bool(rwr.launch_warning),
            )
        guided_incoming = [
            missile
            for missile in self.incoming_missiles_for(index)
            if self.missile_guidance_flags(missile.missile_id).guided
        ]
        return SensorPicture(
            target_detected=self._target_detected(index),
            radar_lock=bool(self.radar_lock[index]),
            rwr_warning=bool(
                self.radar_lock[1 - index]
                or bool(guided_incoming)
            ),
            missile_inbound=bool(guided_incoming),
        )

    def _beam_cue_for(self, index: int) -> tuple[float, float]:
        if self.observation_mode == "sensor":
            state = self.sensor_model.rwr[index]
            if not state.launch_warning:
                return 0.0, 0.0
            heading, _ = self.sensor_beam_guidance_for(index)
            own = self.agents[index]
            return (
                float(wrap_angle(heading - own.yaw_rad) / math.pi),
                0.0,
            )
        incoming = [
            missile
            for missile in self.incoming_missiles_for(index)
            if self._missile_guidance.get(
                missile.missile_id,
                (False, False, False),
            )[0]
        ]
        if not incoming:
            return 0.0, 0.0
        threat = min(
            incoming,
            key=lambda missile: vector_norm(
                self.agents[index].position_ned_m - missile.position_ned_m
            ),
        )
        heading, flight_path = self.beam_guidance_for(index, threat)
        own = self.agents[index]
        return (
            float(wrap_angle(heading - own.yaw_rad) / math.pi),
            float(flight_path / 0.7),
        )

    def _sensor_observation(self, index: int) -> NDArray[np.float32]:
        """Build the 53-D observation without target ground truth."""
        own = self.agents[index]
        sensor = self._sensor_picture(index)
        rwr = self.sensor_model.rwr[index]
        track = self.sensor_model.tracks[index]
        metrics = self._sensor_target_metrics(index)
        if metrics is not None:
            range_km = float(metrics["range_km"])
            relative = np.asarray(metrics["relative_ned_m"], dtype=float)
            closure = float(metrics["closure_mps"])
            bearing_error = float(metrics["bearing_error_rad"])
            angle_off_deg = float(metrics["angle_off_deg"])
            target_aspect_deg = float(metrics["target_aspect_deg"])
            relative_altitude = (
                float(metrics["target_altitude_m"]) - own.altitude_m
            )
            relative_speed = (
                float(metrics["target_speed_mps"]) - own.speed_mps
            )
            energy_advantage = float(metrics["energy_advantage_m"])
            within_visual = track.source == "visual"
            estimated_position = np.asarray(
                metrics["position_ned_m"],
                dtype=float,
            )
            estimated_velocity = np.asarray(
                metrics["velocity_ned_mps"],
                dtype=float,
            )
            if vector_norm(estimated_velocity) > 20.0:
                intercept_heading = lead_pursuit_heading(
                    own.position_ned_m,
                    own.speed_mps,
                    estimated_position,
                    estimated_velocity,
                )
                target_cue = wrap_angle(
                    intercept_heading - own.yaw_rad
                ) / math.pi
            else:
                target_cue = 0.0
        else:
            range_km = self.tactical.radar_range_km
            relative = np.zeros(3, dtype=float)
            closure = 0.0
            bearing_error = 0.0
            angle_off_deg = 180.0
            target_aspect_deg = 90.0
            relative_altitude = 0.0
            relative_speed = 0.0
            energy_advantage = 0.0
            within_visual = False
            if track.position_ned_m is not None:
                memory_bearing = bearing_to_points(
                    own.position_ned_m,
                    track.position_ned_m,
                )
                target_cue = wrap_angle(
                    memory_bearing - own.yaw_rad
                ) / math.pi
            else:
                target_cue = 0.0

        launch_warning = bool(rwr.launch_warning)
        emitter_warning = bool(
            rwr.emitter_warning or rwr.lock_warning
        )
        signal_strength = (
            rwr.signal_strength if emitter_warning else 0.0
        )
        launch_strength = (
            rwr.launch_strength if launch_warning else 0.0
        )
        signal_strength = clamp(
            max(signal_strength, launch_strength),
            0.0,
            1.0,
        )
        if launch_warning:
            bearing_reference = rwr.launch_bearing_rad
        elif emitter_warning:
            bearing_reference = rwr.bearing_rad
        else:
            bearing_reference = own.yaw_rad
        rwr_bearing_norm = (
            wrap_angle(bearing_reference - own.yaw_rad) / math.pi
            if (launch_warning or emitter_warning)
            else 0.0
        )
        contact_age_norm = (
            0.0
            if emitter_warning
            else (
                clamp(rwr.contact_age_s / 10.0, 0.0, 1.0)
                if math.isfinite(rwr.contact_age_s)
                else 1.0
            )
        )
        launch_age_norm = (
            clamp(rwr.launch_age_s / 12.0, 0.0, 1.0)
            if math.isfinite(rwr.launch_age_s)
            else 1.0
        )
        track_age_norm = (
            clamp(track.age_s / 6.0, 0.0, 1.0)
            if math.isfinite(track.age_s)
            else 1.0
        )
        track_quality = float(track.quality) if track.valid else 0.0

        outgoing = sorted(
            self.outgoing_missiles_for(index),
            key=lambda missile: missile.missile_id,
        )
        if outgoing:
            nearest_outgoing = outgoing[0]
            flags = self._missile_guidance.get(
                nearest_outgoing.missile_id,
                (False, False, False),
            )
            if flags[2] and metrics is not None:
                estimated_target_position = np.asarray(
                    metrics["position_ned_m"],
                    dtype=float,
                )
                outgoing_range = clamp(
                    vector_norm(
                        estimated_target_position - nearest_outgoing.position_ned_m
                    )
                    / 80_000.0,
                    0.0,
                    1.5,
                )
            else:
                outgoing_range = 1.0
            outgoing_seeker = float(flags[2])
            outgoing_datalink = float(flags[2])
        else:
            outgoing_range = 1.0
            outgoing_seeker = 0.0
            outgoing_datalink = 0.0

        beam_cue_heading, beam_cue_fpa = self._beam_cue_for(index)
        speed_cue = clamp((285.0 - own.speed_mps) / 60.0, -1.0, 1.0)
        values = [
            own.health,
            own.fuel_fraction,
            own.flares / max(self.max_flares, 1),
            own.missiles / max(self.max_missiles, 1),
            own.speed_mps / 400.0,
            own.altitude_m / 15_000.0,
            math.sin(own.yaw_rad),
            math.cos(own.yaw_rad),
            own.pitch_rad / 0.7,
            own.load_factor / 9.0,
            range_km / 120.0,
            float(relative[0]) / 120_000.0,
            float(relative[1]) / 120_000.0,
            float(relative[2]) / 20_000.0,
            closure / 800.0,
            bearing_error / math.pi,
            angle_off_deg / 180.0,
            target_aspect_deg / 180.0,
            relative_altitude / 10_000.0,
            relative_speed / 200.0,
            energy_advantage / 20_000.0,
            float(sensor.target_detected),
            float(sensor.radar_lock),
            float(rwr.lock_warning),
            float(sensor.rwr_warning),
            float(sensor.missile_inbound),
            float(self._launch_envelope(index)),
            float(within_visual),
            signal_strength,
            rwr_bearing_norm,
            contact_age_norm,
            launch_age_norm,
            launch_strength,
            track_age_norm,
            track_quality,
            len(outgoing) / 4.0,
            outgoing_range,
            outgoing_seeker,
            outgoing_datalink,
            float(self.launch_ready_for(index)),
            float(
                own.flares > 0
                and self.countermeasure_cooldown_s[index] <= 0.0
            ),
            self.launch_cooldown_s[index]
            / max(self.launch_cooldown_limit_s, 1e-6),
            self.countermeasure_cooldown_s[index]
            / max(self.countermeasure_cooldown_limit_s, 1e-6),
            clamp(
                (self.max_time_s - self.time_s) / self.max_time_s,
                0.0,
                1.0,
            ),
            beam_cue_heading,
            beam_cue_fpa,
            target_cue,
            speed_cue,
            float(self.termination_reason != "wvr_transition"),
            float(self._last_action[0]),
            float(self._last_action[1]),
            float(self._last_action[2]),
            float(self._last_action[3]),
        ]
        return np.asarray(values, dtype=np.float32)

    def _observation(self, index: int) -> NDArray[np.float32]:
        if self.observation_mode == "sensor":
            return self._sensor_observation(index)
        own = self.agents[index]
        target = self.agents[1 - index]
        relative = target.position_ned_m - own.position_ned_m
        range_m = max(vector_norm(relative), 1e-6)
        range_km = range_m / 1000.0
        los = unit_vector(relative)
        bearing_error = wrap_angle(
            bearing_to_points(own.position_ned_m, target.position_ned_m)
            - own.yaw_rad
        )
        angle_off_deg = math.degrees(
            math.acos(
                clamp(
                    float(np.dot(unit_vector(own.forward()), los)),
                    -1.0,
                    1.0,
                )
            )
        )
        target_aspect_deg = self._target_aspect_deg(index)
        relative_velocity = target.velocity_ned_mps - own.velocity_ned_mps
        closure = -float(np.dot(relative_velocity, los))
        energy_advantage = own.energy_height_m(G0) - target.energy_height_m(G0)
        sensor = self._sensor_picture(index)

        incoming = sorted(
            (
                missile
                for missile in self.incoming_missiles_for(index)
                if self.missile_guidance_flags(missile.missile_id).guided
            ),
            key=lambda missile: vector_norm(
                missile.position_ned_m - own.position_ned_m
            ),
        )
        if incoming:
            nearest_incoming = incoming[0]
            incoming_relative = nearest_incoming.position_ned_m - own.position_ned_m
            incoming_range = max(vector_norm(incoming_relative), 1e-6)
            incoming_los = unit_vector(incoming_relative)
            missile_to_own_los = -incoming_los
            nearest_incoming_range = clamp(incoming_range / 80_000.0, 0.0, 1.5)
            incoming_closure = clamp(
                -float(
                    np.dot(
                        own.velocity_ned_mps
                        - nearest_incoming.velocity_ned_mps,
                        missile_to_own_los,
                    )
                )
                / 800.0,
                -1.0,
                1.0,
            )
            incoming_bearing = wrap_angle(
                bearing_to_points(
                    own.position_ned_m,
                    nearest_incoming.position_ned_m,
                )
                - own.yaw_rad
            )
            incoming_bearing_norm = incoming_bearing / math.pi
            flags = self._missile_guidance.get(
                nearest_incoming.missile_id,
                (False, False, False),
            )
            incoming_seeker = float(flags[2])
            incoming_datalink = float(flags[2])
            own_speed = max(own.speed_mps, 1e-6)
            own_velocity_dir = own.velocity_ned_mps / own_speed
            # Target (own aircraft) is beamed to the missile when own velocity
            # is perpendicular to the missile-to-aircraft line of sight.
            beam_quality = 1.0 - min(
                abs(float(np.dot(own_velocity_dir, missile_to_own_los))),
                1.0,
            )
        else:
            nearest_incoming_range = 1.0
            incoming_closure = 0.0
            incoming_bearing_norm = 0.0
            incoming_seeker = 0.0
            incoming_datalink = 0.0
            beam_quality = 0.0

        outgoing = sorted(
            self.outgoing_missiles_for(index),
            key=lambda missile: vector_norm(
                target.position_ned_m - missile.position_ned_m
            ),
        )
        if outgoing:
            nearest_outgoing = outgoing[0]
            outgoing_range = clamp(
                vector_norm(
                    target.position_ned_m - nearest_outgoing.position_ned_m
                )
                / 80_000.0,
                0.0,
                1.5,
            )
            flags = self._missile_guidance.get(
                nearest_outgoing.missile_id,
                (False, False, False),
            )
            outgoing_seeker = float(flags[2])
            outgoing_datalink = float(flags[2])
        else:
            outgoing_range = 1.0
            outgoing_seeker = 0.0
            outgoing_datalink = 0.0

        beam_cue_heading, beam_cue_fpa = self._beam_cue_for(index)
        intercept_heading = lead_pursuit_heading(
            own.position_ned_m,
            own.speed_mps,
            target.position_ned_m,
            target.velocity_ned_mps,
        )
        target_cue = wrap_angle(intercept_heading - own.yaw_rad) / math.pi
        speed_cue = clamp((285.0 - own.speed_mps) / 60.0, -1.0, 1.0)

        values = [
            own.health,
            own.fuel_fraction,
            own.flares / max(self.max_flares, 1),
            own.missiles / max(self.max_missiles, 1),
            own.speed_mps / 400.0,
            own.altitude_m / 15_000.0,
            math.sin(own.yaw_rad),
            math.cos(own.yaw_rad),
            own.pitch_rad / 0.7,
            own.load_factor / 9.0,
            range_km / 120.0,
            float(relative[0]) / 120_000.0,
            float(relative[1]) / 120_000.0,
            float(relative[2]) / 20_000.0,
            closure / 800.0,
            bearing_error / math.pi,
            angle_off_deg / 180.0,
            target_aspect_deg / 180.0,
            (target.altitude_m - own.altitude_m) / 10_000.0,
            (target.speed_mps - own.speed_mps) / 200.0,
            energy_advantage / 20_000.0,
            float(sensor.target_detected),
            float(sensor.radar_lock),
            float(self.radar_lock[1 - index]),
            float(sensor.rwr_warning),
            float(sensor.missile_inbound),
            float(self._launch_envelope(index)),
            float(range_km <= self.tactical.visual_range_km),
            len(incoming) / 4.0,
            nearest_incoming_range,
            incoming_closure,
            incoming_bearing_norm,
            incoming_seeker,
            incoming_datalink,
            beam_quality,
            len(outgoing) / 4.0,
            outgoing_range,
            outgoing_seeker,
            outgoing_datalink,
            float(self.launch_ready_for(index)),
            float(
                own.flares > 0 and self.countermeasure_cooldown_s[index] <= 0.0
            ),
            self.launch_cooldown_s[index] / max(self.launch_cooldown_limit_s, 1e-6),
            self.countermeasure_cooldown_s[index]
            / max(self.countermeasure_cooldown_limit_s, 1e-6),
            clamp((self.max_time_s - self.time_s) / self.max_time_s, 0.0, 1.0),
            beam_cue_heading,
            beam_cue_fpa,
            target_cue,
            speed_cue,
            float(self.termination_reason != "wvr_transition"),
            float(self._last_action[0]),
            float(self._last_action[1]),
            float(self._last_action[2]),
            float(self._last_action[3]),
        ]
        return np.asarray(values, dtype=np.float32)

    # ------------------------------------------------------------------
    # Reward and diagnostics
    # ------------------------------------------------------------------
    def _reward_components(self, state: BVRStepState) -> dict[str, float]:
        cfg = self.reward_config
        terms = {
            "time_step": cfg.time_step_penalty,
            "action_smoothness": 0.0,
            "control_effort": 0.0,
            "heading_reversal": 0.0,
            "weapon_switch": 0.0,
            "weapon_mode_change": 0.0,
            "radar_track": 0.0,
            "illumination_support": 0.0,
            "illumination_break": 0.0,
            "first_launch": 0.0,
            "repeat_launch": 0.0,
            "launch_rejected": 0.0,
            "missile_hit": 0.0,
            "wasted_missile": 0.0,
            "kill": 0.0,
            "death": 0.0,
            "missile_defeated": 0.0,
            "notch": 0.0,
            "decoy": 0.0,
            "defense_response": 0.0,
            "wasted_chaff": 0.0,
            "wvr_transition": 0.0,
            "timeout": 0.0,
        }
        if state.previous_action is not None:
            delta = self._last_action - state.previous_action
            terms["action_smoothness"] = (
                -cfg.action_smoothness_coef
                * float(np.mean(delta[:3].astype(float) ** 2))
            )
            terms["control_effort"] = (
                -cfg.control_effort_coef
                * float(np.mean(self._last_action[:3].astype(float) ** 2))
            )
            heading_now = float(self._last_action[0])
            heading_prev = float(state.previous_action[0])
            fpa_now = float(self._last_action[1])
            fpa_prev = float(state.previous_action[1])
            threshold = cfg.heading_reversal_threshold
            strong_heading_reversal = (
                heading_now * heading_prev < 0.0
                and abs(heading_now) >= threshold
                and abs(heading_prev) >= threshold
            )
            strong_fpa_reversal = (
                fpa_now * fpa_prev < 0.0
                and abs(fpa_now) >= threshold
                and abs(fpa_prev) >= threshold
            )
            if strong_heading_reversal or strong_fpa_reversal:
                terms["heading_reversal"] = cfg.heading_reversal_penalty
            terms["weapon_switch"] = (
                -cfg.weapon_switch_coef * float(delta[3]) ** 2
            )
            previous_mode = self.action_to_weapon_mode(
                float(state.previous_action[3])
            )
            current_mode = self.action_to_weapon_mode(
                float(self._last_action[3])
            )
            if previous_mode != current_mode:
                terms["weapon_mode_change"] = cfg.weapon_mode_change_penalty
        if self.radar_lock[0] and self.agents[1].alive:
            terms["radar_track"] = cfg.radar_track_reward
        supported_sarh = sum(
            1
            for missile in self.outgoing_missiles_for(0)
            if self._missile_guidance.get(
                missile.missile_id,
                (False, False, False),
            )[2]
        )
        terms["illumination_support"] = (
            cfg.illumination_support_bonus * min(supported_sarh, 2)
        )

        for event in state.events:
            event_type = event["type"]
            if event_type == "launch":
                if event["accepted"] and event["actor"] == 0:
                    if self.launch_count_by_owner[0] == 1:
                        terms["first_launch"] = cfg.first_launch_bonus
                    else:
                        terms["repeat_launch"] = cfg.repeat_launch_bonus
                elif not event["accepted"] and event["actor"] == 0:
                    terms["launch_rejected"] += cfg.rejected_launch_penalty
            elif event_type == "countermeasure" and event["actor"] == 0:
                if state.deploy_flags[0]:
                    defensive = bool(
                        state.guided_incoming_at_start
                        and state.nearest_incoming_range_m is not None
                        and state.nearest_incoming_range_m
                        <= self.missile_model.config.chaff_range_km * 1000.0
                    )
                    if defensive:
                        terms["defense_response"] = cfg.defense_response_bonus
                    else:
                        terms["wasted_chaff"] = cfg.wasted_chaff_penalty
            elif event_type == "hit" and event["actor"] == 0:
                terms["missile_hit"] += cfg.missile_hit_bonus
            elif event_type == "missile_expired" and event["target"] == 0:
                terms["missile_defeated"] += cfg.missile_defeated_bonus
            elif event_type == "missile_expired" and event["actor"] == 0:
                terms["wasted_missile"] += cfg.wasted_missile_penalty
            elif event_type == "decoyed" and event["target"] == 0:
                terms["decoy"] += cfg.decoy_bonus
            elif (
                event_type == "guidance_lost"
                and event["actor"] == 0
                and event.get("cause") in {"radar_lock_lost", "shooter_lost"}
            ):
                terms["illumination_break"] += cfg.illumination_break_penalty
            elif (
                event_type == "guidance_lost"
                and event["target"] == 0
                and event.get("cause") == "notch"
            ):
                terms["notch"] += cfg.notch_bonus

        if not self.agents[0].alive:
            terms["death"] = cfg.death_penalty
        elif not self.agents[1].alive or self.shot_down_by.get(1) == 0:
            terms["kill"] = cfg.kill_bonus
        if self.termination_reason == "wvr_transition":
            terms["wvr_transition"] = cfg.wvr_transition_bonus
        if self.termination_reason == "timeout":
            terms["timeout"] = cfg.timeout_penalty
        return {name: float(value) for name, value in terms.items()}

    def _decision_intent(
        self,
        weapon_modes: list[str],
        events: list[dict[str, Any]],
    ) -> str:
        mode = weapon_modes[0]
        if mode == "deploy":
            for event in events:
                if event["type"] == "countermeasure" and event["actor"] == 0:
                    if not event["accepted"]:
                        return f"countermeasure_rejected:{event['reason']}"
                    if any(
                        item["type"] == "decoyed" and item["target"] == 0
                        for item in events
                    ) or any(
                        self.missile_guidance_flags(missile.missile_id).guided
                        for missile in self.incoming_missiles_for(0)
                    ):
                        return "defensive_countermeasure"
                    return "countermeasure_without_guidance_custody"
        if mode == "launch":
            for event in events:
                if event["type"] == "launch" and event["actor"] == 0:
                    if event["accepted"]:
                        return "launch_authorized"
                    return f"launch_rejected:{event['reason']}"
        if any(
            self.missile_guidance_flags(missile.missile_id).guided
            for missile in self.incoming_missiles_for(0)
        ):
            return "defensive_beam_or_notch"
        if not self.radar_lock[0]:
            return "radar_reacquire"
        if self._launch_envelope(0) and self.outgoing_missiles_for(0):
            return "support_missile_datalink"
        return "radar_intercept"

    def _missile_snapshot(self, missile: MissileState) -> dict[str, Any]:
        target = self.agents[missile.target_index]
        flags = self._missile_guidance.get(
            missile.missile_id,
            (False, False, False),
        )
        return {
            "missile_id": missile.missile_id,
            "owner_index": missile.owner_index,
            "target_index": missile.target_index,
            "position_ned_m": [float(value) for value in missile.position_ned_m],
            "velocity_ned_mps": [
                float(value) for value in missile.velocity_ned_mps
            ],
            "speed_mps": missile.speed_mps,
            "age_s": missile.age_s,
            "alive": missile.alive,
            "range_to_target_km": vector_norm(
                target.position_ned_m - missile.position_ned_m
            )
            / 1000.0,
            "guided": flags[0],
            "seeker_locked": flags[1],
            "datalink_locked": flags[2],
            "sarh_illuminated": flags[2],
            "decoy_timer_s": missile.decoy_timer_s,
            "notch_timer_s": missile.notch_timer_s,
            "min_target_range_m": missile.min_target_range_m,
        }

    def _info(
        self,
        *,
        reward_terms: dict[str, float],
        events: list[dict[str, Any]],
        weapon_modes: list[str],
        action_targets: list[FlightTarget] | None,
        step_state: BVRStepState | None,
    ) -> dict[str, Any]:
        sensor = self._sensor_picture(0)
        own = self.agents[0]
        target = self.agents[1]
        info: dict[str, Any] = {
            "observation_names": self.observation_names,
            "observation_mode": self.observation_mode,
            "time_s": self.time_s,
            "range_km": vector_norm(
                target.position_ned_m - own.position_ned_m
            )
            / 1000.0,
            "phase": "bvr" if self.termination_reason != "wvr_transition" else "wvr_handoff",
            "sensor_picture": asdict(sensor),
            "enemy_radar_lock": bool(self.radar_lock[1]),
            "weapon_mode": weapon_modes[0],
            "decision_intent": self._decision_intent(weapon_modes, events),
            "reward_terms": dict(reward_terms),
            "missile_events": events,
            "missiles": [self._missile_snapshot(missile) for missile in self.missiles],
            "missile_guidance": {
                str(missile.missile_id): {
                    "guided": bool(self._missile_guidance[missile.missile_id][0]),
                    "seeker_locked": bool(
                        self._missile_guidance[missile.missile_id][1]
                    ),
                    "datalink_locked": bool(
                        self._missile_guidance[missile.missile_id][2]
                    ),
                    "sarh_illuminated": bool(
                        self._missile_guidance[missile.missile_id][2]
                    ),
                }
                for missile in self.missiles
                if missile.missile_id in self._missile_guidance
            },
            "agents": [
                {
                    "entity_id": agent.entity_id,
                    "team": agent.team,
                    "position_ned_m": [
                        float(value) for value in agent.position_ned_m
                    ],
                    "velocity_ned_mps": [
                        float(value) for value in agent.velocity_ned_mps
                    ],
                    "yaw_rad": agent.yaw_rad,
                    "pitch_rad": agent.pitch_rad,
                    "roll_rad": agent.roll_rad,
                    "speed_mps": agent.speed_mps,
                    "altitude_m": agent.altitude_m,
                    "alive": agent.alive,
                    "health": agent.health,
                    "missiles": agent.missiles,
                    "flares": agent.flares,
                    "load_factor": agent.load_factor,
                }
                for agent in self.agents
            ],
            "termination_reason": self.termination_reason,
            "done": self.done,
        }
        if self.observation_mode == "sensor":
            info["sensor_track"] = self.sensor_model.track_snapshot(0)
            info["rwr_state"] = self.sensor_model.rwr_snapshot(0)
            info["policy_observation_uses_ground_truth_target"] = False
        else:
            info["policy_observation_uses_ground_truth_target"] = True
        if action_targets is not None:
            info["action_target"] = {
                "heading_rad": action_targets[0].heading_rad,
                "altitude_m": action_targets[0].altitude_m,
                "speed_mps": action_targets[0].speed_mps,
                "flight_path_angle_rad": action_targets[0].flight_path_angle_rad,
            }
        if step_state is not None:
            info["had_incoming_at_start"] = step_state.had_incoming_at_start
            info["deploy_flags"] = list(step_state.deploy_flags)
        return info

