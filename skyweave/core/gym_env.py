"""Gymnasium wrapper for the first 1v1 vertical slice."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Gymnasium is required for AirCombatEnv. Install with: pip install -e '.[sim]'"
    ) from exc

from .concepts import SensorPicture, TacticalConcepts, extract_concepts
from .decision import FlightTarget, MissionContext
from .geometry import (
    bearing_to_points,
    clamp,
    unit_vector,
    vector_norm,
    wrap_angle,
)
from .opponent import ReactiveTargetPolicy
from .sensors import (
    SensorConfig,
    VisualPerception,
    VisualSensor,
    target_in_forward_visual_cone,
)
from .state import AircraftState
from .simulation import (
    SCENARIOS,
    AirCombatWorld,
    Scenario,
    TargetBehavior,
    sample_wvr_scenario,
)

DEFAULT_MAX_HEADING_DELTA_RAD = 0.20
DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD = 0.25
DEFAULT_MAX_SPEED_DELTA_MPS = 10.0

OBSERVATION_NAMES: tuple[str, ...] = (
    "roll_norm",
    "pitch_norm",
    "load_factor_norm",
    "yaw_sin",
    "yaw_cos",
    "altitude_norm",
    "speed_norm",
    "fuel_fraction",
    "ammo_fraction",
    "range_norm",
    "relative_north_norm",
    "relative_east_norm",
    "relative_down_norm",
    "bearing_error_norm",
    "altitude_error_norm",
    "speed_error_norm",
    "closure_norm",
    "angle_off_norm",
    "gun_lead_error_norm",
    "target_aspect_norm",
    "energy_advantage_norm",
    "target_detected",
    "visual_contact",
    "rwr_warning",
    "missile_inbound",
    "within_bvr_envelope",
    "within_gun_envelope",
    "gun_solution_ready",
    "enemy_gun_threat",
    "engagement_active",
    "previous_heading_action",
    "previous_flight_path_action",
    "previous_speed_action",
)
OBSERVATION_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(OBSERVATION_NAMES)
}


def build_agent_observation(
    own,
    target,
    concepts,
    last_action: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Build the canonical 33-dim per-agent observation."""
    relative = target.position_ned_m - own.position_ned_m
    bearing_error = wrap_angle(
        bearing_to_points(own.position_ned_m, target.position_ned_m) - own.yaw_rad
    )
    values = [
        own.roll_rad / np.pi,
        own.pitch_rad / (np.pi / 2.0),
        own.load_factor / 9.0,
        np.sin(own.yaw_rad),
        np.cos(own.yaw_rad),
        own.altitude_m / 15000.0,
        own.speed_mps / 350.0,
        own.fuel_fraction,
        own.ammo_fraction,
        concepts.range_km / 120.0,
        relative[0] / 120000.0,
        relative[1] / 120000.0,
        relative[2] / 20000.0,
        bearing_error / np.pi,
        (target.altitude_m - own.altitude_m) / 2000.0,
        (target.speed_mps - own.speed_mps) / 200.0,
        concepts.closure_mps / 500.0,
        concepts.angle_off_deg / 180.0,
        concepts.gun_lead_error_deg / 180.0,
        concepts.target_aspect_deg / 180.0,
        concepts.energy_advantage_m / 10000.0,
        float(concepts.target_detected),
        float(concepts.visual_contact),
        float(concepts.rwr_warning),
        float(concepts.missile_inbound),
        float(concepts.within_bvr_envelope),
        float(concepts.within_gun_envelope),
        float(concepts.gun_solution_ready),
        float(concepts.enemy_gun_threat),
        float(concepts.engagement_active),
        float(last_action[0]),
        float(last_action[1]),
        float(last_action[2]),
    ]
    return np.asarray(values, dtype=np.float32)


class AircraftStation:
    """Local sensors and control history for one aircraft in a shared world."""

    def __init__(
        self,
        world: AirCombatWorld,
        *,
        red: bool = False,
        observation_mode: str = "sensor",
        sensor_config: SensorConfig | None = None,
        max_heading_delta_rad: float = DEFAULT_MAX_HEADING_DELTA_RAD,
        max_flight_path_delta_rad: float = DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
        max_speed_delta_mps: float = DEFAULT_MAX_SPEED_DELTA_MPS,
    ) -> None:
        super().__init__()
        self.world = world
        self.scenario = world.scenario
        self._red = red
        if observation_mode not in {"privileged", "sensor"}:
            raise ValueError(
                "observation_mode must be 'privileged' or 'sensor'."
            )
        self.observation_mode = observation_mode
        self.sensor_config = sensor_config or SensorConfig()
        self.visual_sensor = VisualSensor(self.sensor_config)
        self.sensor_rng = np.random.default_rng(0)
        self._visual_perception: VisualPerception | None = None
        self._perceived_target: AircraftState | None = None
        self._perceived_concepts: TacticalConcepts | None = None
        self.max_heading_delta_rad = max_heading_delta_rad
        self.max_flight_path_delta_rad = max_flight_path_delta_rad
        self.max_speed_delta_mps = max_speed_delta_mps

        self._last_action = np.zeros(3, dtype=np.float32)
        self._has_last_action = False

    @property
    def own(self) -> AircraftState:
        return self.world.target if self._red else self.world.own

    @property
    def target(self) -> AircraftState:
        return self.world.own if self._red else self.world.target

    def concepts(self) -> TacticalConcepts:
        return self.world.concepts(reverse=self._red)

    def reset_station(self, seed: int | None) -> None:
        self._reset_visual_sensor(seed)
        self._last_action = np.zeros(3, dtype=np.float32)
        self._has_last_action = False

    def flight_target(self, action_array: NDArray) -> FlightTarget:
        own = self.own
        return FlightTarget(
            heading_rad=wrap_angle(
                own.heading_rad + action_array[0] * self.max_heading_delta_rad
            ),
            altitude_m=clamp(
                own.altitude_m,
                self.scenario.tactical.min_safe_altitude_m + 150.0,
                15000.0,
            ),
            speed_mps=clamp(
                own.speed_mps + action_array[2] * self.max_speed_delta_mps,
                100.0,
                380.0,
            ),
            flight_path_angle_rad=clamp(
                own.pitch_rad + action_array[1] * self.max_flight_path_delta_rad,
                -0.7,
                0.7,
            ),
        )

    def perceived_pair(self) -> tuple[TacticalConcepts | None, AircraftState | None]:
        """Read both estimates from the same sample without resampling the sensor."""
        if self.observation_mode != "sensor":
            return self.concepts(), self.target
        self._sensor_observation()
        return self._perceived_concepts, self._perceived_target

    def _reset_visual_sensor(self, seed: int | None) -> None:
        self.visual_sensor.reset()
        if seed is not None:
            sensor_seed = int(seed) ^ 0x51A7
        elif hasattr(self, "np_random"):
            sensor_seed = int(self.np_random.integers(0, 2**32 - 1))
        else:
            sensor_seed = 0
        self.sensor_rng = np.random.default_rng(sensor_seed)
        self._update_visual_sensor()

    def _update_visual_sensor(self) -> None:
        self._visual_perception = self.visual_sensor.update(
            observer=self.own,
            target=self.target,
            time_s=self.world.time_s,
            geometric_visibility=target_in_forward_visual_cone(
                self.own,
                self.target,
                self.sensor_config,
            ),
            rng=self.sensor_rng,
        )
        if not self._visual_perception.detected:
            self._perceived_target = None
            self._perceived_concepts = None

    def perceived_concepts(self) -> TacticalConcepts | None:
        """Latest concepts derived only from the estimated visual track."""
        if self.observation_mode != "sensor":
            return self.concepts()
        self._sensor_observation()
        return self._perceived_concepts

    def perceived_target(self) -> AircraftState | None:
        if self.observation_mode != "sensor":
            return self.target.copy()
        self._sensor_observation()
        return (
            self._perceived_target.copy()
            if self._perceived_target is not None
            else None
        )

    def _sensor_observation(self) -> NDArray[np.float32]:
        own = self.own
        perception = self._visual_perception
        external_rwr = bool(self.scenario.external_rwr_warning)
        if (
            perception is not None
            and perception.detected
            and perception.track_position_ned_m is not None
            and perception.track_velocity_ned_mps is not None
        ):
            estimated_position = np.asarray(
                perception.track_position_ned_m,
                dtype=float,
            )
            estimated_velocity = np.asarray(
                perception.track_velocity_ned_mps,
                dtype=float,
            )
            estimated_speed = vector_norm(estimated_velocity)
            if estimated_speed > 1e-6:
                estimated_yaw = math.atan2(
                    float(estimated_velocity[1]),
                    float(estimated_velocity[0]),
                )
                estimated_pitch = math.asin(
                    clamp(
                        -float(estimated_velocity[2]) / estimated_speed,
                        -1.0,
                        1.0,
                    )
                )
            else:
                estimated_yaw = own.yaw_rad
                estimated_pitch = 0.0
            estimated_target = AircraftState(
                entity_id=self.target.entity_id,
                team=self.target.team,
                position_ned_m=estimated_position,
                velocity_ned_mps=estimated_velocity,
                yaw_rad=estimated_yaw,
                pitch_rad=estimated_pitch,
                alive=True,
            )
            estimated_range_km = float(perception.range_km or 0.0)
            sensor_picture = SensorPicture(
                target_detected=True,
                radar_lock=False,
                rwr_warning=external_rwr,
                missile_inbound=bool(self.scenario.external_missile_inbound),
            )
            concepts = extract_concepts(
                own,
                estimated_target,
                self.scenario.tactical,
                sensor_picture,
                engagement_active=self.world.engagement_active,
            )
            self._perceived_target = estimated_target
            self._perceived_concepts = concepts
            observation = build_agent_observation(
                own,
                estimated_target,
                concepts,
                self._last_action,
            )
            # A visual track cannot provide a pulse-Doppler BVR envelope flag.
            values = observation.copy()
            name_to_index = {
                name: index for index, name in enumerate(OBSERVATION_NAMES)
            }
            values[name_to_index["visual_contact"]] = float(
                estimated_range_km
                <= self.scenario.tactical.visual_range_km
            )
            values[name_to_index["within_bvr_envelope"]] = 0.0
            return values

        self._perceived_target = None
        self._perceived_concepts = None
        values_by_name = {
            "roll_norm": own.roll_rad / np.pi,
            "pitch_norm": own.pitch_rad / (np.pi / 2.0),
            "load_factor_norm": own.load_factor / 9.0,
            "yaw_sin": math.sin(own.yaw_rad),
            "yaw_cos": math.cos(own.yaw_rad),
            "altitude_norm": own.altitude_m / 15000.0,
            "speed_norm": own.speed_mps / 350.0,
            "fuel_fraction": own.fuel_fraction,
            "ammo_fraction": own.ammo_fraction,
            "rwr_warning": float(external_rwr),
            "engagement_active": float(self.world.engagement_active),
            "previous_heading_action": float(self._last_action[0]),
            "previous_flight_path_action": float(self._last_action[1]),
            "previous_speed_action": float(self._last_action[2]),
        }
        return np.asarray(
            [
                float(values_by_name.get(name, 0.0))
                for name in OBSERVATION_NAMES
            ],
            dtype=np.float32,
        )

    def _observation(self, concepts: Any) -> NDArray[np.float32]:
        if self.observation_mode == "sensor":
            return self._sensor_observation()
        return build_agent_observation(
            self.own,
            self.target,
            concepts,
            self._last_action,
        )


class AirCombatEnv(AircraftStation, gym.Env):
    """1v1 environment whose action is a physical flight-target increment.

    Action: [heading_delta, flight_path_delta, speed_delta] in [-1, 1].
    The normalized action is converted into an interpretable `FlightTarget`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: Scenario | None = None,
        *,
        backend: str = "kinematic",
        target_backend: str | None = None,
        randomize: bool = False,
        max_heading_delta_rad: float = DEFAULT_MAX_HEADING_DELTA_RAD,
        max_flight_path_delta_rad: float = DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
        max_speed_delta_mps: float = DEFAULT_MAX_SPEED_DELTA_MPS,
        observation_mode: str = "privileged",
        sensor_config: SensorConfig | None = None,
    ) -> None:
        self.backend = backend
        self.target_backend = target_backend or backend
        self.randomize = randomize
        self._base_scenario = scenario or SCENARIOS["wvr"]
        self.scenario = self._base_scenario
        self.world = AirCombatWorld(
            self.scenario,
            own_backend=backend,
            target_backend=self.target_backend,
        )
        super().__init__(
            self.world,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
            max_heading_delta_rad=max_heading_delta_rad,
            max_flight_path_delta_rad=max_flight_path_delta_rad,
            max_speed_delta_mps=max_speed_delta_mps,
        )
        self.opponent = ReactiveTargetPolicy()
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(OBSERVATION_NAMES),),
            dtype=np.float32,
        )
        self._last_termination_reason: str | None = None
        self.action_smoothness_coef = 0.02

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if self.randomize:
            self.scenario = sample_wvr_scenario(
                self._base_scenario, self.np_random,
                rotate_180=bool(options and options.get("rotate_180")),
            )
            self.world = AirCombatWorld(
                self.scenario,
                own_backend=self.backend,
                target_backend=self.target_backend,
            )
        self.world.reset(seed=seed)
        self.opponent.reset()
        self.reset_station(seed)
        self._last_termination_reason = None
        concepts = self.world.concepts()
        info = {
            "concepts": concepts.to_dict(),
            "backend": self.world.own_fidelity,
            "time_s": self.world.time_s,
            "observation_names": OBSERVATION_NAMES,
            "observation_mode": self.observation_mode,
            "policy_observation_uses_ground_truth_target": (
                self.observation_mode == "privileged"
            ),
        }
        return self._observation(concepts), info

    def reset_from_state(
        self,
        own: Any,
        target: Any,
        *,
        seed: int | None = None,
        max_time_s: float = 90.0,
        require_merge: bool = True,
        reactive_target: bool = True,
        objective: str = "wvr_guns",
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Reset the WVR gun environment from externally supplied aircraft.

        This is the hand-off API used by the BVR→WVR manager. It preserves the
        exact aircraft kinematics, fuel, ammunition, health and remaining
        stores instead of generating a fresh head-on scenario. The original
        ``reset()`` path is unchanged.
        """
        super().reset(seed=seed)
        own_state = own.copy()
        target_state = target.copy()
        self.scenario = replace(
            self._base_scenario,
            name="wvr_handoff",
            own=own_state,
            target=target_state,
            mission=MissionContext(
                task="wvr_dogfight",
                cruise_heading_rad=own_state.yaw_rad,
                cruise_altitude_m=own_state.altitude_m,
                cruise_speed_mps=own_state.speed_mps,
                base_heading_rad=own_state.yaw_rad,
            ),
            target_behavior=TargetBehavior(),
            max_time_s=float(max_time_s),
            objective=objective,
            require_merge=bool(require_merge),
            reactive_target=bool(reactive_target),
        )
        self.world = AirCombatWorld(
            self.scenario,
            own_backend=self.backend,
            target_backend=self.target_backend,
        )
        self.world.reset(seed=seed)
        self.opponent.reset()
        self.reset_station(seed)
        self._last_termination_reason = None
        concepts = self.world.concepts()
        relative = target_state.position_ned_m - own_state.position_ned_m
        range_m = max(float(np.linalg.norm(relative)), 1e-6)
        los = relative / range_m
        closure = -float(
            np.dot(
                target_state.velocity_ned_mps - own_state.velocity_ned_mps,
                los,
            )
        )
        info = {
            "concepts": concepts.to_dict(),
            "backend": self.world.own_fidelity,
            "time_s": self.world.time_s,
            "observation_names": OBSERVATION_NAMES,
            "observation_mode": self.observation_mode,
            "policy_observation_uses_ground_truth_target": (
                self.observation_mode == "privileged"
            ),
            "state_source": "injected",
            "require_merge": bool(require_merge),
            "entry_range_km": range_m / 1000.0,
            "entry_closure_mps": closure,
        }
        return self._observation(concepts), info

    def step(
        self,
        action: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        action_array = np.asarray(action, dtype=float).reshape(-1)
        if action_array.shape != (3,):
            raise ValueError(f"Expected action shape (3,), got {action_array.shape}")
        action_array = np.clip(action_array, -1.0, 1.0)
        previous_action = (
            self._last_action.copy() if self._has_last_action else None
        )
        self._last_action = action_array.astype(np.float32)
        self._has_last_action = True

        target = self.flight_target(action_array)
        target_target = None
        if self.scenario.reactive_target and self.world.engagement_active:
            target_target = self.opponent.target(self.world, self.np_random)
        step_result = self.world.step(
            target,
            target_target=target_target,
            dt=self.scenario.decision_interval_s,
        )
        self._update_visual_sensor()
        concepts = step_result.concepts
        reward_terms = self.reward_components(
            step_result,
            action=action_array,
            previous_action=previous_action,
        )
        reward = sum(reward_terms.values())

        terminated = bool(step_result.terminal and step_result.termination_reason != "timeout")
        truncated = bool(step_result.terminal and step_result.termination_reason == "timeout")
        self._last_termination_reason = step_result.termination_reason
        info = {
            "concepts": concepts.to_dict(),
            "backend": self.world.own_fidelity,
            "time_s": step_result.time_s,
            "termination_reason": step_result.termination_reason,
            "reward_terms": reward_terms,
            "gun_event": step_result.gun_event,
            "observation_mode": self.observation_mode,
            "policy_observation_uses_ground_truth_target": (
                self.observation_mode == "privileged"
            ),
            "action_target": {
                "heading_rad": target.heading_rad,
                "altitude_m": target.altitude_m,
                "speed_mps": target.speed_mps,
                "flight_path_angle_rad": target.flight_path_angle_rad,
            },
        }
        return self._observation(concepts), float(reward), terminated, truncated, info

    def reward_components(
        self,
        step_result: Any,
        *,
        action: np.ndarray | None = None,
        previous_action: np.ndarray | None = None,
    ) -> dict[str, float]:
        concepts = step_result.concepts
        terms = {
            "range": 0.0,
            "nose_alignment": 0.0,
            "energy": 0.0,
            "gun_lead_alignment": 0.0,
            "gun_envelope": 0.0,
            "action_smoothness": 0.0,
            "terminal": 0.0,
        }
        if action is not None and previous_action is not None:
            terms["action_smoothness"] = -self.action_smoothness_coef * float(
                np.mean((np.asarray(action) - np.asarray(previous_action)) ** 2)
            )
        if concepts.engagement_active:
            terms["range"] = -0.05 * concepts.range_km
            terms["nose_alignment"] = -0.5 * (concepts.angle_off_deg / 180.0)
            terms["gun_lead_alignment"] = -0.4 * (
                concepts.gun_lead_error_deg / 180.0
            )
            if concepts.range_km <= self.scenario.tactical.visual_range_km:
                terms["energy"] = 0.00002 * clamp(
                    concepts.energy_advantage_m,
                    -3000.0,
                    3000.0,
                )
            if (
                self.scenario.objective == "wvr_guns"
                and step_result.gun_event is not None
                and step_result.gun_event.get("blue_fired")
            ):
                terms["gun_envelope"] = 2.0
        if step_result.terminal:
            if (
                concepts.engagement_active
                and step_result.termination_reason in {"gun_hit", "gun_envelope_reached"}
            ):
                terms["terminal"] = 100.0
            elif step_result.termination_reason == "blue_shot_down":
                terms["terminal"] = -100.0
            elif step_result.termination_reason in {
                "mutual_gun_hit",
                "mutual_gun_solution",
            }:
                terms["terminal"] = -50.0
            elif step_result.termination_reason in {"own_altitude_loss", "target_altitude_loss"}:
                terms["terminal"] = -100.0
            elif step_result.termination_reason == "timeout":
                terms["terminal"] = -50.0
        return terms
