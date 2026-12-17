"""Gymnasium wrapper for the first 1v1 vertical slice."""

from __future__ import annotations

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

from .decision import FlightTarget
from .geometry import clamp, wrap_angle
from .simulation import SCENARIOS, AirCombatWorld, Scenario

OBSERVATION_NAMES: tuple[str, ...] = (
    "roll_norm",
    "pitch_norm",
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
    "closure_norm",
    "angle_off_norm",
    "target_aspect_norm",
    "energy_advantage_norm",
    "target_detected",
    "visual_contact",
    "rwr_warning",
    "missile_inbound",
    "within_bvr_envelope",
    "within_gun_envelope",
)


class AirCombatEnv(gym.Env):
    """1v1 environment whose action is a physical flight-target increment.

    Action: [heading_delta, altitude_delta, speed_delta] in [-1, 1].
    The normalized action is converted into an interpretable `FlightTarget`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: Scenario | None = None,
        *,
        backend: str = "kinematic",
        max_heading_delta_rad: float = 0.35,
        max_altitude_delta_m: float = 500.0,
        max_speed_delta_mps: float = 40.0,
    ) -> None:
        super().__init__()
        self.scenario = scenario or SCENARIOS["wvr"]
        self.world = AirCombatWorld(
            self.scenario,
            own_backend=backend,
            target_backend="kinematic",
        )
        self.max_heading_delta_rad = max_heading_delta_rad
        self.max_altitude_delta_m = max_altitude_delta_m
        self.max_speed_delta_mps = max_speed_delta_mps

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

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        del options
        super().reset(seed=seed)
        self.world.reset()
        self._last_termination_reason = None
        concepts = self.world.concepts()
        info = {
            "concepts": concepts.to_dict(),
            "backend": self.world.own_fidelity,
            "time_s": self.world.time_s,
            "observation_names": OBSERVATION_NAMES,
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

        own = self.world.own
        target = FlightTarget(
            heading_rad=wrap_angle(own.heading_rad + action_array[0] * self.max_heading_delta_rad),
            altitude_m=clamp(
                own.altitude_m + action_array[1] * self.max_altitude_delta_m,
                self.scenario.tactical.min_safe_altitude_m + 150.0,
                15000.0,
            ),
            speed_mps=clamp(
                own.speed_mps + action_array[2] * self.max_speed_delta_mps,
                100.0,
                380.0,
            ),
        )
        step_result = self.world.step(
            target,
            dt=self.scenario.decision_interval_s,
        )
        concepts = step_result.concepts
        reward = self._reward(step_result)

        terminated = bool(step_result.terminal and step_result.termination_reason != "timeout")
        truncated = bool(step_result.terminal and step_result.termination_reason == "timeout")
        self._last_termination_reason = step_result.termination_reason
        info = {
            "concepts": concepts.to_dict(),
            "backend": self.world.own_fidelity,
            "time_s": step_result.time_s,
            "termination_reason": step_result.termination_reason,
            "action_target": {
                "heading_rad": target.heading_rad,
                "altitude_m": target.altitude_m,
                "speed_mps": target.speed_mps,
            },
        }
        return self._observation(concepts), float(reward), terminated, truncated, info

    def _reward(self, step_result: Any) -> float:
        concepts = step_result.concepts
        reward = -0.02 * concepts.range_km - 0.1 * (concepts.angle_off_deg / 180.0)
        reward += 0.0002 * clamp(concepts.energy_advantage_m, -5000.0, 5000.0)
        if self.scenario.objective == "wvr_guns" and concepts.within_gun_envelope:
            reward += 5.0
        if step_result.terminal:
            if step_result.termination_reason == "gun_envelope_reached":
                reward += 100.0
            elif step_result.termination_reason in {"own_altitude_loss", "target_altitude_loss"}:
                reward -= 100.0
            elif step_result.termination_reason == "timeout":
                reward -= 5.0
        return reward

    def _observation(self, concepts: Any) -> NDArray[np.float32]:
        own = self.world.own
        target = self.world.target
        relative = target.position_ned_m - own.position_ned_m
        values = [
            own.roll_rad / np.pi,
            own.pitch_rad / (np.pi / 2.0),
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
            concepts.closure_mps / 500.0,
            concepts.angle_off_deg / 180.0,
            concepts.target_aspect_deg / 180.0,
            concepts.energy_advantage_m / 10000.0,
            float(concepts.target_detected),
            float(concepts.visual_contact),
            float(concepts.rwr_warning),
            float(concepts.missile_inbound),
            float(concepts.within_bvr_envelope),
            float(concepts.within_gun_envelope),
        ]
        return np.asarray(values, dtype=np.float32)

