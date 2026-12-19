"""Symmetric sensor-only WVR duel used for cross-policy hard matches."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .gym_env import AirCombatEnv
from .simulation import SCENARIOS
from .wvr_tactics import (
    OPTION_LEAD,
    WvrTacticRewardConfig,
    WvrTacticsEnv,
)


class WvrVersusEnv:
    """Two independent sensor stations sharing one AirCombatWorld."""

    def __init__(
        self,
        *,
        seed: int = 0,
        max_time_s: float = 90.0,
        observation_mode: str = "sensor",
    ) -> None:
        self.seed = int(seed)
        self.observation_mode = observation_mode
        scenario = SCENARIOS["wvr"]
        if max_time_s != scenario.max_time_s:
            from dataclasses import replace

            scenario = replace(scenario, max_time_s=float(max_time_s))
        self.blue = AirCombatEnv(
            scenario,
            randomize=True,
            observation_mode=observation_mode,
        )
        self.red = AirCombatEnv(
            scenario,
            randomize=True,
            observation_mode=observation_mode,
        )
        self.world = self.blue.world
        self.red.world = self.world
        self.wt_blue = self._make_tactic_adapter(self.blue)
        self.wt_red = self._make_tactic_adapter(self.red)
        self.done = False
        self.termination_reason: str | None = None
        self.time_s = 0.0

    @staticmethod
    def _make_tactic_adapter(base: AirCombatEnv) -> WvrTacticsEnv:
        adapter = object.__new__(WvrTacticsEnv)
        adapter.base = base
        adapter.previous_option = OPTION_LEAD
        adapter.reward_config = WvrTacticRewardConfig()
        adapter._done = False
        adapter._previous_phi = 0.0
        return adapter

    def _swap(self) -> None:
        self.world.own, self.world.target = (
            self.world.target,
            self.world.own,
        )

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        self.blue.reset(seed=self.seed)
        self.world = self.blue.world
        self.red.world = self.world
        # The red station has its own visual sensor noise sequence.
        self._swap()
        self.red._reset_visual_sensor(self.seed ^ 0x71A5)
        self._swap()
        self.done = False
        self.termination_reason = None
        self.time_s = 0.0
        self.wt_blue = self._make_tactic_adapter(self.blue)
        self.wt_red = self._make_tactic_adapter(self.red)
        return {"time_s": 0.0}

    def base_observation(self, side: int) -> np.ndarray:
        if side == 0:
            return self.blue._observation(self.world.concepts())
        self._swap()
        try:
            return self.red._observation(self.world.concepts())
        finally:
            self._swap()

    def tactic_observation(self, side: int, previous_option: int) -> np.ndarray:
        adapter = self.wt_blue if side == 0 else self.wt_red
        adapter.previous_option = int(previous_option)
        if side == 0:
            return adapter._observation()
        self._swap()
        try:
            return adapter._observation()
        finally:
            self._swap()

    def tactic_action(self, side: int, option: int) -> np.ndarray:
        adapter = self.wt_blue if side == 0 else self.wt_red
        if side == 0:
            return adapter._option_to_action(option)
        self._swap()
        try:
            return adapter._option_to_action(option)
        finally:
            self._swap()

    def potential(self, side: int) -> float:
        adapter = self.wt_blue if side == 0 else self.wt_red
        if side == 0:
            return float(adapter._potential())
        self._swap()
        try:
            return float(adapter._potential())
        finally:
            self._swap()

    @staticmethod
    def _action_to_target(
        own: Any,
        action: np.ndarray,
        env: AirCombatEnv,
    ) -> Any:
        from .decision import FlightTarget
        from .geometry import clamp, wrap_angle

        action = np.clip(np.asarray(action, dtype=float).reshape(3), -1.0, 1.0)
        return FlightTarget(
            heading_rad=wrap_angle(
                own.heading_rad + action[0] * env.max_heading_delta_rad
            ),
            altitude_m=clamp(
                own.altitude_m,
                env.scenario.tactical.min_safe_altitude_m + 150.0,
                15_000.0,
            ),
            speed_mps=clamp(
                own.speed_mps + action[2] * env.max_speed_delta_mps,
                100.0,
                380.0,
            ),
            flight_path_angle_rad=clamp(
                own.pitch_rad + action[1] * env.max_flight_path_delta_rad,
                -0.7,
                0.7,
            ),
        ).normalized()

    def step(
        self,
        blue_action: np.ndarray,
        red_action: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        blue_action = np.clip(
            np.asarray(blue_action, dtype=np.float32).reshape(3),
            -1.0,
            1.0,
        )
        red_action = np.clip(
            np.asarray(red_action, dtype=np.float32).reshape(3),
            -1.0,
            1.0,
        )
        blue_target = self._action_to_target(
            self.world.own,
            blue_action,
            self.blue,
        )
        red_target = self._action_to_target(
            self.world.target,
            red_action,
            self.red,
        )
        self.blue._last_action = blue_action.astype(np.float32)
        self.blue._has_last_action = True
        self.red._last_action = red_action.astype(np.float32)
        self.red._has_last_action = True
        result = self.world.step(
            blue_target,
            target_target=red_target,
            dt=self.world.scenario.decision_interval_s,
        )
        self.blue._update_visual_sensor()
        self._swap()
        self.red._update_visual_sensor()
        self._swap()
        self.done = bool(result.terminal)
        self.termination_reason = result.termination_reason
        self.time_s = float(result.time_s)
        info = {
            "time_s": self.time_s,
            "termination_reason": self.termination_reason,
            "gun_event": result.gun_event,
            "concepts_blue": result.concepts.to_dict(),
            "blue_health": float(self.world.own.health),
            "red_health": float(self.world.target.health),
            "blue_alive": bool(self.world.own.alive),
            "red_alive": bool(self.world.target.alive),
        }
        return (
            self.base_observation(0),
            self.base_observation(1),
            self.done,
            info,
        )
