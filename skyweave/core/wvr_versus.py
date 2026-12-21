"""Symmetric sensor-only WVR duel used for cross-policy hard matches."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import numpy as np

from .gym_env import AirCombatEnv
from .simulation import SCENARIOS
from .state import AircraftState
from .wvr_tactics import (
    OPTION_LEAD,
    OPTION_PURE,
    OPTION_SEARCH,
    WVR_OPTION_NAMES,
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
        curriculum_mix: bool = False,
        start_kind: str | None = None,
    ) -> None:
        self.seed = int(seed)
        self.max_time_s = float(max_time_s)
        self.observation_mode = observation_mode
        valid_kinds = {
            None,
            "standard",
            "merge",
            "defensive",
            "offensive",
            "low_energy",
            "cross_angle",
            "high_low",
        }
        if start_kind not in valid_kinds:
            raise ValueError(f"Unknown WVR versus start kind {start_kind!r}")
        self.curriculum_mix = bool(curriculum_mix)
        self.start_kind = start_kind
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
        self._curriculum_rng = np.random.default_rng(self.seed + 1701)

    @staticmethod
    def _make_tactic_adapter(base: AirCombatEnv) -> WvrTacticsEnv:
        adapter = object.__new__(WvrTacticsEnv)
        adapter.base = base
        adapter.reward_config = WvrTacticRewardConfig()
        WvrTacticsEnv._init_tactical_state(adapter)
        return adapter

    def _swap(self) -> None:
        self.world.own, self.world.target = (
            self.world.target,
            self.world.own,
        )

    def reset(self, *, seed: int | None = None, rotate_180: bool = False) -> dict[str, Any]:
        if rotate_180 and (self.curriculum_mix or self.start_kind not in {None, "standard"}):
            raise ValueError("Rotation requires the standard WVR start.")
        if seed is not None:
            self.seed = int(seed)
            self._curriculum_rng = np.random.default_rng(self.seed + 1701)
        self.blue.reset(seed=self.seed, options={"rotate_180": rotate_180})
        if self.blue.scenario.max_time_s != self.max_time_s:
            from dataclasses import replace

            self.blue.scenario = replace(
                self.blue.scenario,
                max_time_s=self.max_time_s,
            )
            self.blue.world.scenario = self.blue.scenario
        self.world = self.blue.world
        self.red.scenario = self.blue.scenario
        self.red.world = self.world
        selected_kind = self.start_kind
        if selected_kind is None and self.curriculum_mix:
            selected_kind = str(
                self._curriculum_rng.choice(
                    [
                        "standard",
                        "merge",
                        "defensive",
                        "offensive",
                        "low_energy",
                        "cross_angle",
                        "high_low",
                    ]
                )
            )
        if selected_kind not in {None, "standard"}:
            self._apply_start_kind(selected_kind)
            # Discard the initial track from the replaced geometry. Standard
            # starts already have exactly one sample from blue.reset().
            self.blue._reset_visual_sensor(self.seed)
        # Red shares the world and therefore never calls AirCombatEnv.reset().
        self.red._last_action = np.zeros(3, dtype=np.float32)
        self.red._has_last_action = False
        self._swap()
        try:
            self.red._reset_visual_sensor(self.seed ^ 0x71A5)
        finally:
            self._swap()
        self.done = False
        self.termination_reason = None
        self.time_s = 0.0
        self.wt_blue = self._make_tactic_adapter(self.blue)
        self.wt_red = self._make_tactic_adapter(self.red)
        self._prime_tactical_adapters()
        return {"time_s": 0.0}

    def _side_call(self, side: int, fn: Any) -> Any:
        if side == 0:
            return fn(self.wt_blue)
        self._swap()
        try:
            return fn(self.wt_red)
        finally:
            self._swap()

    def _prime_tactical_adapters(self) -> None:
        for side in (0, 1):
            def prime(adapter: WvrTacticsEnv) -> None:
                adapter._init_tactical_state()
                adapter._observation()
                if not adapter.contact:
                    adapter.previous_option = OPTION_SEARCH
                elif not adapter.engagement_active:
                    adapter.previous_option = OPTION_PURE
                else:
                    adapter.previous_option = OPTION_LEAD
                adapter.option_hold_steps = 0
                adapter._previous_phi = float(adapter._potential())

            self._side_call(side, prime)

    def _apply_start_kind(self, kind: str) -> None:
        own = self.world.own.copy()
        target = self.world.target.copy()
        altitude = 6500.0
        if kind == "merge":
            own_pos = np.array([-700.0, 0.0, -altitude])
            target_pos = np.array([700.0, 0.0, -altitude])
            own_vel = np.array([255.0, 0.0, 0.0])
            target_vel = np.array([-255.0, 0.0, 0.0])
            own_yaw, target_yaw = 0.0, math.pi
        elif kind == "defensive":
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
        elif kind == "low_energy":
            own_pos = np.array([-1400.0, 180.0, -altitude])
            target_pos = np.array([-250.0, -120.0, -altitude])
            own_vel = np.array([165.0, 15.0, 0.0])
            target_vel = np.array([250.0, -25.0, 0.0])
            own_yaw = math.atan2(own_vel[1], own_vel[0])
            target_yaw = math.atan2(target_vel[1], target_vel[0])
        elif kind == "cross_angle":
            own_pos = np.array([-1100.0, -500.0, -altitude])
            target_pos = np.array([900.0, 550.0, -altitude])
            own_vel = np.array([255.0, 25.0, 0.0])
            target_vel = np.array([-235.0, -55.0, 0.0])
            own_yaw = math.atan2(own_vel[1], own_vel[0])
            target_yaw = math.atan2(target_vel[1], target_vel[0])
        else:  # high_low
            own_pos = np.array([-1000.0, 0.0, -7800.0])
            target_pos = np.array([1000.0, 120.0, -4300.0])
            own_vel = np.array([255.0, 0.0, 0.0])
            target_vel = np.array([-250.0, -10.0, 0.0])
            own_yaw, target_yaw = 0.0, math.pi
        own.position_ned_m = own_pos
        own.velocity_ned_mps = own_vel
        own.yaw_rad = own_yaw
        own.pitch_rad = 0.0
        own.alive = True
        own.health = 1.0
        target.position_ned_m = target_pos
        target.velocity_ned_mps = target_vel
        target.yaw_rad = target_yaw
        target.pitch_rad = 0.0
        target.alive = True
        target.health = 1.0
        self.world.own = own
        self.world.target = target
        self.world.engagement_active = True
        self.world.merge_time_s = 0.0
        self.world.time_s = 0.0
        self.world.done = False
        self.world.termination_reason = None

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

    def tactic_step(
        self,
        blue_option: int,
        red_option: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        float,
        float,
        bool,
        dict[str, Any],
    ]:
        """Advance both sensor-only tactical option policies symmetrically."""
        blue_requested = int(blue_option)
        red_requested = int(red_option)
        blue_opt = int(
            self._side_call(
                0,
                lambda adapter: adapter._canonical_option(blue_requested),
            )
        )
        red_opt = int(
            self._side_call(
                1,
                lambda adapter: adapter._canonical_option(red_requested),
            )
        )
        blue_action = np.clip(
            self._side_call(
                0,
                lambda adapter: adapter._option_to_action(blue_opt),
            ),
            -1.0,
            1.0,
        ).astype(np.float32)
        red_action = np.clip(
            self._side_call(
                1,
                lambda adapter: adapter._option_to_action(red_opt),
            ),
            -1.0,
            1.0,
        ).astype(np.float32)
        blue_prev_option = int(self.wt_blue.previous_option)
        red_prev_option = int(self.wt_red.previous_option)
        blue_pre_phi = float(self.wt_blue._previous_phi)
        red_pre_phi = float(self.wt_red._previous_phi)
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
        self.blue._last_action = blue_action
        self.blue._has_last_action = True
        self.red._last_action = red_action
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
        info: dict[str, Any] = {
            "time_s": self.time_s,
            "termination_reason": self.termination_reason,
            "gun_event": result.gun_event,
            "concepts_blue": result.concepts.to_dict(),
            "blue_health": float(self.world.own.health),
            "red_health": float(self.world.target.health),
            "blue_alive": bool(self.world.own.alive),
            "red_alive": bool(self.world.target.alive),
            "blue_option": blue_opt,
            "red_option": red_opt,
            "blue_requested_option": blue_requested,
            "red_requested_option": red_requested,
            "blue_option_name": WVR_OPTION_NAMES[blue_opt],
            "red_option_name": WVR_OPTION_NAMES[red_opt],
            "blue_flight_target": asdict(blue_target),
            "red_flight_target": asdict(red_target),
            "tactic_action_blue": blue_action.tolist(),
            "tactic_action_red": red_action.tolist(),
        }
        blue_concepts = self._side_call(
            0,
            lambda adapter: adapter._perceived()[0],
        )
        red_concepts = self._side_call(
            1,
            lambda adapter: adapter._perceived()[0],
        )
        blue_post_phi = (
            0.0
            if self.done
            else self._side_call(0, lambda adapter: adapter._potential())
        )
        red_post_phi = (
            0.0
            if self.done
            else self._side_call(1, lambda adapter: adapter._potential())
        )
        blue_reacquired = (
            self.wt_blue._reacquired_at_time_s == float(self.world.time_s)
        )
        red_reacquired = (
            self.wt_red._reacquired_at_time_s == float(self.world.time_s)
        )
        reason = str(self.termination_reason)
        if not self.done:
            blue_terminal = red_terminal = 0.0
        elif reason in {"gun_hit", "target_altitude_loss"}:
            blue_terminal = self.wt_blue.reward_config.win_bonus
            red_terminal = self.wt_red.reward_config.death_penalty
        elif reason in {"blue_shot_down", "own_altitude_loss"}:
            blue_terminal = self.wt_blue.reward_config.death_penalty
            red_terminal = self.wt_red.reward_config.win_bonus
        elif reason in {"mutual_gun_hit", "mutual_gun_solution"}:
            blue_terminal = self.wt_blue.reward_config.mutual_penalty
            red_terminal = self.wt_red.reward_config.mutual_penalty
        elif reason == "timeout":
            blue_terminal = self.wt_blue.reward_config.timeout_penalty
            red_terminal = self.wt_red.reward_config.timeout_penalty
        else:
            blue_terminal = self.wt_blue.reward_config.death_penalty
            red_terminal = self.wt_red.reward_config.death_penalty
        gun_event = result.gun_event or {}
        blue_fired = bool(gun_event.get("blue_fired"))
        red_fired = bool(gun_event.get("red_fired"))

        def build_reward(
            adapter: WvrTacticsEnv,
            option: int,
            previous_option: int,
            pre_phi: float,
            post_phi: float,
            concepts: Any | None,
            fired: bool,
            reacquired: bool,
            terminal: float,
        ) -> tuple[float, dict[str, float]]:
            cfg = adapter.reward_config
            terms = {
                "potential_shaping": cfg.potential_coef
                * (cfg.gamma * (0.0 if self.done else post_phi) - pre_phi),
                "option_switch": (
                    cfg.option_switch_penalty
                    if option != previous_option
                    else 0.0
                ),
                "burst": cfg.burst_penalty if fired else 0.0,
                "gun_solution": 0.0,
                "reacquire": 0.0,
                "terminal": float(terminal),
            }
            if not self.done:
                if (
                    adapter.contact
                    and adapter.engagement_active
                    and concepts is not None
                    and concepts.gun_solution_ready
                ):
                    terms["gun_solution"] = cfg.gun_solution_bonus_per_step
                if reacquired:
                    terms["reacquire"] = cfg.reacquisition_bonus
            adapter._previous_phi = (
                0.0 if self.done else float(post_phi)
            )
            if option == previous_option:
                adapter.option_hold_steps += 1
            else:
                adapter.option_hold_steps = 0
            adapter.previous_option = int(option)
            return float(sum(terms.values())), terms

        blue_reward, blue_terms = build_reward(
            self.wt_blue,
            blue_opt,
            blue_prev_option,
            blue_pre_phi,
            float(blue_post_phi),
            blue_concepts,
            blue_fired,
            blue_reacquired,
            blue_terminal,
        )
        red_reward, red_terms = build_reward(
            self.wt_red,
            red_opt,
            red_prev_option,
            red_pre_phi,
            float(red_post_phi),
            red_concepts,
            red_fired,
            red_reacquired,
            red_terminal,
        )
        blue_observation = self._side_call(0, lambda adapter: adapter._observation())
        red_observation = self._side_call(1, lambda adapter: adapter._observation())
        info.update(
            {
                "blue_reward": blue_reward,
                "red_reward": red_reward,
                "blue_reward_terms": blue_terms,
                "red_reward_terms": red_terms,
            }
        )
        return (
            np.asarray(blue_observation, dtype=np.float32),
            np.asarray(red_observation, dtype=np.float32),
            blue_reward,
            red_reward,
            self.done,
            info,
        )
