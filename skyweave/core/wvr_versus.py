"""Symmetric sensor-only WVR duel used for cross-policy hard matches."""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from .decision import FlightTarget
from .geometry import unit_vector, wrap_angle
from .gym_env import AircraftStation
from .state import AircraftState
from .sensors import SensorConfig
from .simulation import SCENARIOS, AirCombatWorld, sample_wvr_scenario
from .wvr_tactics import (
    WVR_N_OPTIONS,
    WVR_OPTION_NAMES,
    WvrTacticRewardConfig,
    WvrTactics,
)


class WvrVersusEnv:
    """Two independent sensor stations sharing one AirCombatWorld."""

    def __init__(
        self,
        *,
        seed: int = 0,
        max_time_s: float = 90.0,
        observation_mode: str = "sensor",
        observation_schema: str = "v2",
        sensor_config: SensorConfig | None = None,
        curriculum_mix: bool = False,
        start_kind: str | None = None,
        reward_config: WvrTacticRewardConfig | None = None,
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
        self.world = AirCombatWorld(SCENARIOS["wvr"])
        self.blue = AircraftStation(
            self.world, observation_mode=observation_mode, sensor_config=sensor_config
        )
        self.red = AircraftStation(
            self.world, red=True, observation_mode=observation_mode, sensor_config=sensor_config
        )
        self.wt_blue = WvrTactics(
            self.blue, reward_config=reward_config, observation_schema=observation_schema
        )
        self.wt_red = WvrTactics(
            self.red, reward_config=reward_config, observation_schema=observation_schema
        )
        self.observation_schema = observation_schema
        self.observation_names = self.wt_blue.observation_names
        self.done = False
        self.termination_reason: str | None = None
        self.time_s = 0.0
        self._curriculum_rng = np.random.default_rng(self.seed + 1701)

    def reset(self, *, seed: int | None = None, rotate_180: bool = False) -> dict[str, Any]:
        if rotate_180 and (self.curriculum_mix or self.start_kind not in {None, "standard"}):
            raise ValueError("Rotation requires the standard WVR start.")
        if seed is not None:
            self.seed = int(seed)
            self._curriculum_rng = np.random.default_rng(self.seed + 1701)
        scenario = sample_wvr_scenario(
            SCENARIOS["wvr"], np.random.default_rng(self.seed), rotate_180=rotate_180
        )
        self.world = AirCombatWorld(replace(scenario, max_time_s=self.max_time_s))
        self.world.reset(seed=self.seed)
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
        return self._start_stations()

    def reset_from_state(self, own: AircraftState, target: AircraftState, *, seed: int) -> dict:
        """Carry both aircraft across the simulator boundary without sampling a new start."""
        self.seed = seed
        direction = unit_vector(target.position_ned_m - own.position_ned_m)
        closure = -float(np.dot(target.velocity_ned_mps - own.velocity_ned_mps, direction))
        scenario = replace(
            SCENARIOS["wvr"], name="wvr_handoff", own=own.copy(), target=target.copy(),
            max_time_s=self.max_time_s, require_merge=closure > 150.0,
        )
        self.world = AirCombatWorld(scenario)
        self.world.reset(seed=seed)
        return self._start_stations()

    def _start_stations(self) -> dict:
        # Both stations see the final geometry before their first sensor sample.
        for station, tactics, sensor_seed in (
            (self.blue, self.wt_blue, self.seed),
            (self.red, self.wt_red, self.seed ^ 0x71A5),
        ):
            station.world = self.world
            station.scenario = self.world.scenario
            station.reset_station(sensor_seed)
            tactics.reset_tactics()
        self.done = False
        self.termination_reason = None
        self.time_s = 0.0
        return {"time_s": 0.0}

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

    def _tactics(self, side: int) -> WvrTactics:
        if side not in (0, 1):
            raise ValueError(f"Invalid WVR side {side}")
        return self.wt_blue if side == 0 else self.wt_red

    def base_observation(self, side: int) -> np.ndarray:
        station = self._tactics(side).base
        return station._observation(station.concepts())

    def tactic_observation(
        self, side: int, previous_option: int | None = None
    ) -> np.ndarray:
        # Continuous-action callers supply their own history for this sample.
        # Reading it must not change the last option committed by tactic_step.
        return self._tactics(side)._observation(previous_option)

    def tactic_action(self, side: int, option: int) -> np.ndarray:
        return self._tactics(side)._option_to_action(option)

    def potential(self, side: int) -> float:
        return float(self._tactics(side)._potential())

    def _advance(
        self, blue_action: np.ndarray, red_action: np.ndarray, *, include_targets: bool = False,
        blue_gun_enabled: bool = True,
    ) -> dict[str, Any]:
        """Commit simultaneous controls and sample each station exactly once."""
        if self.done:
            raise RuntimeError("Cannot step a terminal WVR duel.")
        actions = [
            np.clip(np.asarray(action, dtype=np.float32).reshape(3), -1.0, 1.0)
            for action in (blue_action, red_action)
        ]
        stations = (self.blue, self.red)
        targets = [
            station.flight_target(action.astype(float)).normalized()
            for station, action in zip(stations, actions, strict=True)
        ]
        result = self.world.step(
            targets[0], target_target=targets[1], dt=self.world.scenario.decision_interval_s,
            blue_gun_enabled=blue_gun_enabled,
        )
        self.done = result.terminal
        self.termination_reason = result.termination_reason
        self.time_s = result.time_s
        for station, action in zip(stations, actions, strict=True):
            station._last_action = action
            station._has_last_action = True
            station._update_visual_sensor()
        info = {
            "time_s": self.time_s,
            "termination_reason": self.termination_reason,
            "gun_event": result.gun_event,
            "concepts_blue": result.concepts.to_dict(),
            "blue_health": float(self.blue.own.health),
            "red_health": float(self.red.own.health),
            "blue_alive": bool(self.blue.own.alive),
            "red_alive": bool(self.red.own.alive),
        }
        if include_targets:
            info["blue_flight_target"] = asdict(targets[0])
            info["red_flight_target"] = asdict(targets[1])
        return info

    def step(
        self, blue_action: np.ndarray, red_action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        info = self._advance(blue_action, red_action)
        return self.base_observation(0), self.base_observation(1), self.done, info

    def navigation_step(self, target: FlightTarget, red_option: int) -> dict:
        """Fly a blue setpoint without automatic fire. Keep both sensor histories live."""
        if not 0 <= red_option < WVR_N_OPTIONS:
            raise ValueError("Invalid red option")
        own = self.blue.own
        angle = target.flight_path_angle_rad
        if angle is None:
            angle = math.asin(np.clip((target.altitude_m - own.altitude_m)
                                      / (15 * target.speed_mps), -0.45, 0.45))
        action = np.array([
            wrap_angle(target.heading_rad - own.yaw_rad) / self.blue.max_heading_delta_rad,
            (angle - own.pitch_rad) / self.blue.max_flight_path_delta_rad,
            (target.speed_mps - own.speed_mps) / self.blue.max_speed_delta_mps,
        ])
        red = self.wt_red._canonical_option(red_option)
        info = self._advance(action, self.tactic_action(1, red), include_targets=True,
                             blue_gun_enabled=False)
        self.wt_red.finish_option(red, self.done, bool((info["gun_event"] or {}).get("red_fired")))
        self.wt_blue._perceived()
        # Navigation is outside the legacy option vocabulary. Release the hold on resume.
        self.wt_blue.option_hold_steps = self.wt_blue.reward_config.min_option_hold_steps
        info["red_option_name"] = WVR_OPTION_NAMES[red]
        return info

    def _terminal_score(self, tactics: WvrTactics, side: int) -> float:
        if not self.done:
            return 0.0
        cfg = tactics.reward_config
        reason = self.termination_reason
        if reason in {"gun_hit", "target_altitude_loss"}:
            return cfg.win_bonus if side == 0 else cfg.death_penalty
        if reason in {"blue_shot_down", "own_altitude_loss"}:
            return cfg.win_bonus if side == 1 else cfg.death_penalty
        if reason in {"mutual_gun_hit", "mutual_gun_solution"}:
            return cfg.mutual_penalty
        if reason == "timeout":
            return cfg.timeout_penalty
        return cfg.death_penalty

    def tactic_step(
        self, blue_option: int, red_option: int
    ) -> tuple[np.ndarray, np.ndarray, float, float, bool, dict[str, Any]]:
        """Resolve both requests against the same pre-step state."""
        requested = (int(blue_option), int(red_option))
        if any(not 0 <= value < WVR_N_OPTIONS for value in requested):
            raise ValueError(f"Invalid WVR options {requested}")
        stations = (self.wt_blue, self.wt_red)
        executed = [
            tactics._canonical_option(option)
            for tactics, option in zip(stations, requested, strict=True)
        ]
        actions = [
            tactics._option_to_action(option)
            for tactics, option in zip(stations, executed, strict=True)
        ]
        info = self._advance(*actions, include_targets=True)
        event = info["gun_event"] or {}
        for side, name in enumerate(("blue", "red")):
            tactics = stations[side]
            option = executed[side]
            terms = tactics.finish_option(option, self.done, bool(event.get(f"{name}_fired")))
            terms["terminal"] = self._terminal_score(tactics, side)
            info[f"{name}_option"] = option
            info[f"{name}_requested_option"] = requested[side]
            info[f"{name}_option_name"] = WVR_OPTION_NAMES[option]
            info[f"tactic_action_{name}"] = actions[side].tolist()
            info[f"{name}_reward_terms"] = terms
            info[f"{name}_reward"] = float(sum(terms.values()))
        return (
            self.tactic_observation(0), self.tactic_observation(1),
            info["blue_reward"], info["red_reward"], self.done, info,
        )
