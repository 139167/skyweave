"""Explainable BVR→WVR air-to-air manager.

The manager keeps the trained BVR and WVR specialists separate. It exposes a
fixed-width union observation (active expert block + phase one-hot), switches
control at a documented hand-off boundary, and replaces the two specialist
terminal rewards with one canonical full-game outcome reward.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .bvr import BVRRewardConfig, BVR_OBSERVATION_NAMES, BVREnv
from .geometry import G0, unit_vector, vector_norm
from .gym_env import OBSERVATION_NAMES, AirCombatEnv
from .sensors import SensorConfig

A2A_OBSERVATION_NAMES: tuple[str, ...] = (
    *(f"bvr__{name}" for name in BVR_OBSERVATION_NAMES),
    *(f"wvr__{name}" for name in OBSERVATION_NAMES),
    "router__phase_bvr",
    "router__phase_wvr",
)
A2A_BVR_SLICE = slice(0, len(BVR_OBSERVATION_NAMES))
A2A_WVR_SLICE = slice(
    len(BVR_OBSERVATION_NAMES),
    len(BVR_OBSERVATION_NAMES) + len(OBSERVATION_NAMES),
)


@dataclass(frozen=True)
class A2ARewardConfig:
    """Canonical full-game terminal rewards independent of resolution phase."""

    win_bonus: float = 200.0
    loss_penalty: float = -200.0
    mutual_penalty: float = -100.0
    timeout_penalty: float = -50.0


@dataclass(frozen=True)
class RouterDecision:
    selected_expert: str
    tactical_mode: str
    trigger: str
    reason: str
    range_km: float
    closure_mps: float
    active_missiles: int
    guided_incoming: int
    phase: str
    phase_time_s: float
    total_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class A2AEnv(gym.Env):
    """1v1 BVR→WVR hierarchical environment.

    Recommended action shapes:

    * BVR phase: 4-D action from ``BVREnv``;
    * WVR phase: 3-D action from ``AirCombatEnv`` (a 4-D action is also
      accepted and the fourth weapon dimension is ignored).

    For a single policy that spans both phases, use the 4-D action space and
    ``global_observation()``. The first 53 entries are the BVR expert input,
    the next 33 are the WVR expert input and the last two are a phase one-hot.
    Inactive expert blocks are zero.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        seed: int = 0,
        randomize: bool = True,
        max_bvr_time_s: float = 360.0,
        max_wvr_time_s: float = 150.0,
        wvr_require_merge_closure_mps: float = 150.0,
        reward_config: A2ARewardConfig | None = None,
        bvr_reward_config: BVRRewardConfig | None = None,
        bvr_observation_mode: str = "privileged",
        wvr_observation_mode: str | None = None,
        sensor_config: SensorConfig | None = None,
    ) -> None:
        super().__init__()
        if wvr_require_merge_closure_mps < 0.0:
            raise ValueError("wvr_require_merge_closure_mps must be non-negative.")
        self.seed_value = int(seed)
        self.randomize = bool(randomize)
        self.max_bvr_time_s = float(max_bvr_time_s)
        self.max_wvr_time_s = float(max_wvr_time_s)
        self.wvr_require_merge_closure_mps = float(
            wvr_require_merge_closure_mps
        )
        self.reward_config = reward_config or A2ARewardConfig()
        resolved_bvr_reward = bvr_reward_config or BVRRewardConfig()
        # The manager owns terminal credit; BVR cannot farm a separate
        # hand-off bonus and WVR terminal terms are removed before adding the
        # canonical full-game outcome reward.
        self.bvr_reward_config = replace(
            resolved_bvr_reward,
            wvr_transition_bonus=0.0,
        )
        self.bvr = BVREnv(
            seed=seed,
            randomize=randomize,
            max_time_s=max_bvr_time_s,
            reward_config=self.bvr_reward_config,
            observation_mode=bvr_observation_mode,
            sensor_config=sensor_config,
        )
        resolved_wvr_mode = wvr_observation_mode or bvr_observation_mode
        self.bvr_observation_mode = bvr_observation_mode
        self.wvr_observation_mode = resolved_wvr_mode
        self.wvr = AirCombatEnv(
            observation_mode=resolved_wvr_mode,
            sensor_config=sensor_config,
        )
        self.bvr_observation_names = tuple(self.bvr.observation_names)
        self.observation_names: tuple[str, ...] = (
            *(f"bvr__{name}" for name in self.bvr_observation_names),
            *(f"wvr__{name}" for name in OBSERVATION_NAMES),
            "router__phase_bvr",
            "router__phase_wvr",
        )
        self._bvr_dim = len(self.bvr_observation_names)
        self._wvr_dim = len(OBSERVATION_NAMES)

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

        self.phase = "bvr"
        self.done = False
        self.termination_reason: str | None = None
        self.final_result: str | None = None
        self.resolution_phase: str | None = None
        self.resolution_reason: str | None = None
        self._bvr_observation = np.zeros(
            len(BVR_OBSERVATION_NAMES),
            dtype=np.float32,
        )
        self._wvr_observation = np.zeros(
            len(OBSERVATION_NAMES),
            dtype=np.float32,
        )
        self._phase_offset_s = 0.0
        self._outer_step = 0
        self._phase_history: list[dict[str, Any]] = []
        self._current_decision: RouterDecision | None = None
        self._current_handoff: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Reset, observations and explicit expert accessors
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
            self.seed_value = int(seed)
        bvr_observation, bvr_info = self.bvr.reset(seed=self.seed_value)
        self.phase = "bvr"
        self.done = False
        self.termination_reason = None
        self.final_result = None
        self.resolution_phase = None
        self.resolution_reason = None
        self._bvr_observation = np.asarray(bvr_observation, dtype=np.float32)
        self._wvr_observation = np.zeros(
            len(OBSERVATION_NAMES),
            dtype=np.float32,
        )
        self._phase_offset_s = 0.0
        self._outer_step = 0
        self._phase_history = []
        self._current_handoff = None
        self._current_decision = self._bvr_router_decision(
            bvr_info,
            trigger="reset",
        )
        observation = self.global_observation()
        info = self._build_info(
            raw_info=bvr_info,
            reward_terms={},
            reward_source_phase="bvr",
            raw_termination_reason=None,
        )
        return observation, info

    def global_observation(self) -> NDArray[np.float32]:
        observation = np.zeros(len(self.observation_names), dtype=np.float32)
        if self.phase == "bvr":
            observation[: self._bvr_dim] = self._bvr_observation
            observation[-2] = 1.0
        else:
            start = self._bvr_dim
            observation[start : start + self._wvr_dim] = self._wvr_observation
            observation[-1] = 1.0
        return observation

    def active_expert_observation(self) -> NDArray[np.float32]:
        if self.phase == "bvr":
            return self._bvr_observation.copy()
        return self._wvr_observation.copy()

    def expert_observation(self, phase: str) -> NDArray[np.float32]:
        if phase == "bvr":
            return self._bvr_observation.copy()
        if phase == "wvr":
            return self._wvr_observation.copy()
        raise ValueError(f"Unknown expert phase {phase!r}.")

    # ------------------------------------------------------------------
    # Step and phase switching
    # ------------------------------------------------------------------
    def step(
        self,
        action: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called on a finished A2AEnv; call reset().")
        action_array = np.asarray(action, dtype=float).reshape(-1)
        self._outer_step += 1
        if self.phase == "bvr":
            return self._step_bvr(action_array)
        return self._step_wvr(action_array)

    def _step_bvr(
        self,
        action: NDArray[np.float64],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if action.shape != (4,):
            raise ValueError(
                f"Expected BVR action shape (4,), got {action.shape}"
            )
        (
            bvr_observation,
            _raw_reward,
            raw_terminated,
            raw_truncated,
            bvr_info,
        ) = self.bvr.step(action.astype(np.float32))
        self._bvr_observation = np.asarray(bvr_observation, dtype=np.float32)
        reward_terms = self._prefixed_terms(
            "bvr",
            bvr_info.get("reward_terms", {}),
            drop={"kill", "death", "timeout", "wvr_transition"},
        )
        raw_reason = bvr_info.get("termination_reason")

        if raw_reason == "wvr_transition":
            handoff = self._enter_wvr_handoff()
            self._current_decision = self._wvr_router_decision(
                trigger="bvr_to_wvr_handoff",
                reason=(
                    "within visual range with no unresolved missile; "
                    + (
                        "closing merge geometry, preserving WVR pre-merge"
                        if handoff["require_merge"]
                        else "non-closing geometry, activating guns immediately"
                    )
                ),
            )
            info = self._build_info(
                raw_info=bvr_info,
                reward_terms=reward_terms,
                reward_source_phase="bvr",
                raw_termination_reason=None,
            )
            return (
                self.global_observation(),
                float(sum(reward_terms.values())),
                False,
                False,
                info,
            )

        if raw_terminated or raw_truncated:
            result = self._classify_bvr_outcome(str(raw_reason))
            return self._finalize(
                result=result,
                resolution_phase="bvr",
                resolution_reason=str(raw_reason),
                raw_info=bvr_info,
                reward_terms=reward_terms,
                reward_source_phase="bvr",
            )

        self._current_decision = self._bvr_router_decision(
            bvr_info,
            trigger="bvr_continuing",
        )
        info = self._build_info(
            raw_info=bvr_info,
            reward_terms=reward_terms,
            reward_source_phase="bvr",
            raw_termination_reason=None,
        )
        return (
            self.global_observation(),
            float(sum(reward_terms.values())),
            False,
            False,
            info,
        )

    def _step_wvr(
        self,
        action: NDArray[np.float64],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if action.shape == (4,):
            wvr_action = action[:3]
        elif action.shape == (3,):
            wvr_action = action
        else:
            raise ValueError(
                f"Expected WVR action shape (3,) or (4,), got {action.shape}"
            )
        (
            wvr_observation,
            _raw_reward,
            terminated,
            truncated,
            wvr_info,
        ) = self.wvr.step(wvr_action.astype(np.float32))
        self._wvr_observation = np.asarray(wvr_observation, dtype=np.float32)
        reward_terms = self._prefixed_terms(
            "wvr",
            wvr_info.get("reward_terms", {}),
            drop={"terminal"},
        )
        raw_reason = wvr_info.get("termination_reason")
        if terminated or truncated:
            result = self._classify_wvr_outcome(str(raw_reason))
            return self._finalize(
                result=result,
                resolution_phase="wvr",
                resolution_reason=str(raw_reason),
                raw_info=wvr_info,
                reward_terms=reward_terms,
                reward_source_phase="wvr",
            )
        self._current_decision = self._wvr_router_decision(
            trigger="wvr_continuing",
            reason="visual-range gun engagement remaining under WVR expert",
        )
        info = self._build_info(
            raw_info=wvr_info,
            reward_terms=reward_terms,
            reward_source_phase="wvr",
            raw_termination_reason=None,
        )
        return (
            self.global_observation(),
            float(sum(reward_terms.values())),
            False,
            False,
            info,
        )

    def _enter_wvr_handoff(self) -> dict[str, Any]:
        own = self.bvr.agents[0].copy()
        target = self.bvr.agents[1].copy()
        relative = target.position_ned_m - own.position_ned_m
        range_m = max(vector_norm(relative), 1e-6)
        los = unit_vector(relative)
        closure = -float(
            np.dot(
                target.velocity_ned_mps - own.velocity_ned_mps,
                los,
            )
        )
        require_merge = bool(
            closure > self.wvr_require_merge_closure_mps
        )
        handoff_time = self.bvr.time_s
        (
            wvr_observation,
            wvr_info,
        ) = self.wvr.reset_from_state(
            own,
            target,
            seed=self.seed_value + 1_000_003,
            max_time_s=self.max_wvr_time_s,
            require_merge=require_merge,
            reactive_target=True,
            objective="wvr_guns",
        )
        self._wvr_observation = np.asarray(wvr_observation, dtype=np.float32)
        self._phase_offset_s = handoff_time
        self.phase = "wvr"
        handoff = {
            "from": "bvr",
            "to": "wvr",
            "trigger": "range<=visual_range_and_no_active_missiles",
            "outer_step": self._outer_step,
            "bvr_phase_time_s": handoff_time,
            "full_game_time_s": handoff_time,
            "range_km": range_m / 1000.0,
            "closure_mps": closure,
            "require_merge": require_merge,
            "wvr_engagement_active": bool(
                self.wvr.world.engagement_active
            ),
            "wvr_seed": self.seed_value + 1_000_003,
            "own_state": self._aircraft_snapshot(own),
            "target_state": self._aircraft_snapshot(target),
            "energy_advantage_m": (
                own.energy_height_m(G0) - target.energy_height_m(G0)
            ),
        }
        self._current_handoff = handoff
        self._phase_history.append(handoff)
        return handoff

    def _finalize(
        self,
        *,
        result: str,
        resolution_phase: str,
        resolution_reason: str,
        raw_info: dict[str, Any],
        reward_terms: dict[str, float],
        reward_source_phase: str,
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        self.done = True
        self.final_result = result
        self.resolution_phase = resolution_phase
        self.resolution_reason = resolution_reason
        self.termination_reason = result
        cfg = self.reward_config
        if result == "blue_win":
            reward_terms["a2a__win"] = cfg.win_bonus
            truncated = False
        elif result == "blue_loss":
            reward_terms["a2a__loss"] = cfg.loss_penalty
            truncated = False
        elif result == "mutual":
            reward_terms["a2a__mutual"] = cfg.mutual_penalty
            truncated = False
        elif result == "timeout":
            reward_terms["a2a__timeout"] = cfg.timeout_penalty
            truncated = True
        else:
            raise ValueError(f"Unknown full-game result {result!r}.")
        info = self._build_info(
            raw_info=raw_info,
            reward_terms=reward_terms,
            reward_source_phase=reward_source_phase,
            raw_termination_reason=resolution_reason,
        )
        return (
            self.global_observation(),
            float(sum(reward_terms.values())),
            not truncated,
            truncated,
            info,
        )

    # ------------------------------------------------------------------
    # Outcome, reward and router metadata
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_bvr_outcome(reason: str) -> str:
        if reason in {"blue_win", "blue_win_red_altitude_loss"}:
            return "blue_win"
        if reason in {"blue_shot_down", "blue_altitude_loss"}:
            return "blue_loss"
        if reason in {"mutual_kill", "mutual_altitude_loss"}:
            return "mutual"
        if reason == "timeout":
            return "timeout"
        raise ValueError(f"Unrecognised BVR termination reason {reason!r}.")

    @staticmethod
    def _classify_wvr_outcome(reason: str) -> str:
        if reason in {"gun_hit", "gun_envelope_reached", "target_altitude_loss"}:
            return "blue_win"
        if reason in {"blue_shot_down", "own_altitude_loss"}:
            return "blue_loss"
        if reason in {"mutual_gun_hit", "mutual_gun_solution"}:
            return "mutual"
        if reason == "timeout":
            return "timeout"
        raise ValueError(f"Unrecognised WVR termination reason {reason!r}.")

    @staticmethod
    def _prefixed_terms(
        prefix: str,
        terms: dict[str, float],
        *,
        drop: set[str],
    ) -> dict[str, float]:
        return {
            f"{prefix}__{name}": float(value)
            for name, value in terms.items()
            if name not in drop
        }

    def _bvr_router_decision(
        self,
        bvr_info: dict[str, Any],
        *,
        trigger: str,
    ) -> RouterDecision:
        sensor = bvr_info.get("sensor_picture", {})
        if self.bvr.observation_mode == "sensor":
            metrics = self.bvr._sensor_target_metrics(0)
            range_km = (
                float(metrics["range_km"])
                if metrics is not None
                else self.bvr.tactical.radar_range_km
            )
            closure = (
                float(metrics["closure_mps"]) if metrics is not None else 0.0
            )
            defensive = bool(sensor.get("missile_inbound", False))
            return RouterDecision(
                selected_expert="BVR",
                tactical_mode="DEFENSIVE" if defensive else "INTERCEPT",
                trigger=(
                    "rwr_launch_warning"
                    if defensive
                    else ("sensor_reset" if trigger == "reset" else "bvr_continuing")
                ),
                reason=(
                    "RWR launch warning; BVR expert executes estimated "
                    "beam/notch/chaff without missile range truth"
                    if defensive
                    else "radar-track estimate outside visual boundary or "
                    "unresolved missile state; maintain sensor-based BVR"
                ),
                range_km=range_km,
                closure_mps=closure,
                active_missiles=0,
                guided_incoming=0,
                phase="bvr",
                phase_time_s=self.bvr.time_s,
                total_time_s=self.bvr.time_s,
            )
        incoming = self.bvr.incoming_missiles_for(0)
        guided = sum(
            1
            for missile in incoming
            if self.bvr.missile_guidance_flags(missile.missile_id).guided
        )
        defensive = guided > 0
        range_km = float(bvr_info.get("range_km", 0.0))
        closure = self._current_bvr_closure()
        return RouterDecision(
            selected_expert="BVR",
            tactical_mode="DEFENSIVE" if defensive else "INTERCEPT",
            trigger=trigger if not defensive else "guided_missile_inbound",
            reason=(
                f"{guided} guided missile(s) inbound; BVR expert executes "
                "beam/notch/chaff and continues missile employment"
                if defensive
                else "outside visual boundary or unresolved missiles; "
                "maintain BVR intercept/missile employment"
            ),
            range_km=range_km,
            closure_mps=closure,
            active_missiles=len(incoming),
            guided_incoming=guided,
            phase="bvr",
            phase_time_s=self.bvr.time_s,
            total_time_s=self.bvr.time_s,
        )

    def _wvr_router_decision(
        self,
        *,
        trigger: str,
        reason: str,
    ) -> RouterDecision:
        concepts = self.wvr.world.concepts()
        if (
            self.wvr.observation_mode == "sensor"
            and self.wvr._visual_perception is not None
            and self.wvr._visual_perception.detected
        ):
            perceived_range_km = float(
                self.wvr._visual_perception.range_km or 0.0
            )
            perceived_closure_mps = float(
                self.wvr._visual_perception.closure_mps or 0.0
            )
        else:
            perceived_range_km = float(concepts.range_km)
            perceived_closure_mps = float(concepts.closure_mps)
        incoming = 0
        return RouterDecision(
            selected_expert="WVR",
            tactical_mode="GUNS",
            trigger=trigger,
            reason=reason,
            range_km=perceived_range_km,
            closure_mps=perceived_closure_mps,
            active_missiles=incoming,
            guided_incoming=0,
            phase="wvr",
            phase_time_s=self.wvr.world.time_s,
            total_time_s=self._phase_offset_s + self.wvr.world.time_s,
        )

    def _current_bvr_closure(self) -> float:
        if len(self.bvr.agents) != 2:
            return 0.0
        own, target = self.bvr.agents
        relative = target.position_ned_m - own.position_ned_m
        los = unit_vector(relative)
        return -float(
            np.dot(
                target.velocity_ned_mps - own.velocity_ned_mps,
                los,
            )
        )

    @staticmethod
    def _aircraft_snapshot(state: Any) -> dict[str, Any]:
        return {
            "position_ned_m": [
                float(value) for value in state.position_ned_m
            ],
            "velocity_ned_mps": [
                float(value) for value in state.velocity_ned_mps
            ],
            "yaw_rad": float(state.yaw_rad),
            "pitch_rad": float(state.pitch_rad),
            "roll_rad": float(state.roll_rad),
            "speed_mps": float(state.speed_mps),
            "altitude_m": float(state.altitude_m),
            "fuel_fraction": float(state.fuel_fraction),
            "ammo_fraction": float(state.ammo_fraction),
            "health": float(state.health),
            "missiles": int(state.missiles),
            "flares": int(state.flares),
            "load_factor": float(state.load_factor),
        }

    def _build_info(
        self,
        *,
        raw_info: dict[str, Any],
        reward_terms: dict[str, float],
        reward_source_phase: str,
        raw_termination_reason: str | None,
    ) -> dict[str, Any]:
        if self._current_decision is None:
            raise RuntimeError("Router decision was not initialized.")
        total_time_s = (
            self.bvr.time_s
            if self.phase == "bvr"
            else self._phase_offset_s + self.wvr.world.time_s
        )
        info: dict[str, Any] = {
            "observation_names": A2A_OBSERVATION_NAMES,
            "phase": self.phase,
            "active_expert": self.phase,
            "reward_source_phase": reward_source_phase,
            "router_decision": self._current_decision.to_dict(),
            "phase_history": [dict(item) for item in self._phase_history],
            "handoff": (
                dict(self._current_handoff)
                if self._current_handoff is not None
                else None
            ),
            "time_s": float(total_time_s),
            "phase_time_s": float(
                self.bvr.time_s
                if self.phase == "bvr"
                else self.wvr.world.time_s
            ),
            "step": self._outer_step,
            "reward_terms": dict(reward_terms),
            "total_reward": float(sum(reward_terms.values())),
            "active_termination_reason": raw_termination_reason,
            "final_result": self.final_result,
            "resolution_phase": self.resolution_phase,
            "resolution_reason": self.resolution_reason,
            "done": self.done,
        }
        if reward_source_phase == "bvr":
            info["bvr_step_info"] = raw_info
            info["sensor_picture"] = dict(raw_info.get("sensor_picture", {}))
            info["missile_events"] = list(raw_info.get("missile_events", []))
        else:
            info["wvr_step_info"] = raw_info
            info["concepts"] = dict(raw_info.get("concepts", {}))
            info["gun_event"] = raw_info.get("gun_event")
        return info

