"""Continuous sensor-only WVR BFM training against a non-mirror ACE teacher."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from gymnasium import spaces

from ..core.wvr_bfm import (
    CONTINUOUS_OBSERVATION_SCHEMAS,
    LOCAL_OBSERVATION_NAMES,
    LOCAL_OBSERVATION_NAMES_V2,
    continuous_observation,
)
from ..core.geometry import bearing_to_points, clamp, gun_lead_solution, wrap_angle
from ..core.wvr_tactics import (
    OPTION_HIGH_YOYO,
    OPTION_LEAD,
    OPTION_PURE,
    WvrTacticRewardConfig,
    wvr_ace_option_for_versus,
)
from ..core.wvr_versus import WvrVersusEnv
from .policy import (
    ActorCritic,
    load_policy_checkpoint,
    save_policy_checkpoint,
    transfer_policy_checkpoint,
)
from .ppo import (
    PPOConfig,
    _behavior_clone_actor,
    _collect_rollout,
    _ppo_update,
    set_global_seed,
)

MIXED_OPPONENT_STYLES: tuple[str, ...] = ("ace", "ace", "pure", "lead", "yoyo")


def apply_bfm_energy_guard(
    action: np.ndarray,
    observation: np.ndarray,
    observation_names: Sequence[str],
    *,
    stall_guard_speed_mps: float = 185.0,
    stall_heading_scale: float = 0.4,
    altitude_guard_m: float = 2200.0,
) -> np.ndarray:
    """Protect the continuous BFM pilot from induced-drag stall and terrain loss."""
    if not 0.0 < stall_heading_scale <= 1.0:
        raise ValueError("stall_heading_scale must lie in (0, 1]")
    result = np.asarray(action, dtype=np.float32).reshape(3).copy()
    names = tuple(observation_names)
    speed_mps = float(observation[names.index("speed_norm")]) * 350.0
    altitude_m = float(observation[names.index("altitude_norm")]) * 15_000.0
    if altitude_m < altitude_guard_m and result[1] < 0.25:
        result[1] = 1.0
    if speed_mps < stall_guard_speed_mps and result[1] > -0.7:
        result[0] *= stall_heading_scale
    return result


def lead_offset_expert_action(
    env: WvrVersusEnv,
    side: int,
    *,
    lead_offset_deg: float = 15.0,
    speed_mps: float = 120.0,
    fpa_gain: float = 1.0,
) -> np.ndarray:
    """Scripted continuous BFM teacher with an offset lead pursuit.

    Pure lead pursuit in this kinematic envelope tends to alternate between
    maximum-rate turns and overshoot.  Aiming a few degrees to the turn side
    of the firing solution until the solution becomes valid keeps angular
    velocity loaded through the pass.  The firing solution itself always wins
    once it is actually available; the offset only shapes the approach.
    """
    tactics = env._tactics(side)
    concepts, target = tactics._perceived()
    station = tactics.base
    own = station.own
    if concepts is None or target is None:
        return np.asarray(
            [
                0.5,
                0.0,
                clamp((speed_mps - own.speed_mps) / station.max_speed_delta_mps, -1.0, 1.0),
            ],
            dtype=np.float32,
        )

    relative = target.position_ned_m - own.position_ned_m
    horizontal = max(math.hypot(float(relative[0]), float(relative[1])), 1.0)
    bearing = bearing_to_points(own.position_ned_m, target.position_ned_m)
    lead_heading, _, _, lead_fpa = gun_lead_solution(
        own.position_ned_m,
        own.velocity_ned_mps,
        target.position_ned_m,
        target.velocity_ned_mps,
        station.scenario.tactical.gun_muzzle_speed_mps,
    )
    if concepts.gun_solution_ready:
        desired_heading = lead_heading
        desired_fpa = lead_fpa
    elif concepts.enemy_gun_threat:
        left = wrap_angle(bearing - math.pi / 2.0)
        right = wrap_angle(bearing + math.pi / 2.0)
        desired_heading = (
            left
            if abs(wrap_angle(left - own.yaw_rad))
            <= abs(wrap_angle(right - own.yaw_rad))
            else right
        )
        desired_fpa = -0.15 if own.altitude_m > 2500.0 else 0.0
    else:
        desired_heading = wrap_angle(lead_heading + math.radians(lead_offset_deg))
        desired_fpa = lead_fpa * fpa_gain
    return np.clip(
        np.asarray(
            [
                wrap_angle(desired_heading - own.yaw_rad) / station.max_heading_delta_rad,
                (desired_fpa - own.pitch_rad) / station.max_flight_path_delta_rad,
                (speed_mps - own.speed_mps) / station.max_speed_delta_mps,
            ],
            dtype=np.float32,
        ),
        -1.0,
        1.0,
    )


class WvrBfmEnv:
    """A symmetric sensor duel where blue flies continuous controls vs ACE red."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        seed: int = 0,
        max_time_s: float = 300.0,
        soft_timeout_s: float = 90.0,
        soft_timeout_penalty: float = 5.0,
        curriculum_mix: bool = True,
        reward_config: WvrTacticRewardConfig | None = None,
        opponent_style: str = "mixed",
        reward_scale: float = 1.0,
        observation_schema: str = "continuous_local_v1",
        handoff_states: Sequence[tuple[Any, Any]] | None = None,
        training_energy_guard: bool = False,
        stall_guard_speed_mps: float = 185.0,
        stall_heading_scale: float = 0.4,
        altitude_guard_m: float = 2200.0,
    ) -> None:
        self.seed_value = int(seed)
        self._episode_seed = int(seed)
        if opponent_style not in {"ace", "pure", "lead", "yoyo", "mixed"}:
            raise ValueError(f"Unknown BFM opponent style {opponent_style!r}")
        if reward_scale <= 0.0:
            raise ValueError("Expected a positive reward scale")
        if observation_schema not in CONTINUOUS_OBSERVATION_SCHEMAS:
            raise ValueError(f"Unknown continuous BFM observation schema {observation_schema!r}")
        self.opponent_style = opponent_style
        self._episode_opponent_style = (
            "ace" if opponent_style == "mixed" else opponent_style
        )
        self._opponent_rng = np.random.default_rng(self.seed_value + 700_001)
        self._handoff_states = tuple(handoff_states or ())
        self._handoff_rng = np.random.default_rng(self.seed_value + 900_001)
        self.soft_timeout_s = float(soft_timeout_s)
        self.soft_timeout_penalty = float(soft_timeout_penalty)
        self.reward_scale = float(reward_scale)
        self.observation_schema = observation_schema
        self.observation_names = CONTINUOUS_OBSERVATION_SCHEMAS[observation_schema]
        self.training_energy_guard = bool(training_energy_guard)
        self.stall_guard_speed_mps = float(stall_guard_speed_mps)
        self.stall_heading_scale = float(stall_heading_scale)
        self.altitude_guard_m = float(altitude_guard_m)
        self._last_observation = np.zeros(len(self.observation_names), dtype=np.float32)
        if self.soft_timeout_s <= 0.0 or self.soft_timeout_penalty < 0.0:
            raise ValueError("Expected positive soft timeout and nonnegative penalty")
        self.env = WvrVersusEnv(
            seed=seed,
            max_time_s=max_time_s,
            observation_mode="sensor",
            observation_schema="v3",
            curriculum_mix=curriculum_mix,
            reward_config=reward_config,
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(len(self.observation_names),), dtype=np.float32
        )
        self._previous_phi = 0.0
        self._next_soft_timeout = self.soft_timeout_s
        self.soft_timeout_count = 0

    def _observation(self) -> np.ndarray:
        return continuous_observation(self.env, 0, schema=self.observation_schema)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._episode_seed = int(seed)
        else:
            self._episode_seed += 1
        if self.opponent_style == "mixed":
            # Commit one opponent style for the whole engagement. Switching
            # teachers every half-second creates a policy that no coherent
            # opponent would ever fly and makes credit assignment unstable.
            self._episode_opponent_style = MIXED_OPPONENT_STYLES[
                int(self._opponent_rng.integers(0, len(MIXED_OPPONENT_STYLES)))
            ]
        else:
            self._episode_opponent_style = self.opponent_style
        handoff_state = (options or {}).get("handoff_state")
        if handoff_state is None and self._handoff_states:
            handoff_state = self._handoff_states[
                int(self._handoff_rng.integers(0, len(self._handoff_states)))
            ]
        if handoff_state is None:
            self.env.reset(seed=self._episode_seed)
        else:
            own, target = handoff_state
            self.env.reset_from_state(own, target, seed=self._episode_seed)
        self._previous_phi = self.env.wt_blue._potential()
        self._next_soft_timeout = self.soft_timeout_s
        self.soft_timeout_count = 0
        observation = self._observation()
        self._last_observation = observation
        return observation, {}

    def step(self, action: np.ndarray):
        if self.env.done:
            raise RuntimeError("Reset WvrBfmEnv before stepping")
        continuous = np.clip(np.asarray(action, dtype=np.float32).reshape(3), -1.0, 1.0)
        if self.training_energy_guard:
            continuous = apply_bfm_energy_guard(
                continuous,
                self._last_observation,
                self.observation_names,
                stall_guard_speed_mps=self.stall_guard_speed_mps,
                stall_heading_scale=self.stall_heading_scale,
                altitude_guard_m=self.altitude_guard_m,
            )
        style = self._episode_opponent_style
        if style == "ace":
            requested_option = wvr_ace_option_for_versus(self.env, 1)
        elif style == "pure":
            requested_option = OPTION_PURE
        elif style == "lead":
            requested_option = OPTION_LEAD
        else:
            requested_option = OPTION_HIGH_YOYO
        opponent_option = self.env.wt_red._canonical_option(requested_option)
        opponent_action = self.env.tactic_action(1, opponent_option)
        info = self.env._advance(
            continuous,
            opponent_action,
            include_targets=True,
        )
        gun = info.get("gun_event") or {}
        self.env.wt_red.finish_option(
            opponent_option,
            self.env.done,
            bool(gun.get("red_fired")),
        )
        cfg = self.env.wt_blue.reward_config
        phi_next = 0.0 if self.env.done else self.env.wt_blue._potential()
        reward = cfg.potential_coef * (cfg.gamma * phi_next - self._previous_phi)
        self._previous_phi = phi_next
        if gun.get("blue_fired"):
            reward += cfg.burst_penalty
        concepts = info.get("concepts_blue") or {}
        if concepts.get("gun_solution_ready"):
            reward += cfg.gun_solution_bonus_per_step
        if self.env.done:
            reward += self.env._terminal_score(self.env.wt_blue, 0)
        soft_penalty = 0.0
        if self.env.time_s + 1e-9 >= self._next_soft_timeout:
            soft_penalty = self.soft_timeout_penalty
            reward -= soft_penalty
            self.soft_timeout_count += 1
            self._next_soft_timeout += self.soft_timeout_s
        info["blue_reward_terms"] = {
            "potential": float(reward + soft_penalty),
            "terminal": float(self.env._terminal_score(self.env.wt_blue, 0))
            if self.env.done else 0.0,
        }
        info["soft_timeout_penalty"] = soft_penalty
        info["soft_timeout_count"] = self.soft_timeout_count
        info["opponent_style"] = style
        info["blue_reward_unscaled"] = float(reward)
        observation = self._observation()
        self._last_observation = observation
        return (
            observation,
            float(reward * self.reward_scale),
            bool(self.env.done),
            False,
            info,
        )


@dataclass(frozen=True)
class WvrBfmConfig:
    total_steps: int = 8192
    num_envs: int = 4
    rollout_steps: int = 64
    epochs: int = 3
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 1.5e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 2501
    init_log_std: float = -0.8
    widen_exploration_on_resume: bool = False
    max_time_s: float = 300.0
    soft_timeout_s: float = 90.0
    soft_timeout_penalty: float = 5.0
    eval_interval: int = 2048
    eval_episodes: int = 16
    curriculum_mix: bool = True
    potential_coef: float = 1.2
    win_bonus: float = 250.0
    death_penalty: float = -250.0
    mutual_penalty: float = -30.0
    timeout_penalty: float = -20.0
    gun_solution_bonus_per_step: float = 0.25
    reward_scale: float = 0.02
    training_energy_guard: bool = False
    stall_guard_speed_mps: float = 185.0
    stall_heading_scale: float = 0.4
    altitude_guard_m: float = 2200.0
    opponent_style: str = "mixed"
    observation_schema: str = "continuous_local_v1"
    bc_teacher: str = "lead_offset"
    expert_lead_offset_deg: float = 15.0
    expert_speed_mps: float = 120.0
    expert_fpa_gain: float = 1.0
    bc_steps: int = 2048
    bc_epochs: int = 8
    bc_batch_size: int = 256
    bc_learning_rate: float = 1e-3
    bc_action_clip: float = 0.95


class WvrBfmPilot:
    """Pilot adapter exposing a continuous local-observation WVR actor."""

    continuous = True
    def __init__(
        self,
        policy: ActorCritic,
        *,
        observation_schema: str | None = None,
        energy_guard: bool = True,
        stall_guard_speed_mps: float = 185.0,
        stall_heading_scale: float = 0.4,
        altitude_guard_m: float = 2200.0,
    ) -> None:
        if observation_schema is None:
            observation_schema = next(
                (
                    name
                    for name, names in CONTINUOUS_OBSERVATION_SCHEMAS.items()
                    if policy.observation_dim == len(names)
                ),
                None,
            )
        if observation_schema not in CONTINUOUS_OBSERVATION_SCHEMAS:
            raise ValueError("Unknown or incompatible continuous WVR BFM observation schema")
        self.observation_schema = observation_schema
        self.observation_names = CONTINUOUS_OBSERVATION_SCHEMAS[observation_schema]
        if policy.observation_dim != len(self.observation_names) or policy.action_dim != 3:
            raise ValueError("Incompatible continuous WVR BFM policy dimensions")
        self.policy = policy.eval()
        self.device = next(policy.parameters()).device
        self.size = len(self.observation_names)
        self.energy_guard = bool(energy_guard)
        self.stall_guard_speed_mps = float(stall_guard_speed_mps)
        self.stall_heading_scale = float(stall_heading_scale)
        self.altitude_guard_m = float(altitude_guard_m)
        if not 0.0 < self.stall_heading_scale <= 1.0:
            raise ValueError("stall_heading_scale must lie in (0, 1]")

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def decide(self, observation: np.ndarray, *, time_s: float) -> np.ndarray:
        if observation.shape != (self.size,):
            raise ValueError(f"Expected {self.size} local BFM features, got {observation.shape}")
        inputs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        action, _, _, _, _ = self.policy.act(inputs.unsqueeze(0), deterministic=True)
        result = action[0].cpu().numpy().astype(np.float32)
        if not self.energy_guard:
            return result
        return apply_bfm_energy_guard(
            result,
            observation,
            self.observation_names,
            stall_guard_speed_mps=self.stall_guard_speed_mps,
            stall_heading_scale=self.stall_heading_scale,
            altitude_guard_m=self.altitude_guard_m,
        )


def _termination_outcome(reason: str) -> str:
    if reason in {"gun_hit", "target_altitude_loss"}:
        return "win"
    if reason in {"blue_shot_down", "own_altitude_loss"}:
        return "loss"
    if reason in {"mutual_gun_hit", "mutual_gun_solution"}:
        return "mutual"
    return "timeout"


@torch.no_grad()
def evaluate_wvr_bfm(
    policy: ActorCritic,
    *,
    episodes: int = 32,
    seed: int = 1_000_000,
    max_time_s: float = 300.0,
    soft_timeout_s: float = 90.0,
    soft_timeout_penalty: float = 5.0,
    curriculum_mix: bool = True,
    opponent_style: str = "mixed",
    reward_config: WvrTacticRewardConfig | None = None,
    reward_scale: float = 1.0,
    observation_schema: str = "continuous_local_v1",
    energy_guard: bool = False,
    stall_guard_speed_mps: float = 185.0,
    stall_heading_scale: float = 0.4,
    altitude_guard_m: float = 2200.0,
) -> dict[str, Any]:
    env = WvrBfmEnv(
        seed=seed,
        max_time_s=max_time_s,
        soft_timeout_s=soft_timeout_s,
        soft_timeout_penalty=soft_timeout_penalty,
        curriculum_mix=curriculum_mix,
        opponent_style=opponent_style,
        reward_config=reward_config,
        reward_scale=reward_scale,
        observation_schema=observation_schema,
    )
    outcomes, returns, lengths = [], [], []
    soft_crossings = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        total = 0.0
        steps = 0
        while not env.env.done:
            action, _, _, _, _ = policy.act(
                torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0),
                deterministic=True,
            )
            action_array = action[0].cpu().numpy()
            if energy_guard:
                action_array = apply_bfm_energy_guard(
                    action_array,
                    observation,
                    env.observation_names,
                    stall_guard_speed_mps=stall_guard_speed_mps,
                    stall_heading_scale=stall_heading_scale,
                    altitude_guard_m=altitude_guard_m,
                )
            observation, reward, done, _truncated, info = env.step(action_array)
            total += reward
            steps += 1
            if done:
                outcomes.append(_termination_outcome(str(info.get("termination_reason"))))
                break
        returns.append(total)
        lengths.append(steps)
        soft_crossings.append(env.soft_timeout_count)
    counts = {name: outcomes.count(name) for name in ("win", "loss", "mutual", "timeout")}
    return {
        "episodes": episodes,
        **counts,
        "win_rate": counts["win"] / max(episodes, 1),
        "loss_rate": counts["loss"] / max(episodes, 1),
        "mutual_rate": counts["mutual"] / max(episodes, 1),
        "timeout_rate": counts["timeout"] / max(episodes, 1),
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
        "soft_timeout_crossings": int(sum(soft_crossings)),
        "resolved_within_soft_budget": sum(
            outcome != "timeout" and crossings == 0
            for outcome, crossings in zip(outcomes, soft_crossings, strict=True)
        ),
    }


@torch.no_grad()
def evaluate_wvr_bfm_handoff(
    policy: ActorCritic,
    handoff_states: Sequence[tuple[Any, Any]],
    *,
    seed: int = 3_600_000,
    max_time_s: float = 300.0,
    soft_timeout_s: float = 90.0,
    soft_timeout_penalty: float = 5.0,
    opponent_style: str = "lead",
    reward_config: WvrTacticRewardConfig | None = None,
    reward_scale: float = 1.0,
    observation_schema: str = "continuous_local_v1",
    energy_guard: bool = False,
    stall_guard_speed_mps: float = 185.0,
    stall_heading_scale: float = 0.4,
    altitude_guard_m: float = 2200.0,
) -> dict[str, Any]:
    """Evaluate a continuous BFM pilot from captured BVR-to-WVR states."""
    if not handoff_states:
        raise ValueError("At least one handoff state is required")
    env = WvrBfmEnv(
        seed=seed,
        max_time_s=max_time_s,
        soft_timeout_s=soft_timeout_s,
        soft_timeout_penalty=soft_timeout_penalty,
        curriculum_mix=False,
        reward_config=reward_config,
        reward_scale=reward_scale,
        observation_schema=observation_schema,
        opponent_style=opponent_style,
    )
    outcomes, returns, lengths, soft_crossings = [], [], [], []
    for index, (own, target) in enumerate(handoff_states):
        observation, _ = env.reset(
            seed=seed + index,
            options={"handoff_state": (own, target)},
        )
        total = 0.0
        steps = 0
        while not env.env.done:
            action, _, _, _, _ = policy.act(
                torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0),
                deterministic=True,
            )
            action_array = action[0].cpu().numpy()
            if energy_guard:
                action_array = apply_bfm_energy_guard(
                    action_array,
                    observation,
                    env.observation_names,
                    stall_guard_speed_mps=stall_guard_speed_mps,
                    stall_heading_scale=stall_heading_scale,
                    altitude_guard_m=altitude_guard_m,
                )
            observation, reward, done, _truncated, info = env.step(action_array)
            total += reward
            steps += 1
            if done:
                outcomes.append(_termination_outcome(str(info.get("termination_reason"))))
                break
        returns.append(total)
        lengths.append(steps)
        soft_crossings.append(env.soft_timeout_count)
    episodes = len(outcomes)
    counts = {name: outcomes.count(name) for name in ("win", "loss", "mutual", "timeout")}
    return {
        "episodes": episodes,
        **counts,
        "win_rate": counts["win"] / episodes,
        "loss_rate": counts["loss"] / episodes,
        "mutual_rate": counts["mutual"] / episodes,
        "timeout_rate": counts["timeout"] / episodes,
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
        "soft_timeout_crossings": int(sum(soft_crossings)),
        "resolved_within_soft_budget": sum(
            outcome != "timeout" and crossings == 0
            for outcome, crossings in zip(outcomes, soft_crossings, strict=True)
        ),
    }


def _checkpoint_score(evaluation: dict[str, Any]) -> float:
    """Rank candidates by combat value instead of raw discounted return.

    Wins are dominant, deaths are strongly negative, mutual destruction and
    timeouts are only small penalties, and resolving inside the first soft
    budget earns a small bonus.  Keeping this separate from ``mean_return``
    avoids letting the chosen reward scale change model selection.
    """
    episodes = max(int(evaluation["episodes"]), 1)
    return float(
        evaluation["win_rate"]
        - 0.5 * evaluation["loss_rate"]
        - 0.10 * evaluation["mutual_rate"]
        - 0.05 * evaluation["timeout_rate"]
        + 0.02 * evaluation["resolved_within_soft_budget"] / episodes
    )


def train_wvr_bfm(
    config: WvrBfmConfig,
    output_dir: str | Path,
    *,
    init_checkpoint: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    handoff_training_states: Sequence[tuple[Any, Any]] | None = None,
    handoff_evaluation_states: Sequence[tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    set_global_seed(config.seed)
    random.seed(config.seed)
    np.random.seed(config.seed)
    output = Path(output_dir)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    reward = WvrTacticRewardConfig(
        potential_coef=config.potential_coef,
        win_bonus=config.win_bonus,
        death_penalty=config.death_penalty,
        mutual_penalty=config.mutual_penalty,
        timeout_penalty=config.timeout_penalty,
        gun_solution_bonus_per_step=config.gun_solution_bonus_per_step,
    )
    if config.observation_schema not in CONTINUOUS_OBSERVATION_SCHEMAS:
        raise ValueError(f"Unknown continuous BFM observation schema {config.observation_schema!r}")
    observation_names = CONTINUOUS_OBSERVATION_SCHEMAS[config.observation_schema]
    envs = [
        WvrBfmEnv(
            seed=config.seed + index,
            max_time_s=config.max_time_s,
            soft_timeout_s=config.soft_timeout_s,
            soft_timeout_penalty=config.soft_timeout_penalty,
            curriculum_mix=config.curriculum_mix,
            opponent_style=config.opponent_style,
            reward_config=reward,
            reward_scale=config.reward_scale,
            observation_schema=config.observation_schema,
            handoff_states=handoff_training_states,
            training_energy_guard=config.training_energy_guard,
            stall_guard_speed_mps=config.stall_guard_speed_mps,
            stall_heading_scale=config.stall_heading_scale,
            altitude_guard_m=config.altitude_guard_m,
        )
        for index in range(config.num_envs)
    ]
    observations = np.stack(
        [env.reset(seed=config.seed + index)[0] for index, env in enumerate(envs)]
    ).astype(np.float32)
    policy = ActorCritic(
        len(observation_names),
        3,
        hidden_sizes=tuple(config.hidden_sizes),
        init_log_std=config.init_log_std,
    )
    if init_checkpoint is not None:
        loaded, loaded_metadata = load_policy_checkpoint(init_checkpoint)
        source_schema = loaded_metadata.get("observation_schema")
        if loaded.action_dim != 3 or source_schema not in CONTINUOUS_OBSERVATION_SCHEMAS:
            raise ValueError("Incompatible continuous WVR BFM init checkpoint")
        source_names = CONTINUOUS_OBSERVATION_SCHEMAS[source_schema]
        if loaded.observation_dim != len(source_names) or loaded.hidden_sizes != policy.hidden_sizes:
            raise ValueError("Incompatible continuous WVR BFM init checkpoint dimensions")
        if source_schema == config.observation_schema:
            policy.load_state_dict(loaded.state_dict())
        elif len(source_names) < len(observation_names):
            transfer_policy_checkpoint(policy, init_checkpoint)
        else:
            raise ValueError("Cannot narrow or reorder continuous BFM observations on resume")
        if config.widen_exploration_on_resume:
            with torch.no_grad():
                policy.log_std.fill_(config.init_log_std)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    ppo_config = PPOConfig(
        total_steps=config.total_steps,
        num_envs=config.num_envs,
        rollout_steps=config.rollout_steps,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_ratio=config.clip_ratio,
        learning_rate=config.learning_rate,
        ent_coef=config.entropy_coef,
        vf_coef=config.value_coef,
        max_grad_norm=config.max_grad_norm,
        epochs=config.epochs,
        minibatch_size=config.minibatch_size,
        hidden_sizes=tuple(config.hidden_sizes),
        seed=config.seed,
        bc_steps=config.bc_steps,
        bc_epochs=config.bc_epochs,
        bc_batch_size=config.bc_batch_size,
        bc_learning_rate=config.bc_learning_rate,
    )
    metadata = {
        "stage": "wvr_bfm_continuous",
        "observation_names": list(observation_names),
        "observation_mode": "sensor",
        "observation_schema": config.observation_schema,
        "opponent": "scripted_ace_teacher",
        "bc_teacher": config.bc_teacher,
        "config": asdict(config),
        "handoff_training_states": len(handoff_training_states or ()),
        "handoff_evaluation_states": len(handoff_evaluation_states or ()),
    }

    def evaluate_candidate(
        candidate: ActorCritic,
        *,
        episodes: int,
        seed: int,
    ) -> dict[str, Any]:
        if handoff_evaluation_states:
            return evaluate_wvr_bfm_handoff(
                candidate,
                handoff_evaluation_states,
                seed=seed,
                max_time_s=config.max_time_s,
                soft_timeout_s=config.soft_timeout_s,
                soft_timeout_penalty=config.soft_timeout_penalty,
                opponent_style=(
                    "lead"
                    if config.opponent_style == "mixed"
                    else config.opponent_style
                ),
                reward_config=reward,
                reward_scale=config.reward_scale,
                observation_schema=config.observation_schema,
                energy_guard=config.training_energy_guard,
                stall_guard_speed_mps=config.stall_guard_speed_mps,
                stall_heading_scale=config.stall_heading_scale,
                altitude_guard_m=config.altitude_guard_m,
            )
        return evaluate_wvr_bfm(
            candidate,
            episodes=episodes,
            seed=seed,
            max_time_s=config.max_time_s,
            soft_timeout_s=config.soft_timeout_s,
            soft_timeout_penalty=config.soft_timeout_penalty,
            curriculum_mix=config.curriculum_mix,
            opponent_style=config.opponent_style,
            reward_config=reward,
            reward_scale=config.reward_scale,
            observation_schema=config.observation_schema,
            energy_guard=config.training_energy_guard,
            stall_guard_speed_mps=config.stall_guard_speed_mps,
            stall_heading_scale=config.stall_heading_scale,
            altitude_guard_m=config.altitude_guard_m,
        )
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    eval_every = max(1, config.eval_interval // batch_size)
    best_score = -float("inf")
    best_eval = None
    history = []
    completed = 0
    bc_loss = None
    if config.bc_steps > 0 and config.bc_epochs > 0:
        teacher_env = WvrBfmEnv(
            seed=config.seed + 20_000,
            max_time_s=config.max_time_s,
            soft_timeout_s=config.soft_timeout_s,
            soft_timeout_penalty=config.soft_timeout_penalty,
            curriculum_mix=config.curriculum_mix,
            reward_config=reward,
            reward_scale=config.reward_scale,
            opponent_style=config.opponent_style,
            observation_schema=config.observation_schema,
            handoff_states=handoff_training_states,
            training_energy_guard=config.training_energy_guard,
            stall_guard_speed_mps=config.stall_guard_speed_mps,
            stall_heading_scale=config.stall_heading_scale,
            altitude_guard_m=config.altitude_guard_m,
        )
        bc_observations, bc_actions = [], []
        obs, _ = teacher_env.reset(seed=config.seed + 20_000)
        for _ in range(config.bc_steps):
            if config.bc_teacher == "lead_offset":
                teacher_action = lead_offset_expert_action(
                    teacher_env.env,
                    0,
                    lead_offset_deg=config.expert_lead_offset_deg,
                    speed_mps=config.expert_speed_mps,
                    fpa_gain=config.expert_fpa_gain,
                )
            elif config.bc_teacher == "ace":
                option = wvr_ace_option_for_versus(teacher_env.env, 0)
                teacher_action = np.asarray(
                    teacher_env.env.tactic_action(0, option), dtype=np.float32
                )
            else:
                raise ValueError(f"Unknown BFM BC teacher {config.bc_teacher!r}")
            bc_observations.append(obs.copy())
            bc_actions.append(teacher_action)
            obs, _reward, done, _truncated, _info = teacher_env.step(teacher_action)
            if done:
                obs, _ = teacher_env.reset()
        bc_loss = _behavior_clone_actor(
            policy,
            np.asarray(bc_observations, dtype=np.float32),
            np.asarray(bc_actions, dtype=np.float32),
            ppo_config,
            torch.device("cpu"),
            epochs=config.bc_epochs,
            target_clip=config.bc_action_clip,
        )
        post_bc_eval = evaluate_candidate(
            policy,
            episodes=config.eval_episodes,
            seed=config.seed + 15_000,
        )
        best_score = _checkpoint_score(post_bc_eval)
        best_eval = post_bc_eval
        save_policy_checkpoint(
            checkpoints / "best.pt",
            policy,
            {**metadata, "stage": "wvr_bfm_post_bc", "bc_loss": bc_loss, "evaluation": post_bc_eval},
        )
        save_policy_checkpoint(
            checkpoints / "post_bc.pt",
            policy,
            {**metadata, "stage": "wvr_bfm_post_bc", "bc_loss": bc_loss, "evaluation": post_bc_eval},
        )
    else:
        post_bc_eval = None
        if init_checkpoint is not None:
            # A warm-started run must beat the policy it was handed, not merely
            # the first PPO update.  Otherwise ``best.pt`` can silently replace
            # a strong checkpoint with a degraded early iteration.
            initial_eval = evaluate_candidate(
                policy,
                episodes=config.eval_episodes,
                seed=config.seed + 15_000,
            )
            best_score = _checkpoint_score(initial_eval)
            best_eval = initial_eval
            save_policy_checkpoint(
                checkpoints / "best.pt",
                policy,
                {
                    **metadata,
                    "stage": "wvr_bfm_resume",
                    "env_steps": 0,
                    "evaluation": initial_eval,
                },
            )
    for iteration in range(1, iterations + 1):
        batch, observations, stats = _collect_rollout(
            envs, observations, policy, ppo_config, torch.device("cpu")
        )
        updates = _ppo_update(
            policy, optimizer, batch, ppo_config, torch.device("cpu")
        )
        completed += batch_size
        record = {"iteration": iteration, "env_steps": completed, **stats, **updates}
        if iteration == 1 or iteration % eval_every == 0 or iteration == iterations:
            evaluation = evaluate_candidate(
                policy,
                episodes=config.eval_episodes,
                seed=config.seed + 10_000,
            )
            score = _checkpoint_score(evaluation)
            record["eval"] = evaluation
            if score > best_score:
                best_score = score
                best_eval = evaluation
                save_policy_checkpoint(
                    checkpoints / "best.pt",
                    policy,
                    {**metadata, "env_steps": completed, "evaluation": evaluation},
                )
        if progress_callback is not None:
            progress_callback(record)
        history.append(record)
    save_policy_checkpoint(
        checkpoints / "latest.pt",
        policy,
        {**metadata, "env_steps": completed, "evaluation": best_eval},
    )
    summary = {
        "config": asdict(config),
        "checkpoint": str(checkpoints / "latest.pt"),
        "best_checkpoint": str(checkpoints / "best.pt"),
        "post_bc_checkpoint": (
            str(checkpoints / "post_bc.pt")
            if (checkpoints / "post_bc.pt").is_file()
            else None
        ),
        "best_eval": best_eval,
        "post_bc_eval": post_bc_eval,
        "bc_loss": bc_loss,
        "history": history,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary
