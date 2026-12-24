"""Continuous sensor-only WVR BFM training against a non-mirror ACE teacher."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from gymnasium import spaces

from ..core.wvr_bfm import LOCAL_OBSERVATION_NAMES, local_observation
from ..core.wvr_tactics import (
    OPTION_HIGH_YOYO,
    OPTION_LEAD,
    OPTION_PURE,
    WvrTacticRewardConfig,
    wvr_ace_option_for_versus,
)
from ..core.wvr_versus import WvrVersusEnv
from .policy import ActorCritic, load_policy_checkpoint, save_policy_checkpoint
from .ppo import (
    PPOConfig,
    _behavior_clone_actor,
    _collect_rollout,
    _ppo_update,
    set_global_seed,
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
    ) -> None:
        self.seed_value = int(seed)
        self._episode_seed = int(seed)
        if opponent_style not in {"ace", "pure", "lead", "yoyo", "mixed"}:
            raise ValueError(f"Unknown BFM opponent style {opponent_style!r}")
        self.opponent_style = opponent_style
        self._opponent_rng = np.random.default_rng(self.seed_value + 700_001)
        self.soft_timeout_s = float(soft_timeout_s)
        self.soft_timeout_penalty = float(soft_timeout_penalty)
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
            -np.inf, np.inf, shape=(len(LOCAL_OBSERVATION_NAMES),), dtype=np.float32
        )
        self._previous_phi = 0.0
        self._next_soft_timeout = self.soft_timeout_s
        self.soft_timeout_count = 0

    def _observation(self) -> np.ndarray:
        return local_observation(self.env, 0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._episode_seed = int(seed)
        else:
            self._episode_seed += 1
        self.env.reset(seed=self._episode_seed)
        self._previous_phi = self.env.wt_blue._potential()
        self._next_soft_timeout = self.soft_timeout_s
        self.soft_timeout_count = 0
        return self._observation(), {}

    def step(self, action: np.ndarray):
        if self.env.done:
            raise RuntimeError("Reset WvrBfmEnv before stepping")
        continuous = np.clip(np.asarray(action, dtype=np.float32).reshape(3), -1.0, 1.0)
        style = self.opponent_style
        if style == "mixed":
            style = ("ace", "ace", "pure", "lead", "yoyo")[
                int(self._opponent_rng.integers(0, 5))
            ]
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
        return self._observation(), float(reward), bool(self.env.done), False, info


@dataclass(frozen=True)
class WvrBfmConfig:
    total_steps: int = 8192
    num_envs: int = 4
    rollout_steps: int = 64
    epochs: int = 3
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 8e-5
    entropy_coef: float = 0.004
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 2501
    max_time_s: float = 300.0
    soft_timeout_s: float = 90.0
    soft_timeout_penalty: float = 5.0
    eval_interval: int = 2048
    eval_episodes: int = 8
    curriculum_mix: bool = True
    potential_coef: float = 0.75
    win_bonus: float = 160.0
    death_penalty: float = -160.0
    timeout_penalty: float = -20.0
    gun_solution_bonus_per_step: float = 0.05
    opponent_style: str = "mixed"
    bc_steps: int = 2048
    bc_epochs: int = 8
    bc_batch_size: int = 256
    bc_learning_rate: float = 1e-3


class WvrBfmPilot:
    """Pilot adapter exposing a continuous local-observation WVR actor."""

    continuous = True
    observation_names = LOCAL_OBSERVATION_NAMES

    def __init__(self, policy: ActorCritic) -> None:
        if policy.observation_dim != len(LOCAL_OBSERVATION_NAMES) or policy.action_dim != 3:
            raise ValueError("Incompatible continuous WVR BFM policy dimensions")
        self.policy = policy.eval()
        self.device = next(policy.parameters()).device
        self.size = len(LOCAL_OBSERVATION_NAMES)

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def decide(self, observation: np.ndarray, *, time_s: float) -> np.ndarray:
        if observation.shape != (self.size,):
            raise ValueError(f"Expected {self.size} local BFM features, got {observation.shape}")
        inputs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        action, _, _, _, _ = self.policy.act(inputs.unsqueeze(0), deterministic=True)
        return action[0].cpu().numpy().astype(np.float32)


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
) -> dict[str, Any]:
    env = WvrBfmEnv(
        seed=seed,
        max_time_s=max_time_s,
        soft_timeout_s=soft_timeout_s,
        soft_timeout_penalty=soft_timeout_penalty,
        curriculum_mix=curriculum_mix,
        opponent_style=opponent_style,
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
            observation, reward, done, _truncated, info = env.step(
                action[0].cpu().numpy()
            )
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


def train_wvr_bfm(
    config: WvrBfmConfig,
    output_dir: str | Path,
    *,
    init_checkpoint: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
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
        timeout_penalty=config.timeout_penalty,
        gun_solution_bonus_per_step=config.gun_solution_bonus_per_step,
    )
    envs = [
        WvrBfmEnv(
            seed=config.seed + index,
            max_time_s=config.max_time_s,
            soft_timeout_s=config.soft_timeout_s,
            soft_timeout_penalty=config.soft_timeout_penalty,
            curriculum_mix=config.curriculum_mix,
            opponent_style=config.opponent_style,
            reward_config=reward,
        )
        for index in range(config.num_envs)
    ]
    observations = np.stack(
        [env.reset(seed=config.seed + index)[0] for index, env in enumerate(envs)]
    ).astype(np.float32)
    policy = ActorCritic(
        len(LOCAL_OBSERVATION_NAMES),
        3,
        hidden_sizes=tuple(config.hidden_sizes),
    )
    if init_checkpoint is not None:
        loaded, loaded_metadata = load_policy_checkpoint(init_checkpoint)
        if (
            loaded.observation_dim != len(LOCAL_OBSERVATION_NAMES)
            or loaded.action_dim != 3
            or loaded_metadata.get("observation_schema") != "continuous_local_v1"
        ):
            raise ValueError("Incompatible continuous WVR BFM init checkpoint")
        policy.load_state_dict(loaded.state_dict())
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
        "observation_names": list(LOCAL_OBSERVATION_NAMES),
        "observation_mode": "sensor",
        "observation_schema": "continuous_local_v1",
        "opponent": "scripted_ace_teacher",
        "config": asdict(config),
    }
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
            opponent_style=config.opponent_style,
        )
        bc_observations, bc_actions = [], []
        obs, _ = teacher_env.reset(seed=config.seed + 20_000)
        for _ in range(config.bc_steps):
            option = wvr_ace_option_for_versus(teacher_env.env, 0)
            teacher_action = np.asarray(
                teacher_env.env.tactic_action(0, option), dtype=np.float32
            )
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
        )
        post_bc_eval = evaluate_wvr_bfm(
            policy,
            episodes=config.eval_episodes,
            seed=config.seed + 15_000,
            max_time_s=config.max_time_s,
            soft_timeout_s=config.soft_timeout_s,
            soft_timeout_penalty=config.soft_timeout_penalty,
            curriculum_mix=config.curriculum_mix,
            opponent_style=config.opponent_style,
        )
        best_score = (
            post_bc_eval["win_rate"]
            - post_bc_eval["loss_rate"]
            - 0.05 * post_bc_eval["timeout_rate"]
        )
        best_eval = post_bc_eval
        save_policy_checkpoint(
            checkpoints / "best.pt",
            policy,
            {**metadata, "stage": "wvr_bfm_post_bc", "bc_loss": bc_loss, "evaluation": post_bc_eval},
        )
    else:
        post_bc_eval = None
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
            evaluation = evaluate_wvr_bfm(
                policy,
                episodes=config.eval_episodes,
                seed=config.seed + 10_000,
                max_time_s=config.max_time_s,
                soft_timeout_s=config.soft_timeout_s,
                soft_timeout_penalty=config.soft_timeout_penalty,
                curriculum_mix=config.curriculum_mix,
                opponent_style=config.opponent_style,
            )
            score = evaluation["win_rate"] - evaluation["loss_rate"] - 0.05 * evaluation["timeout_rate"]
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
        "best_eval": best_eval,
        "post_bc_eval": post_bc_eval,
        "bc_loss": bc_loss,
        "history": history,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary
