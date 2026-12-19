"""4v4 fine-tuning for the shared sensor-only tactical-option policy."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..core.bvr_duel import (
    OPTION_CRANK_LEFT,
    OPTION_CRANK_RIGHT,
    OPTION_LAUNCH_INTERCEPT,
    OPTION_NOTCH_LEFT,
    OPTION_NOTCH_RIGHT,
    OPTION_NAMES,
    OPTION_PRESS_DRY,
)
from ..core.bvr_team import TeamBVREnv, evaluate_team_bvr
from ..core.geometry import wrap_angle
from .bvr_duel import (
    DuelPPOConfig,
    OptionActorCritic,
    _ManualAdam,
    _compute_gae,
    _ppo_update,
    load_option_checkpoint,
    save_option_checkpoint,
    set_seed,
)


@dataclass(frozen=True)
class TeamPPOConfig:
    total_agent_steps: int = 24_576
    num_envs: int = 4
    n_per_side: int = 4
    rollout_steps: int = 64
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 4e-5
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    behavior_coef: float = 0.20
    max_grad_norm: float = 0.5
    epochs: int = 2
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 211
    max_time_s: float = 210.0
    eval_interval: int = 4_096
    eval_episodes: int = 8


def _team_expert_options(env: TeamBVREnv) -> np.ndarray:
    """Three-tier RWR doctrine labels for team behavior anchoring."""
    result = np.full(env.n_agents, OPTION_PRESS_DRY, dtype=np.int64)
    for index, own in enumerate(env.agents):
        if not own.alive:
            continue
        rwr = env.rwr[index]
        track = env.tracks[index]
        metrics = env._track_metrics(index)
        outgoing = [
            missile
            for missile in env.missiles
            if missile.alive and missile.owner_index == index
        ]
        supported = bool(
            outgoing
            and track.lock
            and any(
                env.missile_guidance.get(
                    missile.missile_id,
                    (False, False, False),
                )[0]
                for missile in outgoing
            )
        )
        bearing = (
            float(metrics["bearing"])
            if metrics is not None
            else own.yaw_rad
        )
        right_turn = wrap_angle(bearing - own.yaw_rad) >= 0.0
        if supported:
            result[index] = (
                OPTION_CRANK_RIGHT if right_turn else OPTION_CRANK_LEFT
            )
            continue
        missile_alert = bool(
            rwr.launch_warning
            and math.isfinite(rwr.launch_age_s)
            and rwr.launch_age_s + 1e-9 >= 1.0
        )
        if missile_alert:
            threat_right = (
                wrap_angle(rwr.launch_bearing_rad - own.yaw_rad) >= 0.0
            )
            result[index] = (
                OPTION_NOTCH_RIGHT if threat_right else OPTION_NOTCH_LEFT
            )
            continue
        dlz = env._dlz_quality(index, metrics)
        if (
            own.missiles > 0
            and env._launch_ready(index, metrics)
            and dlz >= 0.90
        ):
            result[index] = OPTION_LAUNCH_INTERCEPT
    return result


def _team_score(evaluation: dict[str, Any]) -> float:
    decisive = (
        evaluation["blue_team_win_rate"] + evaluation["red_team_win_rate"]
    )
    return float(
        decisive
        - 0.35 * evaluation["termination_counts"].get("timeout", 0)
        / max(evaluation["episodes"], 1)
        + 0.10 * evaluation["both_teams_launched_rate"]
        + 0.08 * evaluation["illumination_support_ratio"]
        + 0.03
        * (
            evaluation["blue_hits_per_episode"]
            + evaluation["red_hits_per_episode"]
        )
        + 0.01 * evaluation["chaff_per_aircraft_episode"]
    )


def train_team_bvr(
    config: TeamPPOConfig,
    output_dir: str | Path,
    *,
    init_checkpoint: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    set_seed(config.seed)
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if init_checkpoint is not None:
        policy, metadata = load_option_checkpoint(init_checkpoint)
        if not isinstance(policy, OptionActorCritic):
            # A single symmetric actor is the team policy; collapse an
            # ensemble by retaining its first expert is intentionally avoided.
            raise ValueError("Team fine-tuning requires a single option actor.")
        policy.exploration_mix = 0.04
    else:
        policy = OptionActorCritic(
            hidden_sizes=config.hidden_sizes,
            exploration_mix=0.04,
        )
        metadata = {}
    device = next(policy.parameters()).device
    envs = [
        TeamBVREnv(
            seed=config.seed + index,
            n_per_side=config.n_per_side,
            max_time_s=config.max_time_s,
            safety_supervisor=False,
        )
        for index in range(config.num_envs)
    ]
    observations_now = np.zeros(
        (
            config.num_envs * config.n_per_side * 2,
            policy.observation_dim,
        ),
        dtype=np.float32,
    )
    for env_index, env in enumerate(envs):
        obs, _info = env.reset(seed=config.seed + env_index)
        streams = env.n_agents
        start = env_index * streams
        observations_now[start : start + streams] = obs

    optimizer = _ManualAdam(
        list(policy.parameters()),
        lr=config.learning_rate,
        eps=1e-5,
    )
    streams_per_step = config.num_envs * config.n_per_side * 2
    batch_size = streams_per_step * config.rollout_steps
    iterations = max(1, config.total_agent_steps // batch_size)
    ppo_config = DuelPPOConfig(
        seed=config.seed,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_ratio=config.clip_ratio,
        learning_rate=config.learning_rate,
        entropy_coef=config.entropy_coef,
        value_coef=config.value_coef,
        behavior_coef=config.behavior_coef,
        max_grad_norm=config.max_grad_norm,
        epochs=config.epochs,
        minibatch_size=config.minibatch_size,
        hidden_sizes=config.hidden_sizes,
        max_time_s=config.max_time_s,
    )
    initial_eval = evaluate_team_bvr(
        policy,
        episodes=config.eval_episodes,
        n_per_side=config.n_per_side,
        seed=config.seed + 30_000,
        max_time_s=config.max_time_s,
        safety_supervisor=False,
    )
    best_score = _team_score(initial_eval)
    best_eval = initial_eval
    best_path = checkpoint_dir / "best.pt"
    base_metadata = {
        "stage": "team_ppo",
        "training_mode": "symmetric_4v4_sensor_option_selfplay",
        "observation_names": list(envs[0].observation_names),
        "option_names": list(OPTION_NAMES),
        "observation_mode": "sensor",
        "policy_observation_uses_ground_truth_target": False,
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
        "team_config": asdict(config),
        "evaluation": initial_eval,
    }
    save_option_checkpoint(best_path, policy, base_metadata)
    history: list[dict[str, Any]] = []
    eval_every_iterations = max(
        1,
        int(round(config.eval_interval / max(batch_size, 1))),
    )
    completed_steps = 0
    policy.eval()
    for iteration in range(iterations):
        obs_buf = np.zeros(
            (config.rollout_steps, streams_per_step, policy.observation_dim),
            dtype=np.float32,
        )
        action_buf = np.zeros(
            (config.rollout_steps, streams_per_step),
            dtype=np.int64,
        )
        teacher_buf = np.zeros_like(action_buf)
        log_buf = np.zeros((config.rollout_steps, streams_per_step), dtype=np.float32)
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)
        for step in range(config.rollout_steps):
            obs_buf[step] = observations_now
            for env_index, env in enumerate(envs):
                start = env_index * env.n_agents
                teacher_buf[step, start : start + env.n_agents] = (
                    _team_expert_options(env)
                )
            with torch.no_grad():
                action_t, log_t, _entropy, value_t = policy.act(
                    torch.as_tensor(observations_now, dtype=torch.float32)
                )
            actions_np = action_t.numpy()
            action_buf[step] = actions_np
            log_buf[step] = log_t.numpy()
            value_buf[step] = value_t.numpy()
            next_observations = np.empty_like(observations_now)
            for env_index, env in enumerate(envs):
                start = env_index * env.n_agents
                end = start + env.n_agents
                env_actions = actions_np[start:end]
                obs_next, rewards, terminated, truncated, _info = env.step(
                    env_actions
                )
                done = terminated or truncated
                reward_buf[step, start:end] = rewards
                done_buf[step, start:end] = float(done)
                if done:
                    obs_next, _ = env.reset(
                        seed=config.seed
                        + 100_000
                        + iteration * config.num_envs
                        + env_index
                    )
                next_observations[start:end] = obs_next
            observations_now = next_observations
        with torch.no_grad():
            last_values = (
                policy.value(
                    torch.as_tensor(observations_now, dtype=torch.float32)
                )
                .numpy()
            )
        advantages, returns = _compute_gae(
            reward_buf,
            value_buf,
            done_buf,
            last_values,
            config.gamma,
            config.gae_lambda,
        )
        stats = _ppo_update(
            policy,
            optimizer,
            observations=obs_buf.reshape(-1, obs_buf.shape[-1]),
            actions=action_buf.reshape(-1),
            old_log_probs=log_buf.reshape(-1),
            advantages=advantages.reshape(-1),
            returns=returns.reshape(-1),
            teacher_actions=teacher_buf.reshape(-1),
            config=ppo_config,
            device=device,
        )
        completed_steps += batch_size
        record: dict[str, Any] = {
            "iteration": iteration + 1,
            "agent_steps": completed_steps,
            "mean_rollout_reward": float(np.mean(reward_buf)),
            **stats,
        }
        if (
            iteration == 0
            or (iteration + 1) % eval_every_iterations == 0
            or iteration == iterations - 1
        ):
            evaluation = evaluate_team_bvr(
                policy,
                episodes=config.eval_episodes,
                n_per_side=config.n_per_side,
                seed=config.seed + completed_steps,
                max_time_s=config.max_time_s,
                safety_supervisor=False,
            )
            score = _team_score(evaluation)
            record.update(
                {
                    "eval_blue_win": evaluation["blue_team_win_rate"],
                    "eval_red_win": evaluation["red_team_win_rate"],
                    "eval_both_launched": evaluation[
                        "both_teams_launched_rate"
                    ],
                    "eval_chaff": evaluation[
                        "chaff_per_aircraft_episode"
                    ],
                    "eval_score": score,
                }
            )
            if score > best_score:
                best_score = score
                best_eval = evaluation
                save_option_checkpoint(
                    best_path,
                    policy,
                    {
                        **base_metadata,
                        "stage": "team_ppo_best",
                        "agent_steps": completed_steps,
                        "evaluation": evaluation,
                    },
                )
        history.append(record)
        if progress_callback is not None:
            progress_callback(record)
    final_eval = evaluate_team_bvr(
        policy,
        episodes=config.eval_episodes,
        n_per_side=config.n_per_side,
        seed=config.seed + 800_000,
        max_time_s=config.max_time_s,
        safety_supervisor=False,
    )
    save_option_checkpoint(
        checkpoint_dir / "latest.pt",
        policy,
        {
            **base_metadata,
            "stage": "team_ppo_latest",
            "agent_steps": completed_steps,
            "evaluation": final_eval,
        },
    )
    for env in envs:
        env.close()
    summary = {
        "config": asdict(config),
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
        "initial_eval": initial_eval,
        "best_eval": best_eval,
        "final_eval": final_eval,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(checkpoint_dir / "latest.pt"),
        "history": history,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary
