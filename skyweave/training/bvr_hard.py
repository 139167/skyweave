"""Fine-tune a BVR option challenger directly against a frozen strong king."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..core.bvr_duel import (
    OPTION_PRESS_DRY,
    BVRDuelEnv,
    ace_option_for_observation,
)
from .bvr_duel import (
    DuelPPOConfig,
    _ManualAdam,
    _compute_gae,
    _ppo_update,
    evaluate_policy_match,
    load_option_checkpoint,
    save_option_checkpoint,
    set_seed,
)


@dataclass(frozen=True)
class BVRHardConfig:
    total_steps: int = 8_192
    num_envs: int = 8
    rollout_steps: int = 64
    gamma: float = 0.995
    gae_lambda: float = 0.95
    learning_rate: float = 6e-5
    entropy_coef: float = 0.001
    behavior_coef: float = 0.15
    epochs: int = 3
    minibatch_size: int = 256
    seed: int = 1501
    eval_interval: int = 2_048
    eval_episodes: int = 16
    max_time_s: float = 210.0


def train_bvr_hard_challenger(
    config: BVRHardConfig,
    output_dir: str | Path,
    *,
    init_checkpoint: str | Path,
    king_checkpoint: str | Path,
    opponent_checkpoints: list[str | Path] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    set_seed(config.seed)
    policy, metadata = load_option_checkpoint(init_checkpoint)
    king, _ = load_option_checkpoint(king_checkpoint)
    opponent_pool = [king]
    opponent_names = [str(king_checkpoint)]
    for checkpoint in opponent_checkpoints or []:
        if str(checkpoint) == str(king_checkpoint):
            continue
        opponent, _ = load_option_checkpoint(checkpoint)
        opponent.eval()
        opponent_pool.append(opponent)
        opponent_names.append(str(checkpoint))
    policy.exploration_mix = 0.04
    king.exploration_mix = 0.0
    policy.eval()
    king.eval()
    device = next(policy.parameters()).device
    envs = [
        BVRDuelEnv(
            seed=config.seed + index,
            randomize=True,
            max_time_s=config.max_time_s,
            learner_index=0,
            safety_supervisor=False,
            scenario_mix=True,
        )
        for index in range(config.num_envs)
    ]
    observations = np.zeros((config.num_envs, policy.observation_dim), dtype=np.float32)
    previous_red = np.full(config.num_envs, OPTION_PRESS_DRY, dtype=np.int64)
    for index, env in enumerate(envs):
        observations[index], _ = env.reset(seed=config.seed + index)
    optimizer = _ManualAdam(
        list(policy.parameters()),
        lr=config.learning_rate,
        eps=1e-5,
    )
    ppo_config = DuelPPOConfig(
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        learning_rate=config.learning_rate,
        entropy_coef=config.entropy_coef,
        behavior_coef=config.behavior_coef,
        epochs=config.epochs,
        minibatch_size=config.minibatch_size,
        seed=config.seed,
        max_time_s=config.max_time_s,
    )
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    def evaluate_pool(seed_offset: int) -> dict[str, Any]:
        matches = {}
        wins = losses = 0
        for pool_index, (name, opponent) in enumerate(
            zip(opponent_names, opponent_pool)
        ):
            result = evaluate_policy_match(
                policy,
                opponent,
                episodes=config.eval_episodes,
                seed=config.seed + seed_offset + pool_index * 10_000,
                max_time_s=config.max_time_s,
                safety_supervisor=False,
            )
            matches[name] = result
            wins += result["candidate_a_direct_wins"]
            losses += result["candidate_b_direct_wins"]
        return {
            "pool_wins": wins,
            "pool_losses": losses,
            "net_wins": wins - losses,
            "matches": matches,
        }

    initial_eval = evaluate_pool(30_000)
    best_score = initial_eval["net_wins"]
    best_eval = initial_eval
    best_path = checkpoint_dir / "best.pt"
    save_option_checkpoint(
        best_path,
        policy,
        {
            **metadata,
            "stage": "bvr_hard_residual_init",
            "king_checkpoint": str(king_checkpoint),
            "evaluation": initial_eval,
        },
    )
    history: list[dict[str, Any]] = []
    completed = 0
    for iteration in range(iterations):
        obs_buf = np.zeros(
            (config.rollout_steps, config.num_envs, policy.observation_dim),
            dtype=np.float32,
        )
        action_buf = np.zeros(
            (config.rollout_steps, config.num_envs),
            dtype=np.int64,
        )
        teacher_buf = np.zeros_like(action_buf)
        log_buf = np.zeros((config.rollout_steps, config.num_envs), dtype=np.float32)
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)
        for step in range(config.rollout_steps):
            obs_buf[step] = observations
            for index, env in enumerate(envs):
                teacher_buf[step, index] = ace_option_for_observation(env)
            with torch.no_grad():
                action_t, log_t, _entropy, value_t = policy.act(
                    torch.as_tensor(observations, dtype=torch.float32)
                )
            actions = action_t.numpy()
            action_buf[step] = actions
            log_buf[step] = log_t.numpy()
            value_buf[step] = value_t.numpy()
            next_obs = np.empty_like(observations)
            for index, env in enumerate(envs):
                red_obs = env._observation_for(1, int(previous_red[index]))
                opponent = opponent_pool[index % len(opponent_pool)]
                with torch.no_grad():
                    red_action = int(
                        opponent.act(
                            torch.as_tensor(
                                red_obs,
                                dtype=torch.float32,
                                device=device,
                            ),
                            deterministic=True,
                        )[0].item()
                    )
                obs_next, reward, terminated, truncated, _info = env.step(
                    int(actions[index]),
                    opponent_option=red_action,
                )
                previous_red[index] = red_action
                done = terminated or truncated
                reward_buf[step, index] = reward
                done_buf[step, index] = float(done)
                if done:
                    obs_next, _ = env.reset(
                        seed=config.seed
                        + 100_000
                        + iteration * config.num_envs
                        + index
                    )
                    previous_red[index] = OPTION_PRESS_DRY
                next_obs[index] = obs_next
            observations = next_obs
        with torch.no_grad():
            last_values = policy.value(
                torch.as_tensor(observations, dtype=torch.float32)
            ).numpy()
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
            observations=obs_buf.reshape(-1, policy.observation_dim),
            actions=action_buf.reshape(-1),
            old_log_probs=log_buf.reshape(-1),
            advantages=advantages.reshape(-1),
            returns=returns.reshape(-1),
            teacher_actions=teacher_buf.reshape(-1),
            config=ppo_config,
            device=device,
        )
        completed += batch_size
        row: dict[str, Any] = {
            "iteration": iteration + 1,
            "env_steps": completed,
            "mean_reward": float(np.mean(reward_buf)),
            **stats,
        }
        if iteration == 0 or (iteration + 1) % max(
            1,
            config.eval_interval // batch_size,
        ) == 0:
            evaluation = evaluate_pool(completed)
            score = evaluation["net_wins"]
            row.update(
                {
                    "eval_pool_wins": evaluation["pool_wins"],
                    "eval_pool_losses": evaluation["pool_losses"],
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
                        **metadata,
                        "stage": "bvr_hard_residual_best",
                        "king_checkpoint": str(king_checkpoint),
                        "config": asdict(config),
                        "evaluation": evaluation,
                    },
                )
        history.append(row)
        if progress_callback is not None:
            progress_callback(row)
    final_eval = evaluate_pool(900_000)
    summary = {
        "config": asdict(config),
        "init_checkpoint": str(init_checkpoint),
        "king_checkpoint": str(king_checkpoint),
        "opponent_pool": opponent_names,
        "initial_eval": initial_eval,
        "best_eval": best_eval,
        "final_eval": final_eval,
        "best_checkpoint": str(best_path),
        "history": history,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary
