"""Hard-opponent WVR evolution: frozen king plus shallow tactical residual."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from ..core.gym_env import OBSERVATION_NAMES
from ..core.wvr_tactics import WVR_TACTICS_OBSERVATION_NAMES
from ..core.wvr_versus import WvrVersusEnv
from .policy import ActorCritic, load_policy_checkpoint, save_policy_checkpoint
from .bvr_duel import _ManualAdam
from .ppo import (
    PPOConfig,
    RolloutBatch,
    _ppo_update,
    compute_gae,
    set_global_seed,
)
from .wvr_tactics import evaluate_wvr_match


class WvrResidualActor(nn.Module):
    """Frozen BFM king plus a zero-initialized tactical correction."""

    def __init__(
        self,
        base_actor: nn.Module,
        *,
        base_feature_indices: tuple[int, ...] | list[int],
        residual_feature_indices: tuple[int, ...] | list[int],
    ) -> None:
        super().__init__()
        self.base_actor = copy.deepcopy(base_actor)
        self.base_feature_indices = tuple(int(v) for v in base_feature_indices)
        self.residual_feature_indices = tuple(
            int(v) for v in residual_feature_indices
        )
        for parameter in self.base_actor.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "_base_index",
            torch.tensor(self.base_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_residual_index",
            torch.tensor(self.residual_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.residual = nn.Linear(len(self.residual_feature_indices), 3)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        base_observations = observations.index_select(1, self._base_index)
        residual_observations = observations.index_select(
            1,
            self._residual_index,
        )
        base = self.base_actor(base_observations)
        return base + self.residual(residual_observations)


class WvrHardResidualPolicy(ActorCritic):
    def __init__(
        self,
        king_policy: ActorCritic,
        *,
        hidden_sizes: tuple[int, ...] = (128, 128),
        init_log_std: float = -2.7,
    ) -> None:
        super().__init__(
            observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
            action_dim=3,
            hidden_sizes=hidden_sizes,
            init_log_std=float(init_log_std),
        )
        names = WVR_TACTICS_OBSERVATION_NAMES
        if king_policy.observation_dim == len(OBSERVATION_NAMES):
            base_names = tuple(OBSERVATION_NAMES)
        elif king_policy.observation_dim == len(names):
            base_names = names
        else:
            raise ValueError(
                "King observation dimension does not match the WVR schema."
            )
        base_set = set(base_names)
        base_indices = tuple(names.index(name) for name in base_names)
        residual_indices = tuple(
            index for index, name in enumerate(names) if name not in base_set
        )
        self.actor = WvrResidualActor(
            king_policy.actor,
            base_feature_indices=base_indices,
            residual_feature_indices=residual_indices,
        )


def save_wvr_hard_checkpoint(
    path: str | Path,
    policy: WvrHardResidualPolicy,
    metadata: dict[str, Any],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "skyweave-wvr-hard-residual-v2",
            "schema_version": 2,
            "hidden_sizes": list(policy.hidden_sizes),
            "observation_names": list(WVR_TACTICS_OBSERVATION_NAMES),
            "model_state_dict": policy.state_dict(),
            "metadata": metadata,
        },
        output,
    )


def load_wvr_hard_checkpoint(
    path: str | Path,
) -> tuple[WvrHardResidualPolicy, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "skyweave-wvr-hard-residual-v2":
        raise ValueError("Unsupported hard WVR residual checkpoint.")
    if tuple(payload.get("observation_names", ())) != WVR_TACTICS_OBSERVATION_NAMES:
        raise ValueError("Hard WVR residual observation schema mismatch.")
    metadata = dict(payload.get("metadata", {}))
    king, _ = load_wvr_king_policy(metadata["king_checkpoint"])
    policy = WvrHardResidualPolicy(
        king,
        hidden_sizes=tuple(int(v) for v in payload["hidden_sizes"]),
    )
    policy.load_state_dict(payload["model_state_dict"])
    return policy, metadata


def load_wvr_king_policy(
    path: str | Path,
) -> tuple[ActorCritic, dict[str, Any]]:
    """Load either a legacy 33-D continuous king or a hard-residual king."""
    try:
        return load_policy_checkpoint(path)
    except (ValueError, RuntimeError):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != "skyweave-wvr-hard-residual-v2":
            raise
        return load_wvr_hard_checkpoint(path)


@dataclass(frozen=True)
class WvrHardConfig:
    total_steps: int = 12_288
    num_envs: int = 8
    rollout_steps: int = 64
    gamma: float = 0.995
    gae_lambda: float = 0.95
    learning_rate: float = 1.5e-4
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    behavior_coef: float = 0.08
    epochs: int = 3
    minibatch_size: int = 256
    seed: int = 1001
    eval_interval: int = 2_048
    eval_episodes: int = 16
    max_time_s: float = 90.0
    deviation_penalty: float = 0.035
    smoothness_penalty: float = 0.02
    init_log_std: float = -1.5


def _hard_reward(
    env: WvrVersusEnv,
    *,
    learner_side: int,
    pre_phi: float,
    post_phi: float,
    done: bool,
    info: dict[str, Any],
    action: np.ndarray,
    base_action: np.ndarray,
    previous_action: np.ndarray,
    config: WvrHardConfig,
) -> tuple[float, dict[str, float]]:
    terms = {
        "shaping": 0.75
        * (config.gamma * (0.0 if done else post_phi) - pre_phi),
        "deviation": -config.deviation_penalty
        * float(np.mean((action - base_action) ** 2)),
        "smoothness": -config.smoothness_penalty
        * float(np.mean((action - previous_action) ** 2)),
        "terminal": 0.0,
    }
    reason = info.get("termination_reason")
    if done:
        if reason == "gun_hit":
            terms["terminal"] = 160.0 if learner_side == 0 else -160.0
        elif reason == "blue_shot_down":
            terms["terminal"] = 160.0 if learner_side == 1 else -160.0
        elif reason in {"mutual_gun_hit", "mutual_gun_solution"}:
            terms["terminal"] = -50.0
        elif reason == "timeout":
            terms["terminal"] = -80.0
    return float(sum(terms.values())), terms


def _king_action(
    env: WvrVersusEnv,
    king: ActorCritic,
    side: int,
) -> np.ndarray:
    if king.observation_dim == len(OBSERVATION_NAMES):
        observation = env.base_observation(side)
        tensor = torch.as_tensor(observation, dtype=torch.float32)
        with torch.no_grad():
            return king.act(tensor, deterministic=True)[0].numpy()
    observation = env.tactic_observation(side, 0)
    tensor = torch.as_tensor(
        observation,
        dtype=torch.float32,
    ).unsqueeze(0)
    with torch.no_grad():
        return king.act(tensor, deterministic=True)[0][0].numpy()


def train_wvr_hard_challenger(
    config: WvrHardConfig,
    output_dir: str | Path,
    *,
    king_checkpoint: str | Path = "artifacts/ppo_wvr_sensor.pt",
    opponent_checkpoints: list[str | Path] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    set_global_seed(config.seed)
    king, king_metadata = load_wvr_king_policy(king_checkpoint)
    opponent_pool = [king]
    opponent_names = [str(king_checkpoint)]
    for checkpoint in opponent_checkpoints or []:
        if str(checkpoint) == str(king_checkpoint):
            continue
        opponent, _ = load_wvr_king_policy(checkpoint)
        opponent.eval()
        for parameter in opponent.parameters():
            parameter.requires_grad_(False)
        opponent_pool.append(opponent)
        opponent_names.append(str(checkpoint))
    device = torch.device("cpu")
    king.eval()
    for parameter in king.parameters():
        parameter.requires_grad_(False)
    policy = WvrHardResidualPolicy(
        king,
        init_log_std=config.init_log_std,
    ).to(device)
    reference_actor = copy.deepcopy(policy.actor).to(device)
    reference_actor.eval()
    optimizer = _ManualAdam(
        [
            parameter
            for parameter in policy.parameters()
            if parameter.requires_grad
        ],
        lr=config.learning_rate,
        eps=1e-5,
    )
    envs = [
        WvrVersusEnv(
            seed=config.seed + index,
            max_time_s=config.max_time_s,
            observation_mode="sensor",
            curriculum_mix=True,
        )
        for index in range(config.num_envs)
    ]
    learner_sides = [index % 2 for index in range(config.num_envs)]
    observations = np.zeros(
        (config.num_envs, len(WVR_TACTICS_OBSERVATION_NAMES)),
        dtype=np.float32,
    )
    previous_actions = np.zeros((config.num_envs, 3), dtype=np.float32)
    previous_phi = np.zeros(config.num_envs, dtype=np.float64)
    for index, env in enumerate(envs):
        env.reset(seed=config.seed + index)
        side = learner_sides[index]
        observations[index] = env.tactic_observation(side, 0)
        previous_phi[index] = env.potential(side)
    ppo_config = PPOConfig(
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        learning_rate=config.learning_rate,
        ent_coef=config.entropy_coef,
        vf_coef=config.value_coef,
        behavior_coef=config.behavior_coef,
        epochs=config.epochs,
        minibatch_size=config.minibatch_size,
        max_grad_norm=0.5,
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
            result = evaluate_wvr_match(
                policy,
                opponent,
                episodes=config.eval_episodes,
                seed=config.seed + seed_offset + pool_index * 10_000,
                max_time_s=config.max_time_s,
            )
            matches[name] = result
            wins += result["candidate_a_wins"]
            losses += result["candidate_b_wins"]
        return {
            "pool_wins": wins,
            "pool_losses": losses,
            "net_wins": wins - losses,
            "matches": matches,
        }

    initial_eval = evaluate_pool(30_000)
    best_score = float(initial_eval["net_wins"])
    best_eval: dict[str, Any] | None = initial_eval
    best_path = checkpoint_dir / "best.pt"
    save_wvr_hard_checkpoint(
        best_path,
        policy,
        {
            "stage": "wvr_hard_pool_init",
            "king_checkpoint": str(king_checkpoint),
            "opponent_pool": opponent_names,
            "config": asdict(config),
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
        raw_buf = np.zeros(
            (config.rollout_steps, config.num_envs, 3),
            dtype=np.float32,
        )
        log_buf = np.zeros((config.rollout_steps, config.num_envs), dtype=np.float32)
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)
        for step in range(config.rollout_steps):
            obs_buf[step] = observations
            with torch.no_grad():
                env_action, raw_action, log_prob, _entropy, value = policy.act(
                    torch.as_tensor(observations, dtype=torch.float32)
                )
            env_actions = env_action.numpy()
            raw_buf[step] = raw_action.numpy()
            log_buf[step] = log_prob.numpy()
            value_buf[step] = value.numpy()
            next_observations = np.empty_like(observations)
            for index, env in enumerate(envs):
                learner_side = learner_sides[index]
                opponent_side = 1 - learner_side
                opponent = opponent_pool[index % len(opponent_pool)]
                opponent_action = _king_action(env, opponent, opponent_side)
                base_action = _king_action(env, king, learner_side)
                if learner_side == 0:
                    blue_action, red_action = env_actions[index], opponent_action
                else:
                    blue_action, red_action = opponent_action, env_actions[index]
                _ob, _or, done, info = env.step(blue_action, red_action)
                post_phi = 0.0 if done else env.potential(learner_side)
                reward, _terms = _hard_reward(
                    env,
                    learner_side=learner_side,
                    pre_phi=float(previous_phi[index]),
                    post_phi=float(post_phi),
                    done=done,
                    info=info,
                    action=env_actions[index],
                    base_action=base_action,
                    previous_action=previous_actions[index],
                    config=config,
                )
                reward_buf[step, index] = reward
                done_buf[step, index] = float(done)
                previous_actions[index] = env_actions[index]
                if done:
                    env.reset(
                        seed=config.seed
                        + 100_000
                        + iteration * config.num_envs
                        + index
                    )
                    previous_actions[index] = 0.0
                    previous_phi[index] = env.potential(learner_side)
                    next_observations[index] = env.tactic_observation(
                        learner_side,
                        0,
                    )
                else:
                    previous_phi[index] = post_phi
                    next_observations[index] = env.tactic_observation(
                        learner_side,
                        0,
                    )
            observations = next_observations
        with torch.no_grad():
            last_values = policy.value(
                torch.as_tensor(observations, dtype=torch.float32)
            ).numpy()
        advantages, returns = compute_gae(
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
            RolloutBatch(
                observations=obs_buf,
                raw_actions=raw_buf,
                log_probs=log_buf,
                values=value_buf,
                rewards=reward_buf,
                dones=done_buf,
                advantages=advantages,
                returns=returns,
            ),
            ppo_config,
            device,
            reference_actor=reference_actor,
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
            score = float(evaluation["net_wins"])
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
                save_wvr_hard_checkpoint(
                    best_path,
                    policy,
                    {
                        "stage": "wvr_hard_residual_best",
                        "king_checkpoint": str(king_checkpoint),
                        "king_metadata": king_metadata,
                        "config": asdict(config),
                        "evaluation": evaluation,
                    },
                )
        history.append(row)
        if progress_callback is not None:
            progress_callback(row)
    final_eval = evaluate_pool(900_000)
    latest = checkpoint_dir / "latest.pt"
    save_wvr_hard_checkpoint(
        latest,
        policy,
        {
            "stage": "wvr_hard_residual_latest",
            "king_checkpoint": str(king_checkpoint),
            "config": asdict(config),
            "evaluation": final_eval,
        },
    )
    summary = {
        "config": asdict(config),
        "king_checkpoint": str(king_checkpoint),
        "opponent_pool": opponent_names,
        "initial_eval": initial_eval,
        "best_eval": best_eval,
        "final_eval": final_eval,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(latest),
        "history": history,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary
