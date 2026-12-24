"""Minimal, auditable PPO trainer and evaluator for Skyweave."""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from ..core.gym_env import OBSERVATION_NAMES, AirCombatEnv
from ..core.geometry import wrap_angle
from ..core.router import RuleBasedRouter
from ..core.sensors import SensorConfig
from ..core.simulation import SCENARIOS, Scenario
from ..core.skills import SkillLibrary
from .policy import ActorCritic, save_policy_checkpoint


@dataclass(frozen=True)
class PPOConfig:
    total_steps: int = 20_000
    num_envs: int = 8
    rollout_steps: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 5e-5
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 2
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 0
    backend: str = "kinematic"
    randomize: bool = True
    eval_interval: int = 5_000
    eval_episodes: int = 10
    save_interval: int = 10_000
    device: str = "cpu"
    target_kl: float | None = None
    bc_steps: int = 16_384
    bc_epochs: int = 120
    bc_batch_size: int = 128
    bc_learning_rate: float = 1e-3
    dagger_rounds: int = 2
    dagger_steps: int = 8_192
    dagger_epochs: int = 40
    critic_warmup_iterations: int = 5
    behavior_coef: float = 0.5

    @classmethod
    def from_json(cls, path: str | Path) -> "PPOConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.pop("observation_names", None)
        if "hidden_sizes" in data:
            data["hidden_sizes"] = tuple(int(value) for value in data["hidden_sizes"])
        return cls(**data)


@dataclass
class RolloutBatch:
    observations: np.ndarray
    raw_actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    mask: np.ndarray | None = None


@dataclass
class TrainResult:
    history: list[dict[str, Any]]
    checkpoint_path: str
    pre_train_eval: dict[str, Any] | None
    final_eval: dict[str, Any] | None
    env_steps: int


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation over [time, env] arrays."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    last_values = np.asarray(last_values, dtype=np.float64)
    steps, num_envs = rewards.shape
    advantages = np.zeros_like(rewards)
    running_advantage = np.zeros(num_envs, dtype=np.float64)

    for t in reversed(range(steps)):
        next_values = last_values if t == steps - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * nonterminal - values[t]
        running_advantage = (
            delta + gamma * gae_lambda * nonterminal * running_advantage
        )
        advantages[t] = running_advantage
    returns = advantages + values
    return advantages, returns


def _collect_rollout(
    envs: list[AirCombatEnv],
    current_observations: np.ndarray,
    policy: ActorCritic,
    config: PPOConfig,
    device: torch.device,
) -> tuple[RolloutBatch, np.ndarray, dict[str, float]]:
    num_envs = len(envs)
    steps = config.rollout_steps
    observation_dim = current_observations.shape[1]
    action_dim = envs[0].action_space.shape[0]

    observations = np.zeros((steps, num_envs, observation_dim), dtype=np.float32)
    raw_actions = np.zeros((steps, num_envs, action_dim), dtype=np.float32)
    log_probs = np.zeros((steps, num_envs), dtype=np.float32)
    values = np.zeros((steps, num_envs), dtype=np.float32)
    rewards = np.zeros((steps, num_envs), dtype=np.float32)
    dones = np.zeros((steps, num_envs), dtype=np.float32)

    episode_returns = np.zeros(num_envs, dtype=np.float64)
    episode_lengths = np.zeros(num_envs, dtype=np.int64)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_success: list[float] = []

    for t in range(steps):
        observations[t] = current_observations
        observation_tensor = torch.as_tensor(
            current_observations,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            env_action, raw_action, log_prob, _, value = policy.act(observation_tensor)
        env_actions_np = env_action.cpu().numpy()
        raw_actions[t] = raw_action.cpu().numpy()
        log_probs[t] = log_prob.cpu().numpy()
        values[t] = value.cpu().numpy()

        next_observations = np.empty_like(current_observations)
        for env_index, env in enumerate(envs):
            obs_i, reward, terminated, truncated, info = env.step(env_actions_np[env_index])
            done = terminated or truncated
            rewards[t, env_index] = float(reward)
            dones[t, env_index] = float(done)
            episode_returns[env_index] += float(reward)
            episode_lengths[env_index] += 1
            if done:
                completed_returns.append(float(episode_returns[env_index]))
                completed_lengths.append(int(episode_lengths[env_index]))
                completed_success.append(
                    float(
                        info.get("termination_reason")
                        in {"gun_hit", "gun_envelope_reached", "ffa_win"}
                    )
                )
                obs_i, _ = env.reset()
                episode_returns[env_index] = 0.0
                episode_lengths[env_index] = 0
            next_observations[env_index] = obs_i
        current_observations = next_observations

    with torch.no_grad():
        last_values = (
            policy.value(
                torch.as_tensor(
                    current_observations,
                    dtype=torch.float32,
                    device=device,
                )
            )
            .cpu()
            .numpy()
        )
    advantages, returns = compute_gae(
        rewards,
        values,
        dones,
        last_values,
        config.gamma,
        config.gae_lambda,
    )
    stats = {
        "mean_episode_return": (
            float(np.mean(completed_returns))
            if completed_returns
            else float(np.mean(episode_returns))
        ),
        "mean_episode_length": (
            float(np.mean(completed_lengths))
            if completed_lengths
            else float(np.mean(episode_lengths))
        ),
        "success_rate": (
            float(np.mean(completed_success)) if completed_success else 0.0
        ),
        "completed_episodes": float(len(completed_returns)),
        "mean_step_reward": float(np.mean(rewards)),
    }
    return (
        RolloutBatch(
            observations=observations,
            raw_actions=raw_actions,
            log_probs=log_probs,
            values=values,
            rewards=rewards,
            dones=dones,
            advantages=advantages,
            returns=returns,
        ),
        current_observations,
        stats,
    )


def _ppo_update(
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    config: PPOConfig,
    device: torch.device,
    *,
    train_actor: bool = True,
    reference_actor: nn.Module | None = None,
) -> dict[str, float]:
    steps, num_envs, observation_dim = batch.observations.shape
    action_dim = batch.raw_actions.shape[-1]
    total_batch = steps * num_envs

    observations = torch.as_tensor(
        batch.observations.reshape(total_batch, observation_dim),
        dtype=torch.float32,
        device=device,
    )
    raw_actions = torch.as_tensor(
        batch.raw_actions.reshape(total_batch, action_dim),
        dtype=torch.float32,
        device=device,
    )
    old_log_probs = torch.as_tensor(
        batch.log_probs.reshape(total_batch),
        dtype=torch.float32,
        device=device,
    )
    advantages = torch.as_tensor(
        batch.advantages.reshape(total_batch),
        dtype=torch.float32,
        device=device,
    )
    returns = torch.as_tensor(
        batch.returns.reshape(total_batch),
        dtype=torch.float32,
        device=device,
    )
    if batch.mask is not None:
        mask = torch.as_tensor(
            batch.mask.reshape(total_batch),
            dtype=torch.float32,
            device=device,
        )
    else:
        mask = torch.ones(total_batch, dtype=torch.float32, device=device)
    active_advantages = advantages[mask > 0.5]
    if active_advantages.numel() > 1:
        advantages = (
            advantages - active_advantages.mean()
        ) / (active_advantages.std() + 1e-8)
    else:
        advantages = advantages * 0.0

    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    approximate_kls: list[float] = []
    clip_fractions: list[float] = []
    behavior_losses: list[float] = []
    stopped_early = False
    minibatch_size = min(config.minibatch_size, total_batch)

    for _ in range(config.epochs):
        permutation = torch.randperm(total_batch, device=device)
        for start in range(0, total_batch, minibatch_size):
            indices = permutation[start : start + minibatch_size]
            minibatch_mask = mask[indices]
            active_count = minibatch_mask.sum().clamp(min=1.0)
            new_log_probs, entropy, new_values = policy.evaluate_actions(
                observations[indices],
                raw_actions[indices],
            )
            value_loss = 0.5 * (
                (returns[indices] - new_values).pow(2) * minibatch_mask
            ).sum() / active_count
            if train_actor:
                log_ratio = new_log_probs - old_log_probs[indices]
                ratio = log_ratio.exp()
                surrogate_1 = ratio * advantages[indices]
                surrogate_2 = (
                    torch.clamp(ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
                    * advantages[indices]
                )
                policy_loss = -(
                    torch.min(surrogate_1, surrogate_2) * minibatch_mask
                ).sum() / active_count
                entropy_mean = (
                    entropy * minibatch_mask
                ).sum() / active_count
                predicted_mean = torch.tanh(policy.actor(observations[indices]))
                if reference_actor is not None and config.behavior_coef > 0.0:
                    with torch.no_grad():
                        expert_action = torch.tanh(reference_actor(observations[indices]))
                    behavior_errors = (
                        predicted_mean - expert_action
                    ).pow(2).mean(dim=-1)
                    behavior_loss = (
                        behavior_errors * minibatch_mask
                    ).sum() / active_count
                else:
                    behavior_loss = torch.zeros((), device=device)
                loss = (
                    policy_loss
                    + config.vf_coef * value_loss
                    - config.ent_coef * entropy_mean
                    + config.behavior_coef * behavior_loss
                )
            else:
                log_ratio = torch.zeros_like(new_log_probs)
                ratio = torch.ones_like(new_log_probs)
                policy_loss = torch.zeros((), device=device)
                entropy_mean = torch.zeros((), device=device)
                behavior_loss = torch.zeros((), device=device)
                loss = config.vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            # Clip actor and critic separately. Large critic targets otherwise
            # dominate a shared gradient norm and starve the policy update.
            if train_actor:
                nn.utils.clip_grad_norm_(
                    list(policy.actor.parameters()) + [policy.log_std],
                    config.max_grad_norm,
                )
            nn.utils.clip_grad_norm_(
                policy.critic.parameters(),
                config.max_grad_norm,
            )
            optimizer.step()

            with torch.no_grad():
                kl_values = (ratio - 1.0) - log_ratio
                approximate_kl = (
                    (kl_values * minibatch_mask).sum() / active_count
                ).item()
                clip_fraction = (
                    (
                        ((ratio - 1.0).abs() > config.clip_ratio).float()
                        * minibatch_mask
                    ).sum()
                    / active_count
                ).item()
            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            entropies.append(float(entropy_mean.item()))
            approximate_kls.append(float(approximate_kl))
            clip_fractions.append(float(clip_fraction))
            behavior_losses.append(float(behavior_loss.item()))

            if (
                train_actor
                and config.target_kl is not None
                and approximate_kl > config.target_kl
            ):
                stopped_early = True
                break
        if stopped_early:
            break

    return {
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "entropy": float(np.mean(entropies)),
        "approx_kl": float(np.mean(approximate_kls)),
        "clip_fraction": float(np.mean(clip_fractions)),
        "behavior_loss": float(np.mean(behavior_losses)),
        "stopped_early": float(stopped_early),
    }


def _collect_expert_dataset(
    scenario: Scenario,
    config: PPOConfig,
    *,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    env = AirCombatEnv(
        scenario,
        backend=config.backend,
        randomize=config.randomize,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    observation, _ = env.reset(seed=config.seed + 50_000)
    for _ in range(config.bc_steps):
        action = rule_action(env, observation)
        observations.append(observation.copy())
        actions.append(action.copy())
        next_observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            next_observation, _ = env.reset()
        observation = next_observation
    env.close()
    return (
        np.stack(observations).astype(np.float32),
        np.stack(actions).astype(np.float32),
    )


def _behavior_clone_actor(
    policy: ActorCritic,
    observations: np.ndarray,
    actions: np.ndarray,
    config: PPOConfig,
    device: torch.device,
    *,
    epochs: int | None = None,
    target_clip: float = 0.98,
) -> float:
    observation_tensor = torch.as_tensor(observations, dtype=torch.float32, device=device)
    # Invert tanh first so saturated expert actions still provide a useful gradient.
    if not 0.0 < target_clip < 1.0:
        raise ValueError("target_clip must lie strictly between zero and one")
    target_raw = torch.atanh(
        torch.as_tensor(actions, dtype=torch.float32, device=device).clamp(
            -target_clip, target_clip
        )
    )
    optimizer = torch.optim.Adam(
        policy.actor.parameters(),
        lr=config.bc_learning_rate,
    )
    dataset_size = observation_tensor.shape[0]
    batch_size = min(config.bc_batch_size, dataset_size)
    final_loss = 0.0
    for _ in range(epochs if epochs is not None else config.bc_epochs):
        permutation = torch.randperm(dataset_size, device=device)
        losses: list[float] = []
        for start in range(0, dataset_size, batch_size):
            indices = permutation[start : start + batch_size]
            prediction = policy.actor(observation_tensor[indices])
            loss = torch.nn.functional.mse_loss(prediction, target_raw[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        final_loss = float(np.mean(losses))
    return final_loss


def _collect_dagger_dataset(
    scenario: Scenario,
    config: PPOConfig,
    policy: ActorCritic,
    device: torch.device,
    *,
    seed: int,
    steps: int,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    env = AirCombatEnv(
        scenario,
        backend=config.backend,
        randomize=config.randomize,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    observation, _ = env.reset(seed=seed)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for _ in range(steps):
        with torch.no_grad():
            learner_action = (
                policy.act(
                    torch.as_tensor(
                        observation,
                        dtype=torch.float32,
                        device=device,
                    ),
                    deterministic=False,
                )[0]
                .cpu()
                .numpy()
            )
        expert_action = rule_action(env, observation)
        observations.append(observation.copy())
        actions.append(expert_action.copy())
        observation, _, terminated, truncated, _ = env.step(learner_action)
        if terminated or truncated:
            observation, _ = env.reset()
    env.close()
    return (
        np.stack(observations).astype(np.float32),
        np.stack(actions).astype(np.float32),
    )


def train_ppo(
    config: PPOConfig,
    output_dir: str | Path,
    *,
    scenario: Scenario | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> TrainResult:
    scenario = scenario or SCENARIOS["wvr"]
    if observation_mode not in {"privileged", "sensor"}:
        raise ValueError("observation_mode must be 'privileged' or 'sensor'.")
    set_global_seed(config.seed)
    device = torch.device(config.device)
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    envs = [
        AirCombatEnv(
            scenario,
            backend=config.backend,
            randomize=config.randomize,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        for _ in range(config.num_envs)
    ]
    initial_observations = []
    for env_index, env in enumerate(envs):
        observation, _ = env.reset(seed=config.seed + env_index)
        initial_observations.append(observation)
    current_observations = np.stack(initial_observations).astype(np.float32)

    observation_dim = envs[0].observation_space.shape[0]
    action_dim = envs[0].action_space.shape[0]
    policy = ActorCritic(
        observation_dim,
        action_dim,
        hidden_sizes=tuple(config.hidden_sizes),
    ).to(device)
    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=config.learning_rate,
        eps=1e-5,
    )

    pre_train_eval: dict[str, Any] | None = None
    bc_loss: float | None = None
    dagger_loss: float | None = None
    dagger_dataset_size = 0
    bc_completed = False
    reference_actor: nn.Module | None = None
    if config.bc_steps > 0 and config.bc_epochs > 0:
        bc_observations, bc_actions = _collect_expert_dataset(
            scenario,
            config,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        bc_loss = _behavior_clone_actor(
            policy,
            bc_observations,
            bc_actions,
            config,
            device,
        )
        aggregated_observations = bc_observations
        aggregated_actions = bc_actions
        for round_index in range(config.dagger_rounds):
            if config.dagger_steps <= 0 or config.dagger_epochs <= 0:
                break
            dagger_observations, dagger_actions = _collect_dagger_dataset(
                scenario,
                config,
                policy,
                device,
                seed=config.seed + 60_000 + round_index,
                steps=config.dagger_steps,
                observation_mode=observation_mode,
                sensor_config=sensor_config,
            )
            aggregated_observations = np.concatenate(
                [aggregated_observations, dagger_observations],
                axis=0,
            )
            aggregated_actions = np.concatenate(
                [aggregated_actions, dagger_actions],
                axis=0,
            )
            dagger_loss = _behavior_clone_actor(
                policy,
                aggregated_observations,
                aggregated_actions,
                config,
                device,
                epochs=config.dagger_epochs,
            )
        dagger_dataset_size = int(aggregated_observations.shape[0])
        pre_train_eval = evaluate_policy(
            policy,
            scenario,
            episodes=config.eval_episodes,
            backend=config.backend,
            randomize=config.randomize,
            seed=config.seed + 10_000,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        reference_actor = copy.deepcopy(policy.actor).to(device)
        reference_actor.eval()
        for parameter in reference_actor.parameters():
            parameter.requires_grad_(False)
        bc_completed = True

    config_payload = asdict(config)
    config_payload["observation_names"] = list(OBSERVATION_NAMES)
    config_payload["observation_mode"] = observation_mode
    config_payload["sensor_config"] = asdict(sensor_config or SensorConfig())
    (output_path / "config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )
    metrics_path = output_path / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    history: list[dict[str, Any]] = []
    latest_eval: dict[str, Any] | None = None
    best_eval_success = -1.0
    best_eval_return = float("-inf")
    best_env_steps: int | None = None
    best_checkpoint: Path | None = None
    metadata = {
        "config": asdict(config),
        "observation_names": list(OBSERVATION_NAMES),
        "observation_mode": observation_mode,
        "sensor_config": asdict(sensor_config or SensorConfig()),
    }
    if bc_completed:
        save_policy_checkpoint(
            checkpoint_dir / "post_bc.pt",
            policy,
            {**metadata, "stage": "post_bc"},
        )

    for iteration in range(1, iterations + 1):
        batch, current_observations, stats = _collect_rollout(
            envs,
            current_observations,
            policy,
            config,
            device,
        )
        train_actor = iteration > config.critic_warmup_iterations
        update_metrics = _ppo_update(
            policy,
            optimizer,
            batch,
            config,
            device,
            train_actor=train_actor,
            reference_actor=reference_actor,
        )
        env_steps = iteration * batch_size
        row: dict[str, Any] = {
            "iteration": iteration,
            "env_steps": env_steps,
            "train_actor": float(train_actor),
            **stats,
            **update_metrics,
        }

        should_evaluate = config.eval_interval > 0 and (
            iteration == iterations
            or env_steps % config.eval_interval < batch_size
        )
        if should_evaluate:
            latest_eval = evaluate_policy(
                policy,
                scenario,
                episodes=config.eval_episodes,
                backend=config.backend,
                randomize=config.randomize,
                seed=config.seed + 10_000,
                observation_mode=observation_mode,
                sensor_config=sensor_config,
            )
            row["eval"] = latest_eval
            if latest_eval["success_rate"] > best_eval_success or (
                latest_eval["success_rate"] == best_eval_success
                and latest_eval["mean_return"] > best_eval_return
            ):
                best_eval_success = latest_eval["success_rate"]
                best_eval_return = latest_eval["mean_return"]
                best_env_steps = env_steps
                best_checkpoint = checkpoint_dir / "best.pt"
                save_policy_checkpoint(
                    best_checkpoint,
                    policy,
                    {**metadata, "env_steps": env_steps, "stage": "best_eval"},
                )

        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if progress_callback is not None:
            progress_callback(row)

        if config.save_interval > 0 and (
            iteration == iterations
            or env_steps % config.save_interval < batch_size
        ):
            metadata["env_steps"] = env_steps
            save_policy_checkpoint(
                checkpoint_dir / f"checkpoint_{env_steps}.pt",
                policy,
                metadata,
            )

    final_checkpoint = checkpoint_dir / "latest.pt"
    metadata["env_steps"] = iterations * batch_size
    save_policy_checkpoint(final_checkpoint, policy, metadata)
    summary = {
        "config": asdict(config),
        "iterations": iterations,
        "env_steps": iterations * batch_size,
        "checkpoint": str(final_checkpoint),
        "bc_loss": bc_loss,
        "dagger_loss": dagger_loss,
        "dagger_dataset_size": dagger_dataset_size,
        "pre_train_eval": pre_train_eval,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
        "best_eval": {
            "success_rate": best_eval_success if best_eval_success >= 0.0 else None,
            "mean_return": best_eval_return if best_eval_success >= 0.0 else None,
            "env_steps": best_env_steps,
        },
        "last_metrics": history[-1] if history else None,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    for env in envs:
        env.close()
    return TrainResult(
        history=history,
        checkpoint_path=str(final_checkpoint),
        pre_train_eval=pre_train_eval,
        final_eval=latest_eval,
        env_steps=iterations * batch_size,
    )


def _run_evaluation(
    env: AirCombatEnv,
    action_fn: Callable[[AirCombatEnv, np.ndarray], np.ndarray],
    *,
    episodes: int,
    seed: int,
) -> dict[str, Any]:
    returns: list[float] = []
    lengths: list[int] = []
    reasons: dict[str, int] = {}
    final_ranges: list[float] = []
    final_angles: list[float] = []
    final_energy: list[float] = []

    for episode_index in range(episodes):
        observation, _ = env.reset(seed=seed + episode_index)
        total_reward = 0.0
        length = 0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        while not (terminated or truncated) and length < 500:
            action = action_fn(env, observation)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            length += 1

        returns.append(total_reward)
        lengths.append(length)
        reason = str(info.get("termination_reason"))
        reasons[reason] = reasons.get(reason, 0) + 1
        concepts = info.get("concepts", {})
        final_ranges.append(float(concepts.get("range_km", 0.0)))
        final_angles.append(float(concepts.get("angle_off_deg", 180.0)))
        final_energy.append(float(concepts.get("energy_advantage_m", 0.0)))

    return {
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(
            (
                reasons.get("gun_hit", 0)
                + reasons.get("gun_envelope_reached", 0)
            )
            / max(episodes, 1)
        ),
        "termination_counts": reasons,
        "mean_final_range_km": float(np.mean(final_ranges)),
        "mean_final_angle_off_deg": float(np.mean(final_angles)),
        "mean_final_energy_advantage_m": float(np.mean(final_energy)),
    }


def evaluate_policy(
    policy: ActorCritic,
    scenario: Scenario | None = None,
    *,
    episodes: int = 20,
    backend: str = "kinematic",
    randomize: bool = True,
    seed: int = 10_000,
    deterministic: bool = True,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    scenario = scenario or SCENARIOS["wvr"]
    if policy.observation_dim != len(OBSERVATION_NAMES):
        raise ValueError(
            "Checkpoint observation dimension "
            f"{policy.observation_dim} does not match current environment "
            f"dimension {len(OBSERVATION_NAMES)}. Retrain the checkpoint."
        )
    env = AirCombatEnv(
        scenario,
        backend=backend,
        randomize=randomize,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    device = next(policy.parameters()).device

    def action_fn(env: AirCombatEnv, observation: np.ndarray) -> np.ndarray:
        del env
        with torch.no_grad():
            action, _, _, _, _ = policy.act(
                torch.as_tensor(observation, dtype=torch.float32, device=device),
                deterministic=deterministic,
            )
        return action.cpu().numpy()

    try:
        return _run_evaluation(env, action_fn, episodes=episodes, seed=seed)
    finally:
        env.close()


def rule_action(env: AirCombatEnv, observation: np.ndarray) -> np.ndarray:
    del observation
    if env.observation_mode == "sensor":
        concepts = env.perceived_concepts()
        perceived_target = env.perceived_target()
        if concepts is None or perceived_target is None:
            return np.zeros(3, dtype=np.float32)
    else:
        concepts = env.world.concepts()
        perceived_target = env.world.target
    router = RuleBasedRouter(env.scenario.tactical)
    routing = router.route(concepts)
    proposal = SkillLibrary().propose(
        routing.selected_skill,
        concepts,
        env.world.own,
        perceived_target,
        env.scenario.mission,
        env.scenario.tactical,
    )
    own = env.world.own
    if proposal.target.flight_path_angle_rad is not None:
        desired_flight_path = proposal.target.flight_path_angle_rad
    else:
        altitude_error = proposal.target.altitude_m - own.altitude_m
        desired_climb = max(-80.0, min(80.0, 0.15 * altitude_error))
        desired_flight_path = math.asin(
            max(-0.45, min(0.45, desired_climb / max(own.speed_mps, 80.0)))
        )
    action = np.array(
        [
            wrap_angle(proposal.target.heading_rad - own.heading_rad)
            / env.max_heading_delta_rad,
            (desired_flight_path - own.pitch_rad) / env.max_flight_path_delta_rad,
            (proposal.target.speed_mps - own.speed_mps) / env.max_speed_delta_mps,
        ],
        dtype=np.float32,
    )
    return np.clip(action, -1.0, 1.0)


def evaluate_rule_baseline(
    scenario: Scenario | None = None,
    *,
    episodes: int = 20,
    backend: str = "kinematic",
    randomize: bool = True,
    seed: int = 10_000,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    scenario = scenario or SCENARIOS["wvr"]
    env = AirCombatEnv(
        scenario,
        backend=backend,
        randomize=randomize,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    env.action_space.seed(seed)
    try:
        return _run_evaluation(env, rule_action, episodes=episodes, seed=seed)
    finally:
        env.close()


def evaluate_random_baseline(
    scenario: Scenario | None = None,
    *,
    episodes: int = 20,
    backend: str = "kinematic",
    randomize: bool = True,
    seed: int = 10_000,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    scenario = scenario or SCENARIOS["wvr"]
    env = AirCombatEnv(
        scenario,
        backend=backend,
        randomize=randomize,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )

    def action_fn(env: AirCombatEnv, observation: np.ndarray) -> np.ndarray:
        del observation
        return env.action_space.sample()

    try:
        return _run_evaluation(env, action_fn, episodes=episodes, seed=seed)
    finally:
        env.close()

