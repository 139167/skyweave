"""BVR rule baselines, evaluation and PPO fine-tuning for the missile slice."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import torch
from torch import nn

from ..core.bvr import (
    BVRRulePilot,
    DEFAULT_FLIGHT_ACTION_FILTER_ALPHA,
    BVR_OBSERVATION_NAMES,
    BVRRewardConfig,
    BVREnv,
    SENSOR_BVR_OBSERVATION_NAMES,
)
from ..core.sensors import SensorConfig
from .policy import ActorCritic, load_policy_checkpoint, save_policy_checkpoint
from .ppo import (
    PPOConfig,
    RolloutBatch,
    _ppo_update,
    compute_gae,
    set_global_seed,
)


@dataclass
class BVRTrainResult:
    history: list[dict[str, Any]]
    checkpoint_path: str
    best_checkpoint_path: str | None
    pre_train_eval: dict[str, Any] | None
    final_eval: dict[str, Any] | None
    env_steps: int


class _BvrActor(Protocol):
    def act(
        self,
        env: BVREnv,
        observation: np.ndarray | None = None,
        *,
        deterministic: bool = True,
    ) -> np.ndarray: ...


def _new_episode_tally() -> dict[str, float]:
    return {
        "return": 0.0,
        "length": 0,
        "launches": 0,
        "hits": 0,
        "red_launches": 0,
        "red_hits": 0,
        "incoming_defeated": 0,
        "decoyed_incoming": 0,
        "own_missiles_decoyed": 0,
        "notches": 0,
        "guidance_losses": 0,
        "chaff_used": 0,
        "own_missiles_expired": 0,
    }


def _record_step(
    tally: dict[str, float],
    info: dict[str, Any],
    reward: float,
) -> None:
    tally["return"] += float(reward)
    tally["length"] += 1
    for event in info.get("missile_events", []):
        event_type = event.get("type")
        if event_type == "launch" and event.get("accepted"):
            if event.get("actor") == 0:
                tally["launches"] += 1
            elif event.get("actor") == 1:
                tally["red_launches"] += 1
        elif event_type == "hit":
            if event.get("actor") == 0:
                tally["hits"] += 1
            elif event.get("actor") == 1:
                tally["red_hits"] += 1
        elif event_type == "countermeasure":
            if event.get("actor") == 0 and event.get("accepted"):
                tally["chaff_used"] += 1
        elif event_type == "decoyed":
            if event.get("target") == 0:
                tally["decoyed_incoming"] += 1
            elif event.get("target") == 1:
                tally["own_missiles_decoyed"] += 1
        elif event_type == "guidance_lost":
            if event.get("target") == 0:
                tally["guidance_losses"] += 1
                if event.get("cause") == "notch":
                    tally["notches"] += 1
        elif event_type == "missile_expired":
            if event.get("target") == 0:
                tally["incoming_defeated"] += 1
            elif event.get("target") == 1:
                tally["own_missiles_expired"] += 1


def _tally_outcome(
    tally: dict[str, float],
    reason: str | None,
    *,
    final_range_km: float,
) -> dict[str, float]:
    outcome = dict(tally)
    outcome["win"] = float(reason in {"blue_win", "blue_win_red_altitude_loss"})
    outcome["death"] = float(
        reason
        in {
            "blue_shot_down",
            "blue_altitude_loss",
            "mutual_kill",
            "mutual_altitude_loss",
        }
    )
    outcome["wvr_transition"] = float(reason == "wvr_transition")
    outcome["timeout"] = float(reason == "timeout")
    outcome["final_range_km"] = float(final_range_km)
    outcome["termination_reason"] = str(reason)
    return outcome


def _aggregate_evaluations(
    outcomes: list[dict[str, float]],
) -> dict[str, Any]:
    episodes = len(outcomes)
    if episodes == 0:
        raise ValueError("evaluation requires at least one episode")
    launches = sum(item["launches"] for item in outcomes)
    hits = sum(item["hits"] for item in outcomes)
    red_launches = sum(item["red_launches"] for item in outcomes)
    red_hits = sum(item["red_hits"] for item in outcomes)
    termination_counts: dict[str, int] = {}
    for item in outcomes:
        reason = str(item["termination_reason"])
        termination_counts[reason] = termination_counts.get(reason, 0) + 1

    def mean(name: str) -> float:
        return float(np.mean([item[name] for item in outcomes]))

    return {
        "episodes": episodes,
        "win_rate": mean("win"),
        "death_rate": mean("death"),
        "survival_rate": 1.0 - mean("death"),
        "wvr_transition_rate": mean("wvr_transition"),
        "timeout_rate": mean("timeout"),
        "mean_return": mean("return"),
        "mean_length": mean("length"),
        "mean_final_range_km": mean("final_range_km"),
        "mean_launches": launches / episodes,
        "missile_hits": int(hits),
        "missile_hit_rate": float(hits / launches) if launches else 0.0,
        "red_mean_launches": red_launches / episodes,
        "red_missile_hits": int(red_hits),
        "red_missile_hit_rate": float(red_hits / red_launches)
        if red_launches
        else 0.0,
        "incoming_defeated_per_episode": mean("incoming_defeated"),
        "decoyed_incoming_per_episode": mean("decoyed_incoming"),
        "own_missiles_decoyed_per_episode": mean("own_missiles_decoyed"),
        "notches_per_episode": mean("notches"),
        "guidance_losses_per_episode": mean("guidance_losses"),
        "chaff_used_per_episode": mean("chaff_used"),
        "termination_counts": termination_counts,
    }


def _policy_action(
    policy: ActorCritic,
    observation: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        action = policy.act(
            torch.as_tensor(observation, dtype=torch.float32, device=device),
            deterministic=True,
        )[0]
    return action.cpu().numpy()


def _run_policy_episode(
    env: BVREnv,
    policy: ActorCritic | _BvrActor,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    observation, info = env.reset(seed=seed)
    tally = _new_episode_tally()
    while not env.done:
        if isinstance(policy, ActorCritic):
            action = _policy_action(policy, observation, device)
        else:
            action = policy.act(env, observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        _record_step(tally, info, reward)
        if terminated or truncated:
            break
    return _tally_outcome(
        tally,
        info.get("termination_reason"),
        final_range_km=float(info.get("range_km", 0.0)),
    )


def evaluate_bvr_policy(
    policy: ActorCritic,
    *,
    episodes: int = 100,
    seed: int = 10_000,
    randomize: bool = True,
    max_time_s: float = 360.0,
    reward_config: BVRRewardConfig | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    device = next(policy.parameters()).device
    policy.eval()
    env = BVREnv(
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
        reward_config=reward_config,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    outcomes = [
        _run_policy_episode(
            env,
            policy,
            seed=seed + episode,
            device=device,
        )
        for episode in range(episodes)
    ]
    return _aggregate_evaluations(outcomes)


def evaluate_bvr_rule(
    *,
    episodes: int = 100,
    seed: int = 10_000,
    randomize: bool = True,
    max_time_s: float = 360.0,
    reward_config: BVRRewardConfig | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    env = BVREnv(
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
        reward_config=reward_config,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )

    class _Rule:
        def __init__(self) -> None:
            self.pilot = BVRRulePilot()

        def act(self, active_env: BVREnv, observation=None, *, deterministic=True):
            del observation, deterministic
            return self.pilot.action(active_env, 0)

    policy = _Rule()
    outcomes = [
        _run_policy_episode(
            env,
            policy,
            seed=seed + episode,
            device=torch.device("cpu"),
        )
        for episode in range(episodes)
    ]
    return _aggregate_evaluations(outcomes)


def evaluate_bvr_random(
    *,
    episodes: int = 100,
    seed: int = 10_000,
    randomize: bool = True,
    max_time_s: float = 360.0,
    reward_config: BVRRewardConfig | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    env = BVREnv(
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
        reward_config=reward_config,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    rng = np.random.default_rng(seed + 91_337)
    outcomes: list[dict[str, float]] = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        tally = _new_episode_tally()
        while not env.done:
            action = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            observation, reward, terminated, truncated, info = env.step(action)
            _record_step(tally, info, reward)
            if terminated or truncated:
                break
        outcomes.append(
            _tally_outcome(
                tally,
                info.get("termination_reason"),
                final_range_km=float(info.get("range_km", 0.0)),
            )
        )
    return _aggregate_evaluations(outcomes)


def _collect_rule_dataset(
    *,
    steps: int,
    seed: int,
    randomize: bool,
    reward_config: BVRRewardConfig | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    env = BVREnv(
        seed=seed,
        randomize=randomize,
        reward_config=reward_config,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    observation, _ = env.reset(seed=seed)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for _ in range(steps):
        action = env.rule_action(0)
        observations.append(np.array(observation, dtype=np.float32, copy=True))
        actions.append(np.array(action, dtype=np.float32, copy=True))
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset()
    return np.stack(observations), np.stack(actions)


def _behavior_clone_bvr(
    policy: ActorCritic,
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> float:
    observation_tensor = torch.as_tensor(
        observations,
        dtype=torch.float32,
        device=device,
    )
    target_raw = torch.atanh(
        torch.as_tensor(actions, dtype=torch.float32, device=device).clamp(
            -0.98,
            0.98,
        )
    )
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=learning_rate)
    dataset_size = observation_tensor.shape[0]
    actual_batch = min(batch_size, dataset_size)
    # The weapon command is discrete at +/-0.5 despite continuous regression.
    # Give it a stronger vote so tiny raw-output errors cannot flip defense or
    # launch decisions near the boundary.
    action_weights = torch.tensor(
        [1.0, 1.0, 1.0, 8.0],
        dtype=torch.float32,
        device=device,
    )
    final_loss = 0.0
    for _ in range(epochs):
        permutation = torch.randperm(dataset_size, device=device)
        losses: list[float] = []
        for start in range(0, dataset_size, actual_batch):
            indices = permutation[start : start + actual_batch]
            prediction = policy.actor(observation_tensor[indices])
            loss = (
                (prediction - target_raw[indices]).pow(2) * action_weights
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        final_loss = float(np.mean(losses))
    return final_loss


def _collect_dagger_dataset(
    *,
    steps: int,
    seed: int,
    randomize: bool,
    policy: ActorCritic,
    device: torch.device,
    reward_config: BVRRewardConfig | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    env = BVREnv(
        seed=seed,
        randomize=randomize,
        reward_config=reward_config,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    observation, _ = env.reset(seed=seed)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for _ in range(steps):
        learner_action = _policy_action(policy, observation, device)
        expert_action = env.rule_action(0)
        observations.append(np.array(observation, dtype=np.float32, copy=True))
        actions.append(np.array(expert_action, dtype=np.float32, copy=True))
        observation, _, terminated, truncated, _ = env.step(learner_action)
        if terminated or truncated:
            observation, _ = env.reset()
    return np.stack(observations), np.stack(actions)


def _collect_bvr_rollout(
    envs: list[BVREnv],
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
    tallies = [_new_episode_tally() for _ in range(num_envs)]
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_success: list[float] = []
    completed_outcomes: list[dict[str, float]] = []

    for t in range(steps):
        observations[t] = current_observations
        observation_tensor = torch.as_tensor(
            current_observations,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            env_action, raw_action, log_prob, _, value = policy.act(
                observation_tensor
            )
        actions_np = env_action.cpu().numpy()
        raw_actions[t] = raw_action.cpu().numpy()
        log_probs[t] = log_prob.cpu().numpy()
        values[t] = value.cpu().numpy()

        next_observations = np.empty_like(current_observations)
        for env_index, env in enumerate(envs):
            obs_i, reward, terminated, truncated, info = env.step(
                actions_np[env_index]
            )
            done = terminated or truncated
            rewards[t, env_index] = float(reward)
            dones[t, env_index] = float(done)
            episode_returns[env_index] += float(reward)
            episode_lengths[env_index] += 1
            _record_step(tallies[env_index], info, reward)
            if done:
                outcome = _tally_outcome(
                    tallies[env_index],
                    info.get("termination_reason"),
                    final_range_km=float(info.get("range_km", 0.0)),
                )
                completed_outcomes.append(outcome)
                completed_returns.append(float(outcome["return"]))
                completed_lengths.append(int(outcome["length"]))
                completed_success.append(float(outcome["win"]))
                obs_i, _ = env.reset()
                episode_returns[env_index] = 0.0
                episode_lengths[env_index] = 0
                tallies[env_index] = _new_episode_tally()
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
    stats: dict[str, float] = {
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
    if completed_outcomes:
        aggregate = _aggregate_evaluations(completed_outcomes)
        stats.update(
            {
                "rollout_launch_rate": float(aggregate["mean_launches"]),
                "rollout_missile_hit_rate": float(
                    aggregate["missile_hit_rate"]
                ),
                "rollout_wvr_transition_rate": float(
                    aggregate["wvr_transition_rate"]
                ),
                "rollout_timeout_rate": float(aggregate["timeout_rate"]),
            }
        )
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


def train_bvr(
    config: PPOConfig,
    output_dir: str | Path,
    *,
    init_checkpoint: str | Path | None = None,
    bc_steps: int = 8192,
    bc_epochs: int = 60,
    dagger_rounds: int = 1,
    dagger_steps: int = 4096,
    dagger_epochs: int = 20,
    init_action_std: float | None = 0.12,
    reward_config: BVRRewardConfig | None = None,
    observation_mode: str = "privileged",
    sensor_config: SensorConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> BVRTrainResult:
    """Warm-start from the interpretable rule pilot, then fine-tune with PPO."""
    set_global_seed(config.seed)
    device = torch.device(config.device)
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if observation_mode not in {"privileged", "sensor"}:
        raise ValueError("observation_mode must be 'privileged' or 'sensor'.")
    observation_names = (
        SENSOR_BVR_OBSERVATION_NAMES
        if observation_mode == "sensor"
        else BVR_OBSERVATION_NAMES
    )
    observation_dim = len(observation_names)
    action_dim = 4
    resolved_reward_config = reward_config or BVRRewardConfig()
    policy = ActorCritic(
        observation_dim,
        action_dim,
        hidden_sizes=tuple(config.hidden_sizes),
    ).to(device)
    loaded_reference_actor: nn.Module | None = None
    if init_checkpoint is not None:
        source, source_metadata = load_policy_checkpoint(init_checkpoint)
        source_mode = source_metadata.get("observation_mode", "privileged")
        if source_mode != observation_mode:
            raise ValueError(
                f"Cannot initialize {observation_mode} BVR policy from "
                f"{source_mode} checkpoint {init_checkpoint}."
            )
        if (
            source.observation_dim != observation_dim
            or source.action_dim != action_dim
        ):
            raise ValueError(
                "BVR init checkpoint must have observation_dim="
                f"{observation_dim} and action_dim={action_dim}."
            )
        policy.load_state_dict(source.state_dict())
        loaded_reference_actor = copy.deepcopy(policy.actor).to(device)
        loaded_reference_actor.eval()
        for parameter in loaded_reference_actor.parameters():
            parameter.requires_grad_(False)
    if init_action_std is not None:
        if init_action_std <= 0.0:
            raise ValueError("init_action_std must be positive.")
        with torch.no_grad():
            policy.log_std.fill_(float(np.log(init_action_std)))

    bc_loss: float | None = None
    dagger_loss: float | None = None
    reference_actor: nn.Module | None = None
    bc_completed = False
    if bc_steps > 0 and bc_epochs > 0:
        dataset_obs, dataset_actions = _collect_rule_dataset(
            steps=bc_steps,
            seed=config.seed + 50_000,
            randomize=config.randomize,
            reward_config=resolved_reward_config,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        bc_loss = _behavior_clone_bvr(
            policy,
            dataset_obs,
            dataset_actions,
            epochs=bc_epochs,
            batch_size=config.bc_batch_size,
            learning_rate=config.bc_learning_rate,
            device=device,
        )
        aggregated_obs = dataset_obs
        aggregated_actions = dataset_actions
        for round_index in range(dagger_rounds):
            if dagger_steps <= 0 or dagger_epochs <= 0:
                break
            dagger_obs, dagger_actions = _collect_dagger_dataset(
                steps=dagger_steps,
                seed=config.seed + 60_000 + round_index,
                randomize=config.randomize,
                policy=policy,
                device=device,
                reward_config=resolved_reward_config,
                observation_mode=observation_mode,
                sensor_config=sensor_config,
            )
            aggregated_obs = np.concatenate(
                [aggregated_obs, dagger_obs],
                axis=0,
            )
            aggregated_actions = np.concatenate(
                [aggregated_actions, dagger_actions],
                axis=0,
            )
            dagger_loss = _behavior_clone_bvr(
                policy,
                aggregated_obs,
                aggregated_actions,
                epochs=dagger_epochs,
                batch_size=config.bc_batch_size,
                learning_rate=config.bc_learning_rate,
                device=device,
            )
        reference_actor = copy.deepcopy(policy.actor).to(device)
        reference_actor.eval()
        for parameter in reference_actor.parameters():
            parameter.requires_grad_(False)
        bc_completed = True
    elif loaded_reference_actor is not None:
        # Fine-tuning a preserved BC/DAgger stage: use it as the behavior
        # prior instead of dropping config.behavior_coef when BC is skipped.
        reference_actor = loaded_reference_actor

    reward_config = resolved_reward_config
    config_payload = asdict(config)
    config_payload.update(
        {
            "observation_names": list(observation_names),
            "observation_mode": observation_mode,
            "flight_action_filter_alpha": DEFAULT_FLIGHT_ACTION_FILTER_ALPHA,
            "sensor_config": asdict(sensor_config or SensorConfig()),
            "action_dim": action_dim,
            "bc_steps": bc_steps,
            "bc_epochs": bc_epochs,
            "dagger_rounds": dagger_rounds,
            "dagger_steps": dagger_steps,
            "dagger_epochs": dagger_epochs,
            "init_action_std": init_action_std,
            "init_checkpoint": (
                str(init_checkpoint) if init_checkpoint is not None else None
            ),
            "bvr_reward": asdict(reward_config),
        }
    )
    (output_path / "config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )
    metrics_path = output_path / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    metadata = {
        "observation_names": list(observation_names),
        "observation_mode": observation_mode,
        "flight_action_filter_alpha": DEFAULT_FLIGHT_ACTION_FILTER_ALPHA,
        "sensor_config": asdict(sensor_config or SensorConfig()),
        "action_dim": action_dim,
        "bvr_reward": asdict(reward_config),
        "config": asdict(config),
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
    }
    if bc_completed:
        save_policy_checkpoint(
            checkpoint_dir / "post_bc.pt",
            policy,
            {
                **metadata,
                "stage": "post_bc",
                "env_steps": 0,
            },
        )

    pre_train_eval = (
        evaluate_bvr_policy(
            policy,
            episodes=config.eval_episodes,
            seed=config.seed + 10_000,
            randomize=config.randomize,
            reward_config=resolved_reward_config,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        if bc_completed
        else None
    )

    envs = [
        BVREnv(
            seed=config.seed + env_index,
            randomize=config.randomize,
            reward_config=resolved_reward_config,
            observation_mode=observation_mode,
            sensor_config=sensor_config,
        )
        for env_index in range(config.num_envs)
    ]
    observations = []
    for env_index, env in enumerate(envs):
        observation, _ = env.reset(seed=config.seed + env_index)
        observations.append(observation)
    current_observations = np.stack(observations).astype(np.float32)

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=config.learning_rate,
        eps=1e-5,
    )
    history: list[dict[str, Any]] = []
    best_win = -1.0
    best_hit_rate = -1.0
    best_return = float("-inf")
    selection_metric = (
        "continuation_return"
        if resolved_reward_config.wvr_transition_bonus > 1.0
        else "bvr_win"
    )
    best_checkpoint: Path | None = None
    latest_eval: dict[str, Any] | None = None

    for iteration in range(1, iterations + 1):
        batch, current_observations, stats = _collect_bvr_rollout(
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
            reference_actor=reference_actor if config.behavior_coef > 0 else None,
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
            latest_eval = evaluate_bvr_policy(
                policy,
                episodes=config.eval_episodes,
                seed=config.seed + 10_000,
                randomize=config.randomize,
                reward_config=resolved_reward_config,
                observation_mode=observation_mode,
                sensor_config=sensor_config,
            )
            row["eval"] = latest_eval
            win = float(latest_eval["win_rate"])
            hit_rate = float(latest_eval["missile_hit_rate"])
            mean_return = float(latest_eval["mean_return"])
            if selection_metric == "continuation_return":
                is_better = (mean_return, win, hit_rate) > (
                    best_return,
                    best_win,
                    best_hit_rate,
                )
            else:
                is_better = (win, hit_rate, mean_return) > (
                    best_win,
                    best_hit_rate,
                    best_return,
                )
            if is_better:
                best_win = win
                best_hit_rate = hit_rate
                best_return = mean_return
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
            save_policy_checkpoint(
                checkpoint_dir / f"checkpoint_{env_steps}.pt",
                policy,
                {**metadata, "env_steps": env_steps},
            )

    final_checkpoint = checkpoint_dir / "latest.pt"
    save_policy_checkpoint(
        final_checkpoint,
        policy,
        {**metadata, "env_steps": iterations * batch_size, "stage": "latest"},
    )
    final_eval = evaluate_bvr_policy(
        policy,
        episodes=config.eval_episodes,
        seed=config.seed + 10_000,
        randomize=config.randomize,
        reward_config=resolved_reward_config,
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    summary = {
        "env_steps": iterations * batch_size,
        "bc_loss": bc_loss,
        "dagger_loss": dagger_loss,
        "bc_completed": bc_completed,
        "selection_metric": selection_metric,
        "final_eval": final_eval,
        "checkpoint_path": str(final_checkpoint),
        "best_checkpoint_path": (
            str(best_checkpoint) if best_checkpoint is not None else None
        ),
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return BVRTrainResult(
        history=history,
        checkpoint_path=str(final_checkpoint),
        best_checkpoint_path=(
            str(best_checkpoint) if best_checkpoint is not None else None
        ),
        pre_train_eval=pre_train_eval,
        final_eval=final_eval,
        env_steps=iterations * batch_size,
    )

