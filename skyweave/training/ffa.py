"""FFA evaluation and PPO fine-tuning for a warm-started WVR policy."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn

from ..core.ffa import (
    FFAEnv,
    FFA_OBSERVATION_NAMES,
    FFARewardConfig,
    get_ffa_reward_config,
)
from ..core.gym_env import OBSERVATION_NAMES
from .policy import (
    ActorCritic,
    ResidualActor,
    initialize_policy_from_checkpoint,
    load_policy_checkpoint,
    save_policy_checkpoint,
)
from .ppo import (
    PPOConfig,
    RolloutBatch,
    _collect_rollout,
    _ppo_update,
    compute_gae,
    set_global_seed,
)


@dataclass
class FFATrainResult:
    history: list[dict[str, Any]]
    checkpoint_path: str
    best_checkpoint_path: str | None
    pre_train_eval: dict[str, Any] | None
    final_eval: dict[str, Any] | None
    env_steps: int


class FFASelfPlayEnv:
    """Single-learner view whose opponents mix a frozen policy league and rules.

    Each opponent independently samples either one policy from the current
    historical snapshot league or an interpretable rule pilot at reset. The
    chosen policy object is retained for that episode, so adding snapshots to
    the league does not change an ongoing fight.
    """

    def __init__(
        self,
        env: FFAEnv,
        opponent_policy: ActorCritic | Sequence[ActorCritic],
        *,
        selfplay_fraction: float,
        seed: int,
    ) -> None:
        if not 0.0 <= selfplay_fraction <= 1.0:
            raise ValueError("selfplay_fraction must lie in [0, 1].")
        self.env = env
        if isinstance(opponent_policy, ActorCritic):
            self.opponent_policies = [opponent_policy]
        else:
            self.opponent_policies = list(opponent_policy)
        if not self.opponent_policies:
            raise ValueError("FFASelfPlayEnv requires at least one policy opponent.")
        self.opponent_policy = self.opponent_policies[0]
        self.selfplay_fraction = float(selfplay_fraction)
        self.rng = np.random.default_rng(seed)
        self.use_policy = np.zeros(env.n_agents, dtype=bool)
        self.active_opponents: list[ActorCritic | None] = [
            None
        ] * env.n_agents
        self.action_space = env.action_space
        self.observation_space = env.observation_space

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng(seed + 1_000_003)
        self.use_policy[:] = False
        self.active_opponents = [None] * self.env.n_agents
        for index in range(1, self.env.n_agents):
            if self.rng.random() < self.selfplay_fraction:
                policy_index = int(self.rng.integers(len(self.opponent_policies)))
                self.use_policy[index] = True
                self.active_opponents[index] = self.opponent_policies[policy_index]
        self.use_policy[0] = False
        return observation, info

    def step(self, action: np.ndarray):
        all_observations = self.env.agent_observations()
        actions = np.zeros((self.env.n_agents, 3), dtype=np.float32)
        actions[0] = np.asarray(action, dtype=np.float32)
        grouped_indices: dict[int, list[int]] = {}
        policies_by_id: dict[int, ActorCritic] = {}
        for index in range(1, self.env.n_agents):
            if not self.env.alive_mask[index]:
                continue
            policy_opponent = self.active_opponents[index]
            if policy_opponent is None:
                continue
            key = id(policy_opponent)
            grouped_indices.setdefault(key, []).append(index)
            policies_by_id[key] = policy_opponent

        for key, policy_indices in grouped_indices.items():
            policy_opponent = policies_by_id[key]
            device = next(policy_opponent.parameters()).device
            observation_tensor = torch.as_tensor(
                all_observations[policy_indices],
                dtype=torch.float32,
                device=device,
            )
            with torch.no_grad():
                policy_actions = policy_opponent.act(
                    observation_tensor,
                    deterministic=True,
                )[0]
            actions[policy_indices] = policy_actions.cpu().numpy()

        for index in range(1, self.env.n_agents):
            if (
                self.env.alive_mask[index]
                and self.active_opponents[index] is None
            ):
                actions[index] = self.env.rule_action_for(index)

        observations, rewards, terminated, truncated, info = self.env.step_all(
            actions
        )
        return (
            observations[0],
            float(rewards[0]),
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        self.env.close()


def _load_league_policy(
    path: str | Path,
    *,
    observation_dim: int,
    action_dim: int,
    hidden_sizes: tuple[int, ...],
    device: torch.device,
) -> ActorCritic:
    """Load a frozen league opponent compatible with the active observation."""
    source, _ = load_policy_checkpoint(path)
    wrap_residual = isinstance(source.actor, ResidualActor)
    policy = ActorCritic(
        observation_dim,
        action_dim,
        hidden_sizes=hidden_sizes,
    ).to(device)
    initialize_policy_from_checkpoint(
        policy,
        path,
        residual_start=len(OBSERVATION_NAMES),
        wrap_residual=wrap_residual,
    )
    policy.to(device)
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def _collect_fleet_rollout(
    envs: list[FFAEnv],
    current_observations: np.ndarray,
    policy: ActorCritic,
    config: PPOConfig,
    device: torch.device,
) -> tuple[RolloutBatch, np.ndarray, dict[str, float]]:
    """Collect simultaneous shared-policy transitions for every fleet agent."""
    if not envs:
        raise ValueError("fleet rollout requires at least one environment.")
    num_envs = len(envs)
    n_agents = envs[0].n_agents
    if any(env.n_agents != n_agents for env in envs):
        raise ValueError("All fleet environments must use the same n_agents.")
    streams = num_envs * n_agents
    steps = config.rollout_steps
    observation_dim = current_observations.shape[-1]
    action_dim = envs[0].action_space.shape[0]

    observations = np.zeros(
        (steps, streams, observation_dim),
        dtype=np.float32,
    )
    raw_actions = np.zeros((steps, streams, action_dim), dtype=np.float32)
    log_probs = np.zeros((steps, streams), dtype=np.float32)
    values = np.zeros((steps, streams), dtype=np.float32)
    rewards = np.zeros((steps, streams), dtype=np.float32)
    dones = np.zeros((steps, streams), dtype=np.float32)
    masks = np.zeros((steps, streams), dtype=np.float32)

    episode_returns = np.zeros((num_envs, n_agents), dtype=np.float64)
    episode_lengths = np.zeros(num_envs, dtype=np.int64)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_success: list[float] = []
    active_reward_sum = 0.0
    active_reward_count = 0

    current = np.asarray(current_observations, dtype=np.float32).copy()
    for t in range(steps):
        current_alive = np.stack(
            [env.alive_mask.copy() for env in envs]
        ).astype(bool)
        flat_observations = current.reshape(streams, observation_dim)
        observations[t] = flat_observations
        observation_tensor = torch.as_tensor(
            flat_observations,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            env_action, raw_action, log_prob, _, value = policy.act(
                observation_tensor
            )
        env_actions_np = env_action.cpu().numpy().reshape(
            num_envs,
            n_agents,
            action_dim,
        )
        raw_actions[t] = raw_action.cpu().numpy()
        log_probs[t] = log_prob.cpu().numpy()
        values[t] = value.cpu().numpy()
        masks[t] = current_alive.reshape(streams).astype(np.float32)

        for env_index, env in enumerate(envs):
            next_obs, reward_vector, terminated, truncated, info = env.step_all(
                env_actions_np[env_index]
            )
            alive_after = env.alive_mask.copy()
            done_env = bool(terminated or truncated)
            start = env_index * n_agents
            end = start + n_agents
            rewards[t, start:end] = reward_vector
            dones[t, start:end] = (
                (~alive_after) | done_env | (~current_alive[env_index])
            ).astype(np.float32)
            episode_returns[env_index] += reward_vector
            episode_lengths[env_index] += 1
            active = current_alive[env_index]
            active_reward_sum += float(reward_vector[active].sum())
            active_reward_count += int(active.sum())

            if done_env:
                completed_returns.append(
                    float(episode_returns[env_index].mean())
                )
                completed_lengths.append(int(episode_lengths[env_index]))
                completed_success.append(
                    float(info.get("termination_reason") != "ffa_timeout")
                )
                env.reset()
                next_obs = env.agent_observations()
                episode_returns[env_index] = 0.0
                episode_lengths[env_index] = 0
            current[env_index] = next_obs.astype(np.float32)

    final_observations = current.reshape(streams, observation_dim)
    with torch.no_grad():
        last_values = (
            policy.value(
                torch.as_tensor(
                    final_observations,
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
            else float(episode_returns.mean())
        ),
        "mean_episode_length": (
            float(np.mean(completed_lengths))
            if completed_lengths
            else float(episode_lengths.mean())
        ),
        "success_rate": (
            float(np.mean(completed_success)) if completed_success else 0.0
        ),
        "completed_episodes": float(len(completed_returns)),
        "mean_step_reward": (
            active_reward_sum / max(active_reward_count, 1)
        ),
        "agent_transitions": float(steps * streams),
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
            mask=masks,
        ),
        current,
        stats,
    )


def _evaluate_ffa(
    *,
    action_fn: Callable[[FFAEnv, np.ndarray], np.ndarray],
    episodes: int,
    seed: int,
    n_agents: int,
    control_mode: str = "heading",
    turn_rate_gain: float = 1.0,
    target_selection_mode: str = "nearest",
    reward_mode: str = "combat",
) -> dict[str, Any]:
    env = FFAEnv(
        n_agents=n_agents,
        seed=seed,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_config=get_ffa_reward_config(reward_mode),
    )
    env.action_space.seed(seed)
    returns: list[float] = []
    lengths: list[int] = []
    wins = 0
    kills: list[float] = []
    deaths = 0
    reasons: dict[str, int] = {}
    final_health: list[float] = []
    damage_dealt: list[float] = []
    survivors: list[float] = []
    gun_solution_steps = 0
    observation_steps = 0
    shots_fired = 0
    shots_hit = 0

    for episode_index in range(episodes):
        observation, info = env.reset(seed=seed + episode_index)
        total_reward = 0.0
        length = 0
        terminated = False
        truncated = False
        while not (terminated or truncated) and length < 1000:
            action = np.asarray(action_fn(env, observation), dtype=np.float32)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            length += 1
            concepts = info.get("concepts") or {}
            if concepts:
                observation_steps += 1
                gun_solution_steps += int(bool(concepts.get("gun_solution_ready")))
            gun_event = info.get("gun_event")
            if gun_event is not None:
                shots_fired += int(bool(gun_event.get("fired")))
                shots_hit += int(bool(gun_event.get("hit")))

        returns.append(total_reward)
        lengths.append(length)
        reason = str(info.get("termination_reason"))
        reasons[reason] = reasons.get(reason, 0) + 1
        if reason == "ffa_win":
            wins += 1
        if not bool(info["alive_mask"][0]):
            deaths += 1
        kills.append(float(info["kills"][0]))
        final_health.append(float(info["health"][0]))
        damage_dealt.append(float(info["damage_dealt"][0]))
        survivors.append(float(info["alive_mask"][0]))

    return {
        "episodes": episodes,
        "n_agents": n_agents,
        "win_rate": wins / max(episodes, 1),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "mean_kills": float(np.mean(kills)),
        "death_rate": deaths / max(episodes, 1),
        "survival_rate": float(np.mean(survivors)),
        "mean_final_health": float(np.mean(final_health)),
        "mean_damage_dealt": float(np.mean(damage_dealt)),
        "gun_solution_step_rate": gun_solution_steps / max(observation_steps, 1),
        "shots_fired": shots_fired,
        "shots_hit": shots_hit,
        "shot_hit_rate": shots_hit / max(shots_fired, 1),
        "termination_counts": reasons,
    }


def evaluate_ffa_policy(
    policy: ActorCritic,
    *,
    episodes: int = 100,
    seed: int = 10_000,
    n_agents: int = 4,
    deterministic: bool = True,
    control_mode: str = "heading",
    turn_rate_gain: float = 1.0,
    target_selection_mode: str = "nearest",
    reward_mode: str = "combat",
) -> dict[str, Any]:
    device = next(policy.parameters()).device

    def action_fn(env: FFAEnv, observation: np.ndarray) -> np.ndarray:
        del env
        with torch.no_grad():
            action = policy.act(
                torch.as_tensor(observation, dtype=torch.float32, device=device),
                deterministic=deterministic,
            )[0]
        return action.cpu().numpy()

    return _evaluate_ffa(
        action_fn=action_fn,
        episodes=episodes,
        seed=seed,
        n_agents=n_agents,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_mode=reward_mode,
    )


def evaluate_ffa_rule(
    *,
    episodes: int = 100,
    seed: int = 10_000,
    n_agents: int = 4,
    control_mode: str = "heading",
    turn_rate_gain: float = 1.0,
    target_selection_mode: str = "nearest",
    reward_mode: str = "combat",
) -> dict[str, Any]:
    def action_fn(env: FFAEnv, observation: np.ndarray) -> np.ndarray:
        del observation
        return env.rule_ego_action()

    return _evaluate_ffa(
        action_fn=action_fn,
        episodes=episodes,
        seed=seed,
        n_agents=n_agents,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_mode=reward_mode,
    )


def evaluate_ffa_random(
    *,
    episodes: int = 100,
    seed: int = 10_000,
    n_agents: int = 4,
    control_mode: str = "heading",
    turn_rate_gain: float = 1.0,
    target_selection_mode: str = "nearest",
    reward_mode: str = "combat",
) -> dict[str, Any]:
    def action_fn(env: FFAEnv, observation: np.ndarray) -> np.ndarray:
        del observation
        return env.action_space.sample()

    return _evaluate_ffa(
        action_fn=action_fn,
        episodes=episodes,
        seed=seed,
        n_agents=n_agents,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_mode=reward_mode,
    )


def train_ffa(
    config: PPOConfig,
    output_dir: str | Path,
    *,
    n_agents: int = 4,
    init_checkpoint: str | Path | None = None,
    init_action_std: float | None = 0.08,
    selfplay_fraction: float = 0.0,
    snapshot_interval: int = 20,
    duel_fraction: float = 0.0,
    residual_actor: bool = False,
    opponent_load_factor_range: tuple[float, float] = (7.0, 7.0),
    control_mode: str = "heading",
    turn_rate_gain: float = 1.0,
    fleet_selfplay: bool = False,
    target_selection_mode: str = "nearest",
    reward_mode: str = "combat",
    league_checkpoints: Sequence[str | Path] | None = None,
    league_size: int = 8,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> FFATrainResult:
    """Fine-tune one learned ego against independent FFA opponents.

    The shared actor observes the 68-dim FFA observation. Opponents are
    independent rule pilots by default; ``selfplay_fraction`` mixes in policy
    snapshots, while ``fleet_selfplay`` drives every aircraft with the same
    learner in a true multi-agent rollout. With ``residual_actor``, the
    pretrained 1v1 actor is frozen and only a small FFA-context residual head
    is trained, preserving the established BFM controller.
    """
    set_global_seed(config.seed)
    if not 0.0 <= duel_fraction <= 1.0:
        raise ValueError("duel_fraction must lie in [0, 1].")
    if fleet_selfplay and duel_fraction > 0.0:
        raise ValueError("fleet_selfplay requires duel_fraction=0.")
    if league_size < 1:
        raise ValueError("league_size must be at least 1.")
    league_checkpoint_paths = [str(path) for path in (league_checkpoints or [])]
    device = torch.device(config.device)
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    observation_dim = len(FFA_OBSERVATION_NAMES)
    action_dim = 3
    reward_config = get_ffa_reward_config(reward_mode)
    policy = ActorCritic(
        observation_dim,
        action_dim,
        hidden_sizes=tuple(config.hidden_sizes),
    ).to(device)
    reference_actor: nn.Module | None = None
    if init_checkpoint is not None:
        initialize_policy_from_checkpoint(
            policy,
            init_checkpoint,
            residual_start=len(OBSERVATION_NAMES),
            wrap_residual=residual_actor,
        )
        reference_base = (
            policy.actor.base_actor if residual_actor else policy.actor
        )
        reference_actor = copy.deepcopy(reference_base).to(device)
        reference_actor.eval()
        for parameter in reference_actor.parameters():
            parameter.requires_grad_(False)
    if init_action_std is not None:
        if init_action_std <= 0.0:
            raise ValueError("init_action_std must be positive.")
        with torch.no_grad():
            policy.log_std.fill_(math.log(float(init_action_std)))
    if residual_actor and not isinstance(policy.actor, ResidualActor):
        if init_checkpoint is None:
            raise ValueError("residual_actor requires init_checkpoint.")
        policy.actor = ResidualActor(
            policy.actor,
            residual_start=len(OBSERVATION_NAMES),
            observation_dim=observation_dim,
            action_dim=action_dim,
        ).to(device)

    duel_envs = int(round(config.num_envs * duel_fraction))
    raw_envs = [
        FFAEnv(
            n_agents=2 if env_index < duel_envs else n_agents,
            seed=config.seed + env_index,
            start_mode="turning_duel" if env_index < duel_envs else "merge",
            opponent_load_factor_range=opponent_load_factor_range,
            control_mode=control_mode,
            turn_rate_gain=turn_rate_gain,
            termination_mode="last_alive" if fleet_selfplay else "learner",
            target_selection_mode=target_selection_mode,
            reward_config=reward_config,
        )
        for env_index in range(config.num_envs)
    ]
    league_policies: list[ActorCritic] | None = None
    if selfplay_fraction > 0.0 and not fleet_selfplay:
        initial_snapshot = copy.deepcopy(policy).to(device)
        initial_snapshot.eval()
        for parameter in initial_snapshot.parameters():
            parameter.requires_grad_(False)
        league_policies = [initial_snapshot]
        for checkpoint_path in league_checkpoint_paths:
            league_policies.append(
                _load_league_policy(
                    checkpoint_path,
                    observation_dim=observation_dim,
                    action_dim=action_dim,
                    hidden_sizes=tuple(config.hidden_sizes),
                    device=device,
                )
            )
        league_policies = league_policies[:league_size]
        envs: list[Any] = [
            FFASelfPlayEnv(
                env,
                league_policies,
                selfplay_fraction=selfplay_fraction,
                seed=config.seed + env_index,
            )
            for env_index, env in enumerate(raw_envs)
        ]
    else:
        envs = list(raw_envs)

    initial_observations = []
    for env_index, env in enumerate(envs):
        observation, _ = env.reset(seed=config.seed + env_index)
        if fleet_selfplay:
            observation = env.agent_observations()
        initial_observations.append(observation)
    current_observations = np.stack(initial_observations).astype(np.float32)

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=config.learning_rate,
        eps=1e-5,
    )

    config_payload = asdict(config)
    config_payload["observation_names"] = list(FFA_OBSERVATION_NAMES)
    config_payload["n_agents"] = n_agents
    config_payload["init_checkpoint"] = (
        str(init_checkpoint) if init_checkpoint is not None else None
    )
    config_payload["init_action_std"] = init_action_std
    config_payload["selfplay_fraction"] = selfplay_fraction
    config_payload["snapshot_interval"] = snapshot_interval
    config_payload["duel_fraction"] = duel_fraction
    config_payload["residual_actor"] = residual_actor
    config_payload["opponent_load_factor_range"] = list(opponent_load_factor_range)
    config_payload["control_mode"] = control_mode
    config_payload["turn_rate_gain"] = turn_rate_gain
    config_payload["fleet_selfplay"] = fleet_selfplay
    config_payload["target_selection_mode"] = target_selection_mode
    config_payload["reward_mode"] = reward_mode
    config_payload["league_checkpoints"] = league_checkpoint_paths
    config_payload["league_size"] = league_size
    config_payload["ffa_reward"] = asdict(reward_config)
    (output_path / "config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )
    metrics_path = output_path / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    pre_train_eval = evaluate_ffa_policy(
        policy,
        episodes=config.eval_episodes,
        seed=config.seed + 10_000,
        n_agents=n_agents,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_mode=reward_mode,
    )
    history: list[dict[str, Any]] = []
    best_eval_win = -1.0
    best_eval_return = float("-inf")
    best_env_steps: int | None = None
    best_checkpoint: Path | None = None
    latest_eval: dict[str, Any] | None = None
    metadata = {
        "config": asdict(config),
        "observation_names": list(FFA_OBSERVATION_NAMES),
        "n_agents": n_agents,
        "ffa_reward": asdict(reward_config),
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
        "init_action_std": init_action_std,
        "selfplay_fraction": selfplay_fraction,
        "snapshot_interval": snapshot_interval,
        "duel_fraction": duel_fraction,
        "residual_actor": residual_actor,
        "opponent_load_factor_range": list(opponent_load_factor_range),
        "control_mode": control_mode,
        "turn_rate_gain": turn_rate_gain,
        "fleet_selfplay": fleet_selfplay,
        "target_selection_mode": target_selection_mode,
        "reward_mode": reward_mode,
        "league_checkpoints": league_checkpoint_paths,
        "league_size": league_size,
    }

    for iteration in range(1, iterations + 1):
        if fleet_selfplay:
            batch, current_observations, stats = _collect_fleet_rollout(
                envs,
                current_observations,
                policy,
                config,
                device,
            )
        else:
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
        if (
            league_policies is not None
            and snapshot_interval > 0
            and iteration % snapshot_interval == 0
        ):
            snapshot = copy.deepcopy(policy).to(device)
            snapshot.eval()
            for parameter in snapshot.parameters():
                parameter.requires_grad_(False)
            if len(league_policies) >= league_size:
                if league_size == 1:
                    league_policies[0] = snapshot
                else:
                    # Keep the original seed opponent and the most recent
                    # league_size - 1 snapshots.
                    del league_policies[1]
                    league_policies.append(snapshot)
            else:
                league_policies.append(snapshot)
        env_steps = iteration * batch_size
        row: dict[str, Any] = {
            "iteration": iteration,
            "env_steps": env_steps,
            "train_actor": float(train_actor),
            **stats,
            **update_metrics,
        }
        if league_policies is not None:
            row["league_size"] = len(league_policies)
        should_evaluate = config.eval_interval > 0 and (
            iteration == iterations
            or env_steps % config.eval_interval < batch_size
        )
        if should_evaluate:
            latest_eval = evaluate_ffa_policy(
                policy,
                episodes=config.eval_episodes,
                seed=config.seed + 10_000,
                n_agents=n_agents,
                control_mode=control_mode,
                turn_rate_gain=turn_rate_gain,
                target_selection_mode=target_selection_mode,
                reward_mode=reward_mode,
            )
            row["eval"] = latest_eval
            if latest_eval["win_rate"] > best_eval_win or (
                latest_eval["win_rate"] == best_eval_win
                and latest_eval["mean_return"] > best_eval_return
            ):
                best_eval_win = latest_eval["win_rate"]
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
            save_policy_checkpoint(
                checkpoint_dir / f"checkpoint_{env_steps}.pt",
                policy,
                {**metadata, "env_steps": env_steps},
            )

    final_checkpoint = checkpoint_dir / "latest.pt"
    save_policy_checkpoint(
        final_checkpoint,
        policy,
        {**metadata, "env_steps": iterations * batch_size},
    )
    summary = {
        "config": asdict(config),
        "n_agents": n_agents,
        "iterations": iterations,
        "env_steps": iterations * batch_size,
        "checkpoint": str(final_checkpoint),
        "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
        "best_eval": {
            "win_rate": best_eval_win if best_eval_win >= 0.0 else None,
            "mean_return": best_eval_return if best_eval_win >= 0.0 else None,
            "env_steps": best_env_steps,
        },
        "pre_train_eval": pre_train_eval,
        "last_metrics": history[-1] if history else None,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    for env in envs:
        env.close()
    return FFATrainResult(
        history=history,
        checkpoint_path=str(final_checkpoint),
        best_checkpoint_path=str(best_checkpoint) if best_checkpoint is not None else None,
        pre_train_eval=pre_train_eval,
        final_eval=latest_eval,
        env_steps=iterations * batch_size,
    )

