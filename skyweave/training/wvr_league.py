"""Model-vs-model WVR king-of-the-hill league with self-play PPO."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..core.wvr_tactics import (
    WVR_N_OPTIONS,
    WVR_OBSERVATION_SCHEMAS,
    WVR_OPTION_NAMES,
    WvrTacticRewardConfig,
    wvr_ace_option_for_versus,
)
from ..core.wvr_versus import WvrVersusEnv
from .bvr_duel import (
    DuelPPOConfig,
    OptionActorCritic,
    _ManualAdam,
    _compute_gae,
    _ppo_update,
    set_seed,
)
from .wvr_tactics import (
    evaluate_wvr_option_match,
    load_wvr_tactics_checkpoint,
    save_wvr_tactics_checkpoint,
)


@dataclass(frozen=True)
class WvrLeagueConfig:
    generations: int = 2
    candidates_per_generation: int = 2
    iteration_steps: int = 16_384
    num_envs: int = 8
    rollout_steps: int = 64
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 6e-5
    entropy_coef: float = 0.003
    value_coef: float = 0.5
    behavior_coef: float = 0.0
    max_grad_norm: float = 0.5
    epochs: int = 3
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    tournament_episodes: int = 24
    final_eval_episodes: int = 48
    eval_interval: int = 8_192
    eval_episodes: int = 8
    max_time_s: float = 90.0
    seed: int = 1201
    randomize_rotation: bool = True
    observation_schema: str = "v2"
    teacher_opponent_probability: float = 0.0
    potential_coef: float = 0.75
    win_bonus: float = 160.0
    death_penalty: float = -160.0
    timeout_penalty: float = -160.0
    gun_solution_bonus_per_step: float = 0.05


def _side_observation(env: WvrVersusEnv, side: int) -> np.ndarray:
    return env.tactic_observation(side)


def _act_option(
    policy: OptionActorCritic,
    observation: np.ndarray,
    *,
    deterministic: bool,
) -> tuple[int, float, float]:
    device = next(policy.parameters()).device
    with torch.no_grad():
        action, log_prob, _entropy, value = policy.act(
            torch.as_tensor(
                observation,
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0),
            deterministic=deterministic,
        )
    return (
        int(action[0].item()),
        float(log_prob[0].item()),
        float(value[0].item()),
    )


def _match_score(result: dict[str, Any]) -> float:
    return float(
        result["candidate_a_win_rate"]
        - result["candidate_b_win_rate"]
        - 0.25 * result["timeout_rate"]
    )


def train_wvr_versus_challenger(
    config: WvrLeagueConfig,
    output_dir: str | Path,
    *,
    king_checkpoint: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune a challenger with symmetric self-play against a frozen king."""
    set_seed(config.seed)
    if config.observation_schema not in WVR_OBSERVATION_SCHEMAS:
        raise ValueError(f"Unknown WVR observation schema {config.observation_schema!r}")
    if not 0.0 <= config.teacher_opponent_probability <= 1.0:
        raise ValueError("teacher_opponent_probability must be in [0, 1]")
    observation_names = tuple(WVR_OBSERVATION_SCHEMAS[config.observation_schema])
    device = torch.device("cpu")
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if king_checkpoint is not None:
        source, source_metadata = load_wvr_tactics_checkpoint(
            king_checkpoint
        )
        if source_metadata.get("observation_schema", "v2") != config.observation_schema:
            raise ValueError("WVR king observation schema mismatch.")
        if source.observation_dim != len(observation_names):
            raise ValueError("WVR king observation dimension mismatch.")
        if source.n_options != WVR_N_OPTIONS:
            raise ValueError("WVR king option count mismatch.")
        policy = OptionActorCritic(
            observation_dim=len(observation_names),
            n_options=WVR_N_OPTIONS,
            hidden_sizes=source.hidden_sizes,
            exploration_mix=source.exploration_mix,
        ).to(device)
        policy.load_state_dict(source.state_dict())
        king = copy.deepcopy(source).to(device)
    else:
        policy = OptionActorCritic(
            observation_dim=len(observation_names),
            n_options=WVR_N_OPTIONS,
            hidden_sizes=config.hidden_sizes,
            exploration_mix=0.04,
        ).to(device)
        king = copy.deepcopy(policy).to(device)
    king.eval()
    for parameter in king.parameters():
        parameter.requires_grad_(False)
    metadata = {
        "stage": "wvr_versus_challenger",
        "training_mode": "model_vs_model_selfplay_king_league",
        "observation_names": list(observation_names),
        "observation_schema": config.observation_schema,
        "option_names": list(WVR_OPTION_NAMES),
        "observation_mode": "sensor",
        "policy_observation_uses_ground_truth_target": False,
        "king_checkpoint": (
            str(king_checkpoint) if king_checkpoint is not None else None
        ),
        "config": asdict(config),
    }
    reward_config = WvrTacticRewardConfig(
        potential_coef=config.potential_coef,
        win_bonus=config.win_bonus,
        death_penalty=config.death_penalty,
        timeout_penalty=config.timeout_penalty,
        gun_solution_bonus_per_step=config.gun_solution_bonus_per_step,
    )
    envs = [
        WvrVersusEnv(
            seed=config.seed + index,
            max_time_s=config.max_time_s,
            observation_mode="sensor",
            observation_schema=config.observation_schema,
            curriculum_mix=(not config.randomize_rotation or index % 2 == 1),
            reward_config=reward_config,
        )
        for index in range(config.num_envs)
    ]
    learner_sides = [index % 2 for index in range(config.num_envs)]
    observations_now = np.zeros(
        (config.num_envs, len(observation_names)),
        dtype=np.float32,
    )
    for index, env in enumerate(envs):
        initial_seed = config.seed + index
        env.reset(
            seed=initial_seed,
            rotate_180=(
                config.randomize_rotation
                and not env.curriculum_mix
                and (initial_seed // 2) % 2 == 1
            ),
        )
        observations_now[index] = _side_observation(
            env,
            learner_sides[index],
        )
    optimizer = _ManualAdam(
        list(policy.parameters()),
        lr=config.learning_rate,
        eps=1e-5,
    )
    ppo_config = DuelPPOConfig(
        total_steps=config.iteration_steps,
        num_envs=config.num_envs,
        rollout_steps=config.rollout_steps,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_ratio=config.clip_ratio,
        learning_rate=config.learning_rate,
        entropy_coef=config.entropy_coef,
        value_coef=config.value_coef,
        behavior_coef=0.0,
        max_grad_norm=config.max_grad_norm,
        epochs=config.epochs,
        minibatch_size=config.minibatch_size,
        hidden_sizes=config.hidden_sizes,
        seed=config.seed,
        max_time_s=config.max_time_s,
    )
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.iteration_steps // batch_size)
    best_score = -float("inf")
    best_eval: dict[str, Any] | None = None
    best_path = checkpoint_dir / "best.pt"
    save_wvr_tactics_checkpoint(
        best_path,
        policy,
        {**metadata, "stage": "wvr_versus_challenger_init"},
    )
    history: list[dict[str, Any]] = []
    opponent_rng = np.random.default_rng(config.seed + 900_001)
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
        log_buf = np.zeros_like(action_buf, dtype=np.float32)
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)
        for step in range(config.rollout_steps):
            obs_buf[step] = observations_now
            next_observations = np.empty_like(observations_now)
            for index, env in enumerate(envs):
                learner_side = learner_sides[index]
                opponent_side = 1 - learner_side
                learner_option, log_prob, value = _act_option(
                    policy,
                    observations_now[index],
                    deterministic=False,
                )
                if (
                    config.teacher_opponent_probability > 0.0
                    and opponent_rng.random() < config.teacher_opponent_probability
                ):
                    opponent_option = wvr_ace_option_for_versus(env, opponent_side)
                else:
                    opponent_observation = _side_observation(
                        env,
                        opponent_side,
                    )
                    opponent_option, _, _ = _act_option(
                        king,
                        opponent_observation,
                        deterministic=True,
                    )
                if learner_side == 0:
                    blue_option, red_option = (
                        learner_option,
                        opponent_option,
                    )
                else:
                    blue_option, red_option = (
                        opponent_option,
                        learner_option,
                    )
                (
                    blue_obs,
                    red_obs,
                    blue_reward,
                    red_reward,
                    done,
                    _info,
                ) = env.tactic_step(blue_option, red_option)
                action_buf[step, index] = learner_option
                log_buf[step, index] = log_prob
                value_buf[step, index] = value
                reward_buf[step, index] = (
                    blue_reward if learner_side == 0 else red_reward
                )
                done_buf[step, index] = float(done)
                if done:
                    reset_seed = (
                        config.seed
                        + 200_000
                        + iteration * batch_size
                        + step * config.num_envs
                        + index
                    )
                    env.reset(
                        seed=reset_seed,
                        rotate_180=(
                            config.randomize_rotation
                            and not env.curriculum_mix
                            and (reset_seed // 2) % 2 == 1
                        ),
                    )
                    next_observations[index] = _side_observation(
                        env,
                        learner_side,
                    )
                else:
                    next_observations[index] = (
                        blue_obs if learner_side == 0 else red_obs
                    )
            observations_now = next_observations
        with torch.no_grad():
            last_values = (
                policy.value(
                    torch.as_tensor(
                        observations_now,
                        dtype=torch.float32,
                    )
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
            teacher_actions=np.zeros_like(action_buf).reshape(-1),
            config=replace(ppo_config, behavior_coef=0.0),
            device=device,
        )
        completed += batch_size
        record: dict[str, Any] = {
            "iteration": iteration + 1,
            "env_steps": completed,
            "mean_rollout_reward": float(np.mean(reward_buf)),
            **stats,
        }
        if (
            iteration == 0
            or (iteration + 1) % max(
                1,
                int(round(config.eval_interval / max(batch_size, 1))),
            )
            == 0
            or iteration == iterations - 1
        ):
            evaluation = evaluate_wvr_option_match(
                policy,
                king,
                episodes=config.eval_episodes,
                seed=config.seed + completed,
                max_time_s=config.max_time_s,
                observation_schema=config.observation_schema,
            )
            score = _match_score(evaluation)
            record.update(
                {
                    "eval_win_rate": evaluation["candidate_a_win_rate"],
                    "eval_loss_rate": evaluation["candidate_b_win_rate"],
                    "eval_timeout_rate": evaluation["timeout_rate"],
                    "eval_score": score,
                }
            )
            if score > best_score:
                best_score = score
                best_eval = evaluation
                save_wvr_tactics_checkpoint(
                    best_path,
                    policy,
                    {
                        **metadata,
                        "stage": "wvr_versus_challenger_best",
                        "env_steps": completed,
                        "evaluation": evaluation,
                    },
                )
        history.append(record)
        if progress_callback is not None:
            progress_callback(record)
    final_eval = evaluate_wvr_option_match(
        policy,
        king,
        episodes=max(config.eval_episodes, config.tournament_episodes),
        seed=config.seed + 800_000,
        max_time_s=config.max_time_s,
        observation_schema=config.observation_schema,
    )
    latest_path = checkpoint_dir / "latest.pt"
    save_wvr_tactics_checkpoint(
        latest_path,
        policy,
        {
            **metadata,
            "stage": "wvr_versus_challenger_latest",
            "env_steps": completed,
            "evaluation": final_eval,
        },
    )
    summary = {
        "config": asdict(config),
        "king_checkpoint": (
            str(king_checkpoint) if king_checkpoint is not None else None
        ),
        "best_eval": best_eval,
        "final_eval": final_eval,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(latest_path),
        "history": history,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def _run_wvr_round_robin(
    candidates: dict[str, Path],
    *,
    episodes: int,
    seed: int,
    max_time_s: float,
    observation_schema: str = "v2",
) -> tuple[str, dict[str, Any]]:
    loaded = {
        name: load_wvr_tactics_checkpoint(path)[0]
        for name, path in candidates.items()
    }
    standings = {
        name: {
            "wins": 0,
            "losses": 0,
            "direct_for": 0,
            "direct_against": 0,
        }
        for name in candidates
    }
    pairings: list[dict[str, Any]] = []
    names = list(candidates)
    for left_index in range(len(names)):
        for right_index in range(left_index + 1, len(names)):
            left = names[left_index]
            right = names[right_index]
            result = evaluate_wvr_option_match(
                loaded[left],
                loaded[right],
                episodes=episodes,
                paired=episodes >= 2 and episodes % 2 == 0,
                seed=seed + left_index * 10_000 + right_index * 1_000,
                max_time_s=max_time_s,
                observation_schema=observation_schema,
            )
            by_side = result.get("pairing", {}).get("by_candidate_a_side", {})
            standings[left]["wins"] += result["candidate_a_direct_wins"]
            standings[left]["losses"] += result["candidate_b_direct_wins"]
            standings[left]["direct_for"] += result[
                "candidate_a_direct_wins"
            ]
            standings[left]["direct_against"] += result[
                "candidate_b_direct_wins"
            ]
            standings[right]["wins"] += result["candidate_b_direct_wins"]
            standings[right]["losses"] += result[
                "candidate_a_direct_wins"
            ]
            standings[right]["direct_for"] += result[
                "candidate_b_direct_wins"
            ]
            standings[right]["direct_against"] += result[
                "candidate_a_direct_wins"
            ]
            standings[left].setdefault("side_wins", {"blue": 0, "red": 0})
            standings[right].setdefault("side_wins", {"blue": 0, "red": 0})
            if by_side:
                standings[left]["side_wins"]["blue"] += int(
                    by_side.get("blue", {}).get("candidate_a_direct_wins", 0)
                )
                standings[left]["side_wins"]["red"] += int(
                    by_side.get("red", {}).get("candidate_a_direct_wins", 0)
                )
                standings[right]["side_wins"]["blue"] += int(
                    by_side.get("blue", {}).get("candidate_b_direct_wins", 0)
                )
                standings[right]["side_wins"]["red"] += int(
                    by_side.get("red", {}).get("candidate_b_direct_wins", 0)
                )
            pairings.append({"left": left, "right": right, **result})
    for name in names:
        side = standings[name].setdefault("side_wins", {"blue": 0, "red": 0})
        standings[name]["balanced_wins"] = min(side["blue"], side["red"])
    if any(standings[name]["balanced_wins"] > 0 for name in names):
        champion = max(
            names,
            key=lambda name: (
                standings[name]["balanced_wins"],
                standings[name]["wins"] - standings[name]["losses"],
                standings[name]["wins"],
                -standings[name]["direct_against"],
            ),
        )
    elif "initial_king" in standings:
        # A policy that only wins from one seat/orientation must not replace the king.
        champion = "initial_king"
    else:
        champion = names[0]
    return champion, {
        "standings": standings,
        "pairings": pairings,
        "champion": champion,
    }


def train_wvr_selfplay_league(
    config: WvrLeagueConfig,
    output_dir: str | Path,
    *,
    initial_king_checkpoint: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Iterated king-of-the-hill WVR league: models fight models only."""
    set_seed(config.seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    generations: list[dict[str, Any]] = []
    candidate_paths: dict[str, Path] = {}
    king_name: str | None = None
    king_path: Path | None = None
    if initial_king_checkpoint is not None:
        source_path = Path(initial_king_checkpoint)
        load_wvr_tactics_checkpoint(source_path)
        king_name = "initial_king"
        king_path = source_path
    original_king_path = king_path
    for generation in range(1, config.generations + 1):
        new_names: list[str] = []
        for candidate_index in range(
            config.candidates_per_generation
        ):
            name = f"g{generation}_c{candidate_index}"
            candidate_dir = output_path / name
            train_config = replace(
                config,
                seed=config.seed
                + generation * 1_000
                + candidate_index * 137,
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "train_start",
                        "generation": generation,
                        "candidate": name,
                        "init_checkpoint": (
                            str(king_path)
                            if king_path is not None
                            else None
                        ),
                    }
                )
            result = train_wvr_versus_challenger(
                train_config,
                candidate_dir,
                king_checkpoint=king_path,
                progress_callback=None,
            )
            path = Path(result["final_checkpoint"])
            candidate_paths[name] = path
            new_names.append(name)
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "train_complete",
                        "generation": generation,
                        "candidate": name,
                        "checkpoint": str(path),
                    }
                )
        contenders = {name: candidate_paths[name] for name in new_names}
        if king_name is not None and king_path is not None:
            contenders[king_name] = king_path
        champion, tournament = _run_wvr_round_robin(
            contenders,
            episodes=config.tournament_episodes,
            seed=config.seed + generation * 20_000,
            max_time_s=config.max_time_s,
            observation_schema=config.observation_schema,
        )
        king_name = champion
        king_path = contenders[champion]
        generation_record = {
            "generation": generation,
            "new_candidates": new_names,
            **tournament,
        }
        generations.append(generation_record)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "king_selected",
                    "generation": generation,
                    "king": champion,
                    "checkpoint": str(king_path),
                    "standings": tournament["standings"],
                }
            )
    assert king_path is not None
    champion_policy, _champion_metadata = load_wvr_tactics_checkpoint(
        king_path
    )
    vs_initial_king: dict[str, Any] | None = None
    if (
        original_king_path is not None
        and original_king_path != king_path
    ):
        initial_policy, _ = load_wvr_tactics_checkpoint(original_king_path)
        vs_initial_king = evaluate_wvr_option_match(
            champion_policy,
            initial_policy,
            episodes=config.final_eval_episodes,
            seed=config.seed + 900_000,
            max_time_s=config.max_time_s,
            observation_schema=config.observation_schema,
        )
    self_play_eval = evaluate_wvr_option_match(
        champion_policy,
        champion_policy,
        episodes=config.final_eval_episodes,
        seed=config.seed + 950_000,
        max_time_s=config.max_time_s,
        observation_schema=config.observation_schema,
    )
    champion_copy = output_path / "king.pt"
    save_wvr_tactics_checkpoint(
        champion_copy,
        champion_policy,
        {
            "stage": "wvr_league_king",
            "training_mode": "model_vs_model_selfplay_king_league",
            "observation_schema": config.observation_schema,
            "observation_names": list(WVR_OBSERVATION_SCHEMAS[config.observation_schema]),
            "source_checkpoint": str(king_path),
            "initial_king_checkpoint": (
                str(original_king_path)
                if original_king_path is not None
                else None
            ),
            "league_config": asdict(config),
            "vs_initial_king": vs_initial_king,
            "self_play_eval": self_play_eval,
        },
    )
    summary = {
        "config": asdict(config),
        "initial_king_checkpoint": (
            str(original_king_path)
            if original_king_path is not None
            else None
        ),
        "generations": generations,
        "king": king_name,
        "king_checkpoint": str(champion_copy),
        "vs_initial_king": vs_initial_king,
        "self_play_eval": self_play_eval,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary
