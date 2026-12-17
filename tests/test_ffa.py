from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from skyweave.core.ffa import (
    FFAEnv,
    FFA_OBSERVATION_NAMES,
    get_ffa_reward_config,
)
from skyweave.core.gym_env import OBSERVATION_NAMES
from skyweave.training.ffa import (
    FFASelfPlayEnv,
    evaluate_ffa_rule,
    train_ffa,
)
from skyweave.training.policy import (
    ActorCritic,
    ResidualActor,
    initialize_policy_from_checkpoint,
    load_policy_checkpoint,
    save_policy_checkpoint,
    transfer_policy_checkpoint,
)
from skyweave.training.ppo import PPOConfig


def test_ffa_reset_and_step() -> None:
    pytest.importorskip("gymnasium")
    env = FFAEnv(n_agents=4, seed=0)
    observation, info = env.reset(seed=0)
    assert observation.shape == (len(FFA_OBSERVATION_NAMES),)
    assert len(OBSERVATION_NAMES) == 33
    assert len(FFA_OBSERVATION_NAMES) == 68
    assert np.isfinite(observation).all()
    assert info["alive_count"] == 4
    assert info["pre_merge_time_s"] > 0.0
    pair_ranges = [
        concepts.range_km for concepts in env._pairwise_concepts().values()
    ]
    assert min(pair_ranges) >= 0.10
    assert max(pair_ranges) <= 1.0

    observation, reward, terminated, truncated, info = env.step(
        np.zeros(3, dtype=np.float32)
    )
    assert observation.shape == (len(FFA_OBSERVATION_NAMES),)
    assert np.isfinite(observation).all()
    assert np.isfinite(reward)
    assert set(info["reward_terms"]) >= {
        "kill",
        "death",
        "damage_taken",
        "hit",
        "potential_shaping",
        "action_smoothness",
        "orbit_stall",
    }
    assert "potential_components" in info
    assert set(info["potential_components"]) >= {
        "offense",
        "threat",
        "energy",
        "altitude",
    }
    assert len(info["alive_mask"]) == 4
    assert len(info["health"]) == 4


def test_ffa_step_all_returns_every_aircraft_observation() -> None:
    env = FFAEnv(n_agents=3, seed=1)
    env.reset(seed=1)
    observations = env.agent_observations()
    assert observations.shape == (3, len(FFA_OBSERVATION_NAMES))
    next_observations, rewards, terminated, truncated, info = env.step_all(
        np.zeros((3, 3), dtype=np.float32)
    )
    assert next_observations.shape == (3, len(FFA_OBSERVATION_NAMES))
    assert rewards.shape == (3,)
    assert not (terminated and truncated)
    assert len(info["gun_events_all"]) <= 3


def test_ffa_rate_control_maps_full_heading_action_to_load_limit() -> None:
    env = FFAEnv(
        n_agents=2,
        seed=2,
        control_mode="rate",
        turn_rate_gain=1.0,
    )
    env.reset(seed=2)
    own = env.agents[0]
    target = env._action_to_flight_target(
        0,
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    expected_delta = (
        env._max_turn_rate(0) * env.tactical.decision_interval_s
    )
    actual_delta = float(
        np.arctan2(
            np.sin(target.heading_rad - own.heading_rad),
            np.cos(target.heading_rad - own.heading_rad),
        )
    )
    assert np.isclose(actual_delta, expected_delta, atol=1e-6)
    recovered = env._flight_target_to_action(0, target)
    assert np.isclose(recovered[0], 1.0, atol=1e-5)


def test_win_reward_prioritizes_survival_and_target_modes_construct() -> None:
    combat = get_ffa_reward_config("combat")
    win = get_ffa_reward_config("win")
    assert win.last_alive_bonus > combat.last_alive_bonus
    assert win.death_penalty < combat.death_penalty
    assert win.timeout_survival_bonus < combat.timeout_survival_bonus
    for mode in ("nearest", "vulnerable", "third_party", "energy"):
        env = FFAEnv(
            n_agents=3,
            seed=0,
            target_selection_mode=mode,
            reward_config=win,
        )
        observation, _ = env.reset(seed=0)
        assert observation.shape == (len(FFA_OBSERVATION_NAMES),)


def test_ffa_rule_baseline_evaluation() -> None:
    metrics = evaluate_ffa_rule(episodes=2, seed=0, n_agents=3)
    assert metrics["episodes"] == 2
    assert 0.0 <= metrics["win_rate"] <= 1.0
    assert 0.0 <= metrics["death_rate"] <= 1.0
    assert np.isfinite(metrics["mean_return"])


def test_ffa_training_smoke(tmp_path: Path) -> None:
    config = PPOConfig(
        total_steps=8,
        num_envs=1,
        rollout_steps=8,
        epochs=1,
        minibatch_size=8,
        hidden_sizes=(16, 16),
        eval_interval=8,
        eval_episodes=1,
        save_interval=8,
        seed=0,
        behavior_coef=0.0,
        critic_warmup_iterations=0,
    )
    result = train_ffa(config, tmp_path, n_agents=3, init_checkpoint=None)
    assert Path(result.checkpoint_path).exists()
    assert (tmp_path / "summary.json").exists()
    assert len(result.history) == 1


def test_residual_actor_preserves_base_and_roundtrips(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    base = ActorCritic(len(OBSERVATION_NAMES), 3, hidden_sizes=(16, 16))
    base_path = tmp_path / "base.pt"
    save_policy_checkpoint(base_path, base, {})
    expanded = ActorCritic(
        len(FFA_OBSERVATION_NAMES),
        3,
        hidden_sizes=(16, 16),
    )
    transfer_policy_checkpoint(expanded, base_path)
    reference_output = expanded.actor(
        torch.zeros(4, len(FFA_OBSERVATION_NAMES))
    )

    expanded.actor = ResidualActor(
        expanded.actor,
        residual_start=len(OBSERVATION_NAMES),
        observation_dim=len(FFA_OBSERVATION_NAMES),
        action_dim=3,
    )
    residual_output = expanded.actor(
        torch.zeros(4, len(FFA_OBSERVATION_NAMES))
    )
    assert torch.allclose(reference_output, residual_output)

    residual_path = tmp_path / "residual.pt"
    save_policy_checkpoint(residual_path, expanded, {})
    restored, _ = load_policy_checkpoint(residual_path)
    assert isinstance(restored.actor, ResidualActor)
    assert torch.allclose(
        restored.actor(torch.zeros(4, len(FFA_OBSERVATION_NAMES))),
        residual_output,
    )


def test_residual_ffa_training_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    base = ActorCritic(len(OBSERVATION_NAMES), 3, hidden_sizes=(16, 16))
    base_path = tmp_path / "base_wvr.pt"
    save_policy_checkpoint(base_path, base, {})
    config = PPOConfig(
        total_steps=8,
        num_envs=1,
        rollout_steps=8,
        epochs=1,
        minibatch_size=8,
        hidden_sizes=(16, 16),
        eval_interval=8,
        eval_episodes=1,
        save_interval=8,
        seed=0,
        behavior_coef=0.01,
        critic_warmup_iterations=0,
    )
    result = train_ffa(
        config,
        tmp_path / "run",
        n_agents=3,
        init_checkpoint=base_path,
        init_action_std=0.08,
        residual_actor=True,
    )
    policy, _ = load_policy_checkpoint(result.checkpoint_path)
    assert isinstance(policy.actor, ResidualActor)


def test_fleet_selfplay_training_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    base = ActorCritic(len(OBSERVATION_NAMES), 3, hidden_sizes=(16, 16))
    base_path = tmp_path / "base_wvr.pt"
    save_policy_checkpoint(base_path, base, {})
    config = PPOConfig(
        total_steps=8,
        num_envs=1,
        rollout_steps=8,
        epochs=1,
        minibatch_size=8,
        hidden_sizes=(16, 16),
        eval_interval=8,
        eval_episodes=1,
        save_interval=8,
        seed=0,
        behavior_coef=0.0,
        critic_warmup_iterations=0,
    )
    result = train_ffa(
        config,
        tmp_path / "fleet_run",
        n_agents=3,
        init_checkpoint=base_path,
        residual_actor=False,
        fleet_selfplay=True,
    )
    assert Path(result.checkpoint_path).exists()
    assert result.history[0]["agent_transitions"] == 24.0


def test_selfplay_env_samples_from_policy_league() -> None:
    env = FFAEnv(n_agents=3, seed=0)
    env.reset(seed=0)
    policy_a = ActorCritic(
        len(FFA_OBSERVATION_NAMES),
        3,
        hidden_sizes=(16, 16),
    )
    policy_b = ActorCritic(
        len(FFA_OBSERVATION_NAMES),
        3,
        hidden_sizes=(16, 16),
    )
    wrapper = FFASelfPlayEnv(
        env,
        [policy_a, policy_b],
        selfplay_fraction=1.0,
        seed=0,
    )
    observation, _ = wrapper.reset(seed=0)
    assert observation.shape == (len(FFA_OBSERVATION_NAMES),)
    assert all(opponent in {policy_a, policy_b} for opponent in wrapper.active_opponents[1:])
    _, _, terminated, truncated, _ = wrapper.step(
        np.zeros(3, dtype=np.float32)
    )
    assert not (terminated and truncated)


def test_league_training_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    base = ActorCritic(len(OBSERVATION_NAMES), 3, hidden_sizes=(16, 16))
    base_path = tmp_path / "base.pt"
    save_policy_checkpoint(base_path, base, {})
    config = PPOConfig(
        total_steps=8,
        num_envs=1,
        rollout_steps=8,
        epochs=1,
        minibatch_size=8,
        hidden_sizes=(16, 16),
        eval_interval=8,
        eval_episodes=1,
        save_interval=8,
        seed=0,
        behavior_coef=0.0,
        critic_warmup_iterations=0,
    )
    result = train_ffa(
        config,
        tmp_path / "league_run",
        n_agents=3,
        init_checkpoint=base_path,
        residual_actor=True,
        selfplay_fraction=1.0,
        snapshot_interval=1,
        league_checkpoints=[base_path],
        league_size=3,
    )
    assert result.history[0]["league_size"] == 3


def test_expand_residual_checkpoint_preserves_old_features(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    base = ActorCritic(len(OBSERVATION_NAMES), 3, hidden_sizes=(16, 16))
    base_path = tmp_path / "base33.pt"
    save_policy_checkpoint(base_path, base, {})

    narrower_dim = len(FFA_OBSERVATION_NAMES) - 2
    narrower = ActorCritic(narrower_dim, 3, hidden_sizes=(16, 16))
    initialize_policy_from_checkpoint(
        narrower,
        base_path,
        residual_start=len(OBSERVATION_NAMES),
        wrap_residual=True,
    )
    narrower_path = tmp_path / "residual66.pt"
    save_policy_checkpoint(narrower_path, narrower, {})

    wider = ActorCritic(
        len(FFA_OBSERVATION_NAMES),
        3,
        hidden_sizes=(16, 16),
    )
    initialize_policy_from_checkpoint(
        wider,
        narrower_path,
        residual_start=len(OBSERVATION_NAMES),
        wrap_residual=True,
    )
    old_features = torch.randn(5, narrower_dim)
    expanded_features = torch.cat(
        [old_features, torch.zeros(5, 2)],
        dim=1,
    )
    assert torch.allclose(
        narrower.actor(old_features),
        wider.actor(expanded_features),
        atol=1e-6,
    )
