from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from skyweave.core.gym_env import OBSERVATION_NAMES, AirCombatEnv
from skyweave.core.simulation import SCENARIOS
from skyweave.training.policy import ActorCritic, load_policy_checkpoint
from skyweave.training.ppo import (
    PPOConfig,
    compute_gae,
    evaluate_rule_baseline,
    train_ppo,
)


def test_compute_gae_matches_hand_calculation() -> None:
    rewards = np.array([[1.0], [1.0]])
    values = np.array([[0.5], [0.5]])
    dones = np.array([[0.0], [1.0]])
    last_values = np.array([0.0])
    advantages, returns = compute_gae(
        rewards,
        values,
        dones,
        last_values,
        gamma=0.9,
        gae_lambda=1.0,
    )
    assert advantages[1, 0] == pytest.approx(0.5)
    assert advantages[0, 0] == pytest.approx(1.4)
    assert returns[0, 0] == pytest.approx(1.9)
    assert returns[1, 0] == pytest.approx(1.0)


def test_actor_critic_shapes_and_backward() -> None:
    policy = ActorCritic(
        observation_dim=len(OBSERVATION_NAMES),
        action_dim=3,
        hidden_sizes=(16, 16),
    )
    observations = torch.zeros(4, len(OBSERVATION_NAMES))
    action, raw_action, log_prob, entropy, value = policy.act(observations)
    assert action.shape == (4, 3)
    assert raw_action.shape == (4, 3)
    assert log_prob.shape == (4,)
    assert entropy.shape == (4,)
    assert value.shape == (4,)
    assert torch.isfinite(log_prob).all()

    new_log_prob, new_entropy, new_value = policy.evaluate_actions(observations, raw_action)
    loss = -new_log_prob.mean() + new_value.pow(2).mean() - 0.01 * new_entropy.mean()
    loss.backward()
    assert policy.log_std.grad is not None


def test_ppo_training_smoke_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    config = PPOConfig(
        total_steps=16,
        num_envs=2,
        rollout_steps=8,
        epochs=1,
        minibatch_size=8,
        hidden_sizes=(16, 16),
        eval_interval=16,
        eval_episodes=2,
        save_interval=16,
        seed=7,
        randomize=True,
        bc_steps=16,
        bc_epochs=1,
        bc_batch_size=8,
        dagger_rounds=1,
        dagger_steps=8,
        dagger_epochs=1,
        critic_warmup_iterations=0,
    )
    result = train_ppo(config, tmp_path)

    assert result.env_steps == 16
    assert Path(result.checkpoint_path).exists()
    assert (tmp_path / "checkpoints" / "post_bc.pt").exists()
    assert (tmp_path / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "summary.json").exists()
    metrics = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics) == 1
    record = json.loads(metrics[0])
    assert record["env_steps"] == 16
    assert result.pre_train_eval is not None

    policy, metadata = load_policy_checkpoint(result.checkpoint_path)
    assert metadata["config"]["seed"] == 7
    observation = np.zeros(len(OBSERVATION_NAMES), dtype=np.float32)
    with torch.no_grad():
        first = policy.act(torch.from_numpy(observation), deterministic=True)[0]
        second = policy.act(torch.from_numpy(observation), deterministic=True)[0]
    assert torch.allclose(first, second)


def test_rule_baseline_evaluation() -> None:
    metrics = evaluate_rule_baseline(episodes=2, randomize=True, seed=5)
    assert metrics["episodes"] == 2
    assert 0.0 <= metrics["success_rate"] <= 1.0
    assert metrics["mean_length"] > 0.0


def test_randomized_env_keeps_observation_shape() -> None:
    pytest.importorskip("gymnasium")
    env = AirCombatEnv(SCENARIOS["wvr"], randomize=True)
    observation, _ = env.reset(seed=0)
    assert observation.shape == (len(OBSERVATION_NAMES),)


def test_ppo_config_json_roundtrip(tmp_path: Path) -> None:
    original = PPOConfig(
        total_steps=1024,
        hidden_sizes=(32, 16),
        seed=3,
        learning_rate=2e-4,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(original.__dict__), encoding="utf-8")
    loaded = PPOConfig.from_json(path)
    assert loaded.total_steps == 1024
    assert loaded.hidden_sizes == (32, 16)
    assert loaded.seed == 3
    assert loaded.learning_rate == pytest.approx(2e-4)
