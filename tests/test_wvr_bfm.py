"""Continuous local-observation WVR BFM against a non-mirror ACE teacher."""

from __future__ import annotations

import math

import numpy as np

from skyweave.training.policy import load_policy_checkpoint
from skyweave.training.wvr_bfm import (
    LOCAL_OBSERVATION_NAMES,
    WvrBfmConfig,
    WvrBfmEnv,
    evaluate_wvr_bfm,
    train_wvr_bfm,
)


def test_continuous_local_bfm_env_observation_and_step():
    env = WvrBfmEnv(seed=3, max_time_s=2.0, curriculum_mix=False)
    assert len(LOCAL_OBSERVATION_NAMES) == 31
    assert "yaw_sin" not in LOCAL_OBSERVATION_NAMES
    assert "yaw_cos" not in LOCAL_OBSERVATION_NAMES
    observation, info = env.reset(seed=3)
    assert info == {}
    assert observation.shape == (31,) and observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert env.action_space.shape == (3,)
    next_observation, reward, done, truncated, result = env.step(
        np.array([0.2, -0.1, 0.3], dtype=np.float32)
    )
    assert next_observation.shape == (31,)
    assert math.isfinite(reward) and isinstance(done, bool) and truncated is False
    assert "termination_reason" in result
    assert "blue_reward_terms" in result


def test_soft_timeout_penalizes_lightly_without_terminating():
    env = WvrBfmEnv(
        seed=3,
        max_time_s=4.0,
        soft_timeout_s=2.0,
        soft_timeout_penalty=0.5,
        curriculum_mix=False,
        opponent_style="yoyo",
    )
    env.reset(seed=3)
    penalties = []
    for _ in range(6):
        _obs, reward, done, _truncated, info = env.step(np.zeros(3, dtype=np.float32))
        assert math.isfinite(reward)
        penalties.append(info["soft_timeout_penalty"])
        if env.env.time_s >= 2.0:
            assert not done, "Soft budget must not terminate the bout"
            break
    assert env.soft_timeout_count == 1
    assert 0.5 in penalties
    config = WvrBfmConfig()
    assert config.max_time_s == 300.0 and config.soft_timeout_s == 90.0
    assert config.soft_timeout_penalty == 5.0 and config.timeout_penalty == -20.0


def test_train_and_evaluate_continuous_wvr_bfm(tmp_path):
    config = WvrBfmConfig(
        total_steps=128,
        num_envs=2,
        rollout_steps=32,
        epochs=1,
        minibatch_size=64,
        hidden_sizes=(16, 16),
        seed=7,
        max_time_s=2.0,
        eval_interval=128,
        eval_episodes=1,
        bc_steps=32,
        bc_epochs=1,
    )
    summary = train_wvr_bfm(config, tmp_path / "run")
    assert (tmp_path / "run/checkpoints/best.pt").is_file()
    assert (tmp_path / "run/checkpoints/latest.pt").is_file()
    assert summary["best_eval"]["episodes"] == 1
    policy, metadata = load_policy_checkpoint(summary["best_checkpoint"])
    assert policy.observation_dim == 31 and policy.action_dim == 3
    assert metadata["observation_schema"] == "continuous_local_v1"
    assert metadata["opponent"] == "scripted_ace_teacher"
    report = evaluate_wvr_bfm(policy, episodes=1, seed=8, max_time_s=2.0)
    assert report["episodes"] == 1
    assert report["win"] + report["loss"] + report["mutual"] + report["timeout"] == 1
    resumed = train_wvr_bfm(
        WvrBfmConfig(
            total_steps=64,
            num_envs=1,
            rollout_steps=32,
            epochs=1,
            minibatch_size=32,
            hidden_sizes=(16, 16),
            seed=8,
            max_time_s=2.0,
            eval_interval=64,
            eval_episodes=1,
            bc_steps=0,
            bc_epochs=0,
        ),
        tmp_path / "resume",
        init_checkpoint=summary["best_checkpoint"],
    )
    assert (tmp_path / "resume/checkpoints/latest.pt").is_file()
    assert resumed["config"]["opponent_style"] == "mixed"
