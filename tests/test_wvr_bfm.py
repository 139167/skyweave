"""Continuous local-observation WVR BFM against a non-mirror ACE teacher."""

from __future__ import annotations

import math

import numpy as np

from skyweave.training.policy import load_policy_checkpoint
from skyweave.training.policy import ActorCritic
from skyweave.training.wvr_bfm import (
    LOCAL_OBSERVATION_NAMES,
    LOCAL_OBSERVATION_NAMES_V2,
    WvrBfmConfig,
    WvrBfmEnv,
    WvrBfmPilot,
    apply_bfm_energy_guard,
    evaluate_wvr_bfm,
    evaluate_wvr_bfm_handoff,
    lead_offset_expert_action,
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


def test_continuous_local_v2_tactical_cues_are_finite_and_scaled():
    env = WvrBfmEnv(
        seed=5,
        max_time_s=2.0,
        curriculum_mix=False,
        observation_schema="continuous_local_v2",
    )
    observation, _ = env.reset(seed=5)
    assert len(LOCAL_OBSERVATION_NAMES_V2) == 46
    assert observation.shape == (46,) and observation.dtype == np.float32
    assert np.isfinite(observation).all()
    cues = observation[len(LOCAL_OBSERVATION_NAMES) :]
    # The appended action-aligned cues are bounded normalized controls.
    assert np.all(cues >= -1.0) and np.all(cues <= 1.0)
    assert np.max(np.abs(cues)) > 0.05
    action = lead_offset_expert_action(
        env.env,
        0,
        lead_offset_deg=12.5,
        speed_mps=180.0,
        fpa_gain=1.5,
    )
    assert action.shape == (3,) and np.isfinite(action).all()
    assert np.all(action >= -1.0) and np.all(action <= 1.0)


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


def test_handoff_reset_carries_states_and_evaluation_uses_them():
    source = WvrBfmEnv(seed=3, max_time_s=2.0, curriculum_mix=False)
    source.reset(seed=3)
    own = source.env.world.own.copy()
    target = source.env.world.target.copy()
    own.position_ned_m[0] += 321.0
    target.position_ned_m[1] -= 123.0
    env = WvrBfmEnv(seed=9, max_time_s=2.0, curriculum_mix=False)
    observation, _ = env.reset(
        seed=9,
        options={"handoff_state": (own, target)},
    )
    assert observation.shape == (31,)
    np.testing.assert_allclose(env.env.world.own.position_ned_m, own.position_ned_m)
    np.testing.assert_allclose(env.env.world.target.position_ned_m, target.position_ned_m)
    assert env.env.time_s == 0.0
    policy = ActorCritic(31, 3, hidden_sizes=(16, 16))
    report = evaluate_wvr_bfm_handoff(
        policy,
        [(own, target)],
        seed=4,
        max_time_s=2.0,
        soft_timeout_s=1.0,
        opponent_style="lead",
    )
    assert report["episodes"] == 1
    assert report["win"] + report["loss"] + report["mutual"] + report["timeout"] == 1


def test_bfm_energy_guard_relaxes_turn_and_recovers_altitude():
    names = LOCAL_OBSERVATION_NAMES_V2
    observation = np.zeros(len(names), dtype=np.float32)
    observation[names.index("speed_norm")] = 120.0 / 350.0
    observation[names.index("altitude_norm")] = 8000.0 / 15_000.0
    action = np.array([0.9, -0.1, 0.8], dtype=np.float32)
    guarded = apply_bfm_energy_guard(action, observation, names)
    np.testing.assert_allclose(guarded, [0.36, -0.1, 0.8])

    observation[names.index("speed_norm")] = 250.0 / 350.0
    observation[names.index("altitude_norm")] = 1800.0 / 15_000.0
    low = apply_bfm_energy_guard(
        np.array([0.7, -0.3, 0.1], dtype=np.float32),
        observation,
        names,
    )
    np.testing.assert_allclose(low, [0.7, 1.0, 0.1])


def test_mixed_opponent_commits_style_per_episode_and_reward_scale_is_linear():
    env = WvrBfmEnv(
        seed=11,
        max_time_s=4.0,
        soft_timeout_s=2.0,
        soft_timeout_penalty=0.5,
        opponent_style="mixed",
        reward_scale=0.25,
    )
    unscaled = WvrBfmEnv(
        seed=11,
        max_time_s=4.0,
        soft_timeout_s=2.0,
        soft_timeout_penalty=0.5,
        opponent_style="mixed",
        reward_scale=1.0,
    )
    seen = set()
    for episode in range(12):
        env.reset(seed=200 + episode)
        unscaled.reset(seed=200 + episode)
        styles = set()
        for _ in range(3):
            action = np.zeros(3, dtype=np.float32)
            _obs, reward, done, _truncated, info = env.step(action)
            _obs2, unscaled_reward, done2, _truncated2, _info2 = unscaled.step(action)
            assert done == done2
            assert math.isclose(reward, 0.25 * unscaled_reward, abs_tol=1e-7)
            styles.add(info["opponent_style"])
            if done:
                break
        assert len(styles) == 1
        seen.update(styles)
    assert len(seen) > 1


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
    assert summary["config"]["reward_scale"] == 0.02
    assert summary["config"]["mutual_penalty"] == -30.0
    assert summary["config"]["bc_teacher"] == "lead_offset"
    pilot = WvrBfmPilot(policy, observation_schema=metadata["observation_schema"])
    assert pilot.observation_names == LOCAL_OBSERVATION_NAMES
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
    _resumed_policy, resumed_metadata = load_policy_checkpoint(
        resumed["best_checkpoint"]
    )
    assert resumed_metadata["stage"] in {"wvr_bfm_resume", "wvr_bfm_continuous"}
    assert resumed["best_eval"] is not None
