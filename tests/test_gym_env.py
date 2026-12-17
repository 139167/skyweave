from __future__ import annotations

import numpy as np
import pytest

from skyweave.core.gym_env import OBSERVATION_NAMES, AirCombatEnv
from skyweave.core.simulation import SCENARIOS


def test_gym_env_reset_and_step() -> None:
    pytest.importorskip("gymnasium")
    env = AirCombatEnv(SCENARIOS["bvr"], backend="kinematic")
    observation, info = env.reset(seed=0)

    assert observation.shape == (len(OBSERVATION_NAMES),)
    assert np.isfinite(observation).all()
    assert info["concepts"]["target_detected"]

    next_observation, reward, terminated, truncated, step_info = env.step(
        np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert next_observation.shape == observation.shape
    assert isinstance(reward, float)
    assert sum(step_info["reward_terms"].values()) == pytest.approx(reward)
    assert terminated is False
    assert truncated is False
    assert step_info["time_s"] == pytest.approx(1.0)


def test_gym_env_randomization_is_seeded() -> None:
    pytest.importorskip("gymnasium")
    env = AirCombatEnv(SCENARIOS["wvr"], backend="kinematic", randomize=True)
    env.reset(seed=123)
    first_own = env.world.own.position_ned_m.copy()
    first_target = env.world.target.position_ned_m.copy()

    env.reset(seed=123)
    assert np.allclose(env.world.own.position_ned_m, first_own)
    assert np.allclose(env.world.target.position_ned_m, first_target)

    env.reset(seed=124)
    assert not np.allclose(env.world.own.position_ned_m, first_own)
    assert env.scenario.name == "wvr_randomized"


def test_gym_env_action_history_and_smoothness_penalty() -> None:
    pytest.importorskip("gymnasium")
    env = AirCombatEnv(SCENARIOS["bvr"], backend="kinematic")
    observation, _ = env.reset(seed=0)
    assert np.allclose(observation[-3:], np.zeros(3))

    action = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    observation, _, _, _, info = env.step(action)
    assert np.allclose(observation[-3:], action)
    assert info["reward_terms"]["action_smoothness"] == pytest.approx(0.0)

    opposite = -action
    observation, _, _, _, info = env.step(opposite)
    assert np.allclose(observation[-3:], opposite)
    assert info["reward_terms"]["action_smoothness"] < 0.0

