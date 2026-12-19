from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from skyweave.core.bvr_duel import (
    DUEL_OBSERVATION_NAMES,
    N_OPTIONS,
    OPTION_CRANK_LEFT,
    OPTION_CRANK_RIGHT,
    OPTION_NAMES,
    OPTION_PRESS_DRY,
    BVRDuelEnv,
    ace_option_for_observation,
)
from skyweave.training.bvr_duel import (
    OptionActorCritic,
    load_option_checkpoint,
    save_option_checkpoint,
    save_option_ensemble_checkpoint,
)


def _set_close_head_on(env: BVRDuelEnv, range_km: float) -> None:
    base = env.env
    half = range_km * 500.0
    base.agents[0].position_ned_m = np.array([-half, 0.0, -8000.0])
    base.agents[0].velocity_ned_mps = np.array([260.0, 0.0, 0.0])
    base.agents[0].yaw_rad = 0.0
    base.agents[1].position_ned_m = np.array([half, 0.0, -8000.0])
    base.agents[1].velocity_ned_mps = np.array([-260.0, 0.0, 0.0])
    base.agents[1].yaw_rad = math.pi
    base.sensor_model.reset(seed=9)
    base._update_radar_locks(dt=0.0)


def test_duel_observation_is_sensor_only_and_finite() -> None:
    env = BVRDuelEnv(seed=3, max_time_s=20.0)
    observation, info = env.reset(
        seed=3,
        options={"opponent_profile": "ace_crank", "opponent_side": -1},
    )
    assert observation.shape == (len(DUEL_OBSERVATION_NAMES),)
    assert np.all(np.isfinite(observation))
    assert info["opponent_profile"] == "ace_crank"
    assert info["opponent_side"] == -1
    assert "duel_incoming_guided" not in DUEL_OBSERVATION_NAMES
    assert "duel_rwr_launch_warning" in DUEL_OBSERVATION_NAMES
    assert env.observation_space.shape == observation.shape


def test_bvr_scenario_mix_builds_lookdown_and_flank_geometries() -> None:
    lookdown = BVRDuelEnv(
        seed=5,
        randomize=False,
        max_time_s=30.0,
        start_kind="lookdown_low",
    )
    lookdown.reset(seed=5, options={"start_kind": "lookdown_low"})
    blue, red = lookdown.env.agents
    assert blue.altitude_m - red.altitude_m > 6000.0

    flank = BVRDuelEnv(
        seed=5,
        randomize=False,
        max_time_s=30.0,
        start_kind="flank_offset",
    )
    flank.reset(seed=5, options={"start_kind": "flank_offset"})
    blue, red = flank.env.agents
    assert abs(float(blue.position_ned_m[1] - red.position_ned_m[1])) > 15_000.0


def test_red_perspective_exposes_own_reward_and_observation() -> None:
    env = BVRDuelEnv(
        seed=12,
        learner_index=1,
        randomize=False,
        max_time_s=30.0,
    )
    observation, info = env.reset(
        seed=12,
        options={"opponent_profile": "aggressive", "opponent_side": 1},
    )
    assert info["learner_index"] == 1
    assert info["opponent_index"] == 0
    assert observation.shape == (len(DUEL_OBSERVATION_NAMES),)
    assert np.all(np.isfinite(observation))
    _set_close_head_on(env, range_km=9.5)
    _observation, reward, terminated, truncated, step_info = env.step(
        OPTION_PRESS_DRY,
        opponent_option=OPTION_PRESS_DRY,
    )
    assert terminated and not truncated
    assert step_info["learner_index"] == 1
    assert step_info["opponent_option_name"] == "PRESS_DRY"
    assert step_info["duel_reward_terms"]["terminal"] == pytest.approx(-60.0)
    assert reward < 0.0


def test_option_crank_directions_are_opposite() -> None:
    env = BVRDuelEnv(seed=4, randomize=False, max_time_s=30.0)
    env.reset(seed=4)
    _set_close_head_on(env, range_km=30.0)
    left, _ = env._option_to_action(0, OPTION_CRANK_LEFT)
    right, _ = env._option_to_action(0, OPTION_CRANK_RIGHT)
    assert left[0] < 0.0
    assert right[0] > 0.0
    assert abs(left[0] + right[0]) < 1e-4


def test_pure_bvr_merge_is_a_penalty_not_a_win() -> None:
    env = BVRDuelEnv(seed=5, randomize=False, max_time_s=30.0)
    env.reset(
        seed=5,
        options={"opponent_profile": "aggressive", "opponent_side": 1},
    )
    _set_close_head_on(env, range_km=9.5)
    _observation, reward, terminated, truncated, info = env.step(
        OPTION_PRESS_DRY
    )
    assert terminated and not truncated
    assert info["termination_reason"] == "wvr_transition"
    assert info["duel_reward_terms"]["terminal"] == pytest.approx(-60.0)
    assert reward < 0.0


def test_teacher_reacts_to_rwr_not_incoming_guidance_truth() -> None:
    env = BVRDuelEnv(seed=6, randomize=False, max_time_s=30.0)
    env.reset(seed=6, options={"opponent_profile": "ace_crank"})
    _set_close_head_on(env, range_km=40.0)
    base = env.env
    base.sensor_model.rwr[0].launch_warning = False
    base.sensor_model.rwr[0].launch_age_s = math.inf
    base.sensor_model.rwr[0].emitter_warning = True
    base.sensor_model.rwr[0].lock_warning = False
    # Even if a simulated incoming missile is guided, no RWR launch history
    # means the sensor-only decision maker must not start notching.
    option = ace_option_for_observation(env)
    assert option not in {
        OPTION_NAMES.index("NOTCH_L"),
        OPTION_NAMES.index("NOTCH_R"),
    }

    base.sensor_model.rwr[0].lock_warning = True
    option = ace_option_for_observation(env)
    assert option not in {
        OPTION_NAMES.index("NOTCH_L"),
        OPTION_NAMES.index("NOTCH_R"),
    }

    base.sensor_model.rwr[0].launch_warning = True
    base.sensor_model.rwr[0].launch_bearing_rad = 0.0
    base.sensor_model.rwr[0].launch_age_s = 0.0
    option = ace_option_for_observation(env)
    assert OPTION_NAMES[option] not in {"NOTCH_L", "NOTCH_R"}

    base.sensor_model.rwr[0].launch_age_s = 1.0
    option = ace_option_for_observation(env)
    assert OPTION_NAMES[option] in {"NOTCH_L", "NOTCH_R"}


def test_option_checkpoint_and_ensemble_roundtrip(tmp_path) -> None:
    first = OptionActorCritic()
    second = OptionActorCritic()
    single_path = tmp_path / "single.pt"
    save_option_checkpoint(single_path, first, {"stage": "test"})
    loaded, metadata = load_option_checkpoint(single_path)
    assert metadata["stage"] == "test"
    assert loaded.observation_dim == len(DUEL_OBSERVATION_NAMES)
    assert loaded.n_options == N_OPTIONS

    ensemble_path = tmp_path / "ensemble.pt"
    save_option_ensemble_checkpoint(
        ensemble_path,
        [first, second],
        [1.0, 1.0],
        {"stage": "test_ensemble", "gate_name": "equal"},
    )
    ensemble, ensemble_metadata = load_option_checkpoint(ensemble_path)
    assert ensemble_metadata["stage"] == "test_ensemble"
    observation = torch.zeros((2, len(DUEL_OBSERVATION_NAMES)))
    action, log_prob, entropy, value = ensemble.act(
        observation,
        deterministic=True,
    )
    assert action.shape == (2,)
    assert log_prob.shape == (2,)
    assert entropy.shape == (2,)
    assert value.shape == (2,)
