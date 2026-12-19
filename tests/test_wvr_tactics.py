from __future__ import annotations

import numpy as np
import torch

from skyweave.core.wvr_tactics import (
    OPTION_BREAK_LEFT,
    OPTION_BREAK_RIGHT,
    OPTION_ENERGY_CLIMB,
    OPTION_LEAD,
    WVR_OPTION_NAMES,
    WVR_TACTICS_OBSERVATION_NAMES,
    WvrTacticsEnv,
    wvr_ace_option_for_observation,
)
from skyweave.training.policy import ActorCritic
from skyweave.training.wvr_tactics import (
    OptionActorCritic,
    load_wvr_moe_checkpoint,
    save_wvr_moe_checkpoint,
)
from skyweave.core.wvr_versus import WvrVersusEnv
from skyweave.training.wvr_hard import (
    WvrHardResidualPolicy,
    load_wvr_hard_checkpoint,
    save_wvr_hard_checkpoint,
)


def test_wvr_tactics_observation_and_distance_curriculum() -> None:
    env = WvrTacticsEnv(
        seed=3,
        randomize=False,
        observation_mode="sensor",
        max_time_s=60.0,
        start_kind="defensive",
    )
    observation, info = env.reset(
        seed=3,
        options={"start_kind": "defensive"},
    )
    assert observation.shape == (len(WVR_TACTICS_OBSERVATION_NAMES),)
    assert len(WVR_OPTION_NAMES) == 8
    assert info["policy_observation_uses_ground_truth_target"] is False
    assert info["start_kind"] == "defensive"
    option = wvr_ace_option_for_observation(env)
    assert option in {OPTION_BREAK_LEFT, OPTION_BREAK_RIGHT}


def test_wvr_teacher_uses_lead_on_six_and_climb_on_low_energy() -> None:
    offensive = WvrTacticsEnv(
        seed=4,
        randomize=False,
        max_time_s=60.0,
        start_kind="offensive",
    )
    offensive.reset(seed=4, options={"start_kind": "offensive"})
    assert wvr_ace_option_for_observation(offensive) == OPTION_LEAD

    low_energy = WvrTacticsEnv(
        seed=5,
        randomize=False,
        max_time_s=60.0,
        start_kind="low_energy",
    )
    low_energy.reset(seed=5, options={"start_kind": "low_energy"})
    assert wvr_ace_option_for_observation(low_energy) == OPTION_ENERGY_CLIMB


def test_wvr_moe_checkpoint_roundtrip(tmp_path) -> None:
    gate = OptionActorCritic(
        observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
        n_options=len(WVR_OPTION_NAMES),
        hidden_sizes=(16, 16),
    )
    expert = ActorCritic(33, 3, hidden_sizes=(16, 16))
    path = tmp_path / "wvr_moe.pt"
    save_wvr_moe_checkpoint(
        path,
        gate,
        expert,
        {"stage": "test", "speed_blend": 0.55},
    )
    loaded, metadata = load_wvr_moe_checkpoint(path)
    assert metadata["speed_blend"] == 0.55
    assert loaded.observation_dim == len(WVR_TACTICS_OBSERVATION_NAMES)
    assert loaded.n_options == len(WVR_OPTION_NAMES)


def test_wvr_versus_env_has_two_independent_sensor_stations() -> None:
    env = WvrVersusEnv(seed=9, max_time_s=30.0)
    env.reset(seed=9)
    blue_obs = env.base_observation(0)
    red_obs = env.base_observation(1)
    assert blue_obs.shape == (33,)
    assert red_obs.shape == (33,)
    assert env.tactic_observation(0, OPTION_LEAD).shape == (
        len(WVR_TACTICS_OBSERVATION_NAMES),
    )
    assert env.tactic_observation(1, OPTION_LEAD).shape == (
        len(WVR_TACTICS_OBSERVATION_NAMES),
    )
    blue_after, red_after, done, info = env.step(
        np.zeros(3, dtype=float),
        np.zeros(3, dtype=float),
    )
    assert blue_after.shape == (33,)
    assert red_after.shape == (33,)
    assert not done
    assert info["time_s"] > 0.0


def test_wvr_versus_scenario_kinds_change_initial_geometry() -> None:
    merge = WvrVersusEnv(seed=9, max_time_s=30.0, start_kind="merge")
    merge.reset(seed=9)
    merge_range = np.linalg.norm(
        merge.world.target.position_ned_m - merge.world.own.position_ned_m
    )
    defensive = WvrVersusEnv(
        seed=9,
        max_time_s=30.0,
        start_kind="defensive",
    )
    defensive.reset(seed=9)
    defensive_range = np.linalg.norm(
        defensive.world.target.position_ned_m
        - defensive.world.own.position_ned_m
    )
    high_low = WvrVersusEnv(
        seed=9,
        max_time_s=30.0,
        start_kind="high_low",
    )
    high_low.reset(seed=9)
    assert merge_range < 2000.0
    assert defensive_range > merge_range
    assert (
        high_low.world.own.altitude_m - high_low.world.target.altitude_m
        > 2000.0
    )


def test_hard_residual_starts_equivalent_to_frozen_king(tmp_path) -> None:
    king = ActorCritic(33, 3, hidden_sizes=(16, 16))
    challenger = WvrHardResidualPolicy(king, hidden_sizes=(16, 16))
    observations = torch.randn((4, len(WVR_TACTICS_OBSERVATION_NAMES)))
    with torch.no_grad():
        challenger_mean = torch.tanh(challenger.actor(observations))
        king_mean = torch.tanh(king.actor(observations[:, :33]))
    assert torch.allclose(challenger_mean, king_mean, atol=1e-6)

    path = tmp_path / "hard.pt"
    save_wvr_hard_checkpoint(
        path,
        challenger,
        {
            "king_checkpoint": "artifacts/ppo_wvr_sensor.pt",
            "stage": "test",
        },
    )
    loaded, metadata = load_wvr_hard_checkpoint(path)
    assert metadata["stage"] == "test"
    assert loaded.observation_dim == len(WVR_TACTICS_OBSERVATION_NAMES)
