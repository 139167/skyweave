from __future__ import annotations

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
