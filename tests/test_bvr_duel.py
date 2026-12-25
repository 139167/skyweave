from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from skyweave.core.bvr import SENSOR_BVR_OBSERVATION_NAMES
from skyweave.core.bvr_duel import (
    BVR_DUEL_LOCAL_OBSERVATION_NAMES,
    BVR_DUEL_OBSERVATION_SCHEMAS,
    DUEL_OBSERVATION_NAMES,
    N_OPTIONS,
    OPTION_BEAM_LEFT,
    OPTION_BEAM_RIGHT,
    OPTION_CRANK_LEFT,
    OPTION_CRANK_RIGHT,
    OPTION_LAUNCH_INTERCEPT,
    OPTION_NAMES,
    OPTION_NOTCH_LEFT,
    OPTION_NOTCH_RIGHT,
    OPTION_PRESS_DRY,
    BVRDuelEnv,
    OptionDuelRewardConfig,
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
    assert observation.shape == (82,)
    assert np.all(np.isfinite(observation))
    assert info["opponent_profile"] == "ace_crank"
    assert info["opponent_side"] == -1
    assert "duel_incoming_guided" not in DUEL_OBSERVATION_NAMES
    assert "duel_rwr_launch_warning" in DUEL_OBSERVATION_NAMES
    assert "duel_own_missile_age_norm" in DUEL_OBSERVATION_NAMES
    assert not any(
        "incoming" in name for name in SENSOR_BVR_OBSERVATION_NAMES
    )
    assert not any(
        "incoming" in name
        for name in DUEL_OBSERVATION_NAMES[
            len(SENSOR_BVR_OBSERVATION_NAMES) :
        ]
    )
    assert env.observation_space.shape == observation.shape


def test_local_bvr_observation_rotates_relative_track_and_removes_heading() -> None:
    schema = "bvr_local_v1"
    names = BVR_DUEL_OBSERVATION_SCHEMAS[schema]
    assert names == BVR_DUEL_LOCAL_OBSERVATION_NAMES
    assert len(names) == 80
    assert "sin_yaw" not in names and "cos_yaw" not in names
    assert "relative_north_norm" not in names
    assert "relative_east_norm" not in names
    assert "relative_forward_norm" in names
    assert "relative_right_norm" in names

    world = BVRDuelEnv(seed=17, randomize=False, max_time_s=20.0)
    local = BVRDuelEnv(
        seed=17,
        randomize=False,
        max_time_s=20.0,
        observation_schema=schema,
    )
    world.reset(seed=17, options={"opponent_profile": "ace_crank", "opponent_side": -1})
    local_observation, info = local.reset(
        seed=17,
        options={"opponent_profile": "ace_crank", "opponent_side": -1},
    )
    assert local_observation.shape == (len(names),)
    assert local.observation_space.shape == local_observation.shape
    assert np.isfinite(local_observation).all()
    assert info["observation_names"] == names

    raw_index = {name: index for index, name in enumerate(SENSOR_BVR_OBSERVATION_NAMES)}
    raw = world._observation_for(0, OPTION_PRESS_DRY)
    own = world.env.agents[0]
    north = float(raw[raw_index["relative_north_norm"]])
    east = float(raw[raw_index["relative_east_norm"]])
    cosine, sine = math.cos(own.yaw_rad), math.sin(own.yaw_rad)
    local_index = {name: index for index, name in enumerate(names)}
    assert local_observation[local_index["relative_forward_norm"]] == pytest.approx(
        cosine * north + sine * east, abs=1e-6
    )
    assert local_observation[local_index["relative_right_norm"]] == pytest.approx(
        -sine * north + cosine * east, abs=1e-6
    )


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
        OPTION_PRESS_DRY,
        opponent_option=OPTION_PRESS_DRY,
    )
    assert terminated and not truncated
    assert info["termination_reason"] == "wvr_transition"
    assert info["duel_reward_terms"]["terminal"] == pytest.approx(-60.0)
    assert reward < 0.0


def test_launch_gate_respects_dlz_threshold() -> None:
    env = BVRDuelEnv(seed=11, randomize=False, max_time_s=30.0)
    env.reset(seed=11)
    _set_close_head_on(env, range_km=40.0)
    env.env.launch_ready_for = lambda index: True
    env.env.agents[0].missiles = 2
    env._dlz_quality = lambda index: 0.5
    env.launch_dlz_threshold = 0.9
    action, dlz = env._option_to_action(0, OPTION_LAUNCH_INTERCEPT)
    assert dlz == pytest.approx(0.5)
    assert action[3] == pytest.approx(0.0)

    env.launch_dlz_threshold = 0.4
    action, _ = env._option_to_action(0, OPTION_LAUNCH_INTERCEPT)
    assert action[3] == pytest.approx(-1.0)


def test_beam_and_notch_produce_different_flight_commands() -> None:
    env = BVRDuelEnv(seed=13, randomize=False, max_time_s=30.0)
    env.reset(seed=13)
    _set_close_head_on(env, range_km=30.0)
    env.env.sensor_model.rwr[0].launch_warning = False
    env.env.sensor_model.rwr[0].emitter_warning = False
    beam, _ = env._option_to_action(0, OPTION_BEAM_LEFT)
    notch, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert not np.allclose(beam[:3], notch[:3])
    assert notch[1] < beam[1]
    assert notch[2] > beam[2]


def test_chaff_requires_notch_recent_warning_and_cooldown() -> None:
    env = BVRDuelEnv(seed=14, randomize=False, max_time_s=30.0)
    env.reset(seed=14)
    _set_close_head_on(env, range_km=30.0)
    base = env.env
    rwr = base.sensor_model.rwr[0]
    own = base.agents[0]
    own.flares = 4
    rwr.launch_warning = True
    rwr.launch_age_s = 2.0
    rwr.launch_strength = 0.90
    rwr.launch_bearing_rad = 0.0
    base.countermeasure_cooldown_s[0] = 0.0

    for non_notch in (
        OPTION_BEAM_LEFT,
        OPTION_BEAM_RIGHT,
        OPTION_CRANK_LEFT,
        OPTION_CRANK_RIGHT,
        OPTION_PRESS_DRY,
    ):
        action, _ = env._option_to_action(0, non_notch)
        assert action[3] != pytest.approx(1.0)

    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(1.0)

    base.countermeasure_cooldown_s[0] = 0.5
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)

    base.countermeasure_cooldown_s[0] = 0.0
    rwr.launch_strength = 0.30
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)

    rwr.launch_strength = 0.90
    rwr.launch_age_s = 20.0
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)

    rwr.launch_age_s = 2.0
    rwr.launch_warning = False
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)

    rwr.launch_warning = True
    own.flares = 0
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)


def test_chaff_releases_one_packet_per_launch_warning() -> None:
    env = BVRDuelEnv(seed=16, randomize=False, max_time_s=30.0)
    env.reset(seed=16)
    _set_close_head_on(env, range_km=30.0)
    base = env.env
    rwr = base.sensor_model.rwr[0]
    own = base.agents[0]
    own.flares = 4
    rwr.launch_warning = True
    rwr.launch_age_s = 2.0
    rwr.launch_strength = 0.90
    rwr.launch_bearing_rad = 0.0
    base.countermeasure_cooldown_s[0] = 0.0

    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(1.0)
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)

    rwr.launch_age_s = 0.8
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(1.0)
    rwr.launch_age_s = 1.2
    action, _ = env._option_to_action(0, OPTION_NOTCH_LEFT)
    assert action[3] == pytest.approx(0.0)


def test_safety_supervisor_allows_beam_defense() -> None:
    env = BVRDuelEnv(seed=17, randomize=False, max_time_s=30.0)
    env.reset(seed=17)
    _set_close_head_on(env, range_km=30.0)
    base = env.env
    rwr = base.sensor_model.rwr[0]
    rwr.launch_warning = True
    rwr.launch_age_s = 2.0
    rwr.launch_bearing_rad = 0.0
    assert env._supervised_option(OPTION_BEAM_LEFT) == OPTION_BEAM_LEFT
    assert env._supervised_option(OPTION_PRESS_DRY) in {
        OPTION_BEAM_LEFT,
        OPTION_BEAM_RIGHT,
    }


def test_bvr_timeout_is_not_better_than_death_and_support_is_rewarded() -> None:
    cfg = OptionDuelRewardConfig()
    assert cfg.timeout_penalty <= cfg.death_penalty
    assert cfg.timeout_penalty < 0.0
    assert cfg.support_step_bonus > 0.0
    assert cfg.unavoidable_illumination_break_penalty > (
        cfg.illumination_break_penalty
    )
    assert cfg.chaff_cost < 0.0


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
    base.sensor_model.rwr[0].launch_strength = 0.0
    option = ace_option_for_observation(env)
    assert OPTION_NAMES[option] in {"BEAM_L", "BEAM_R"}

    base.sensor_model.rwr[0].launch_strength = 0.90
    base.agents[0].flares = 4
    base.countermeasure_cooldown_s[0] = 0.0
    option = ace_option_for_observation(env)
    assert OPTION_NAMES[option] in {"NOTCH_L", "NOTCH_R"}


def test_teacher_supports_own_missile_unless_incoming_is_more_urgent() -> None:
    env = BVRDuelEnv(seed=15, randomize=False, max_time_s=30.0)
    env.reset(seed=15, options={"opponent_profile": "ace_crank"})
    _set_close_head_on(env, range_km=40.0)
    base = env.env
    rwr = base.sensor_model.rwr[0]
    rwr.launch_warning = True
    rwr.launch_age_s = 2.0
    rwr.launch_strength = 0.90
    rwr.launch_bearing_rad = 0.0
    base.radar_lock[0] = True
    env.previous_option = OPTION_PRESS_DRY
    missile = SimpleNamespace(missile_id=101, age_s=5.0)
    base.outgoing_missiles_for = (
        lambda index, _m=missile: [_m] if index == 0 else []
    )
    base.missile_guidance_flags = lambda missile_id: SimpleNamespace(
        guided=True
    )
    supported = ace_option_for_observation(env)
    assert supported in {OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT}

    missile.age_s = 1.5
    urgent = ace_option_for_observation(env)
    assert urgent in {OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT}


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

    local = OptionActorCritic(
        observation_dim=len(BVR_DUEL_LOCAL_OBSERVATION_NAMES),
        observation_names=BVR_DUEL_LOCAL_OBSERVATION_NAMES,
    )
    local_path = tmp_path / "local.pt"
    save_option_checkpoint(local_path, local, {"stage": "local"})
    loaded_local, local_metadata = load_option_checkpoint(local_path)
    assert local_metadata["observation_schema"] == "bvr_local_v1"
    assert loaded_local.observation_dim == 80
    assert loaded_local.observation_names == BVR_DUEL_LOCAL_OBSERVATION_NAMES


def test_option_checkpoint_rejects_changed_names(tmp_path) -> None:
    policy = OptionActorCritic()
    path = tmp_path / "bad_obs.pt"
    save_option_checkpoint(path, policy, {"stage": "test"})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["observation_names"] = list(reversed(DUEL_OBSERVATION_NAMES))
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_option_checkpoint(path)

    path = tmp_path / "bad_options.pt"
    save_option_checkpoint(path, policy, {"stage": "test"})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["option_names"] = list(reversed(OPTION_NAMES))
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_option_checkpoint(path)


def test_bvr_bc_launch_weight_is_configurable_and_validated() -> None:
    from skyweave.training.bvr_duel import DuelPPOConfig, _train_bc

    assert DuelPPOConfig().bc_launch_weight == 1.0
    assert DuelPPOConfig().dagger_rounds == 0
    assert DuelPPOConfig(dagger_rounds=2, dagger_steps=128).dagger_steps == 128
    assert DuelPPOConfig(bc_launch_weight=4.0).bc_launch_weight == 4.0
    with pytest.raises(ValueError, match="launch_weight"):
        _train_bc(
            OptionActorCritic(),
            observations=np.zeros((1, 82), dtype=np.float32),
            actions=np.zeros((1,), dtype=np.int64),
            epochs=0,
            batch_size=1,
            learning_rate=1e-3,
            label_smoothing=0.0,
            device=torch.device("cpu"),
            launch_weight=0.0,
        )


def test_bvr_selfplay_from_initial_king_skips_static_teacher(tmp_path) -> None:
    from skyweave.training.bvr_duel import (
        DuelPPOConfig,
        OptionActorCritic,
        save_option_checkpoint,
        train_selfplay_option_policy,
    )

    king = OptionActorCritic()
    king_path = tmp_path / "king.pt"
    save_option_checkpoint(king_path, king, {"stage": "test_king"})
    config = DuelPPOConfig(
        total_steps=64,
        num_envs=2,
        rollout_steps=32,
        bc_steps=8,
        bc_epochs=1,
        behavior_coef=0.0,
        eval_interval=64,
        eval_episodes_per_profile=1,
        max_time_s=10.0,
        seed=31,
    )
    summary = train_selfplay_option_policy(
        config,
        tmp_path / "run",
        init_checkpoint=king_path,
        frozen_opponent_fraction=1.0,
    )
    assert summary["teacher_accuracy"] == 0.0
    assert summary["history"]
    assert all(
        row["teacher_action_fraction"] == 0.0
        for row in summary["history"]
    )


def test_bvr_league_with_initial_king_learns_against_model_king(
    tmp_path,
) -> None:
    from skyweave.training.bvr_duel import (
        LeagueConfig,
        OptionActorCritic,
        load_option_checkpoint,
        save_option_checkpoint,
        train_selfplay_league,
    )

    king = OptionActorCritic()
    king_path = tmp_path / "king.pt"
    save_option_checkpoint(king_path, king, {"stage": "test_king"})
    config = LeagueConfig(
        generations=1,
        candidates_per_generation=1,
        generation1_steps=64,
        iteration_steps=64,
        bc_steps=8,
        bc_epochs=1,
        num_envs=2,
        rollout_steps=32,
        eval_interval=64,
        inner_eval_episodes=1,
        tournament_episodes=1,
        final_eval_episodes=1,
        max_time_s=10.0,
        seed=37,
    )
    summary = train_selfplay_league(
        config,
        tmp_path / "league",
        initial_king_checkpoint=king_path,
    )
    assert summary["initial_king_checkpoint"] == str(king_path)
    assert summary["king"] in {"g1_c0", "initial_king"}
    assert "initial_king" in summary["generations"][0]["standings"]
    assert summary["king_checkpoint"] == str(
        tmp_path / "league" / "king.pt"
    )
    assert tmp_path.joinpath("league", "king.pt").exists()
    candidate_path = tmp_path / "league" / "g1_c0" / "checkpoints" / "latest.pt"
    _policy, metadata = load_option_checkpoint(candidate_path)
    assert metadata["init_checkpoint"] == str(king_path)
    assert metadata["config"]["behavior_coef"] == 0.0
    if summary["king"] != "initial_king":
        assert summary["vs_initial_king"]["episodes"] == 1
