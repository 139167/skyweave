from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from skyweave.core.gym_env import OBSERVATION_NAMES
from skyweave.core.wvr_tactics import (
    OPTION_BREAK_LEFT,
    OPTION_BREAK_RIGHT,
    OPTION_ENERGY_CLIMB,
    OPTION_LAG,
    OPTION_LEAD,
    OPTION_PURE,
    OPTION_SEARCH,
    WVR_N_OPTIONS,
    WVR_OPTION_NAMES,
    WVR_TACTICS_OBSERVATION_NAMES,
    WvrTacticRewardConfig,
    WvrTacticsEnv,
    wvr_ace_option_for_observation,
)
from skyweave.training.policy import ActorCritic, save_policy_checkpoint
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
    WvrResidualActor,
)


def _force_sensor_state(
    env: WvrTacticsEnv,
    *,
    contact: bool,
    engagement_active: bool,
    enemy_gun_threat: bool = False,
) -> SimpleNamespace:
    concepts = SimpleNamespace(
        engagement_active=engagement_active,
        enemy_gun_threat=enemy_gun_threat,
        range_km=2.0,
        closure_mps=0.0,
        speed_mps=260.0,
        energy_advantage_m=0.0,
        angle_off_deg=45.0,
        gun_lead_error_deg=2.0,
        gun_solution_ready=False,
        altitude_m=env.base.world.own.altitude_m,
    )
    target = env.base.world.target if contact else None
    env._perceived = lambda: (concepts if contact else None, target)
    env.contact = contact
    env.engagement_active = engagement_active
    return concepts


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
    assert len(WVR_OPTION_NAMES) == 9
    assert WVR_OPTION_NAMES[OPTION_SEARCH] == "SEARCH"
    assert WVR_N_OPTIONS == 9
    assert info["policy_observation_uses_ground_truth_target"] is False
    assert info["start_kind"] == "defensive"
    option = wvr_ace_option_for_observation(env)
    assert option == OPTION_SEARCH
    _force_sensor_state(
        env,
        contact=True,
        engagement_active=True,
        enemy_gun_threat=True,
    )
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


def test_wvr_no_contact_is_search_and_never_pursuit() -> None:
    env = WvrTacticsEnv(seed=7, randomize=False, max_time_s=30.0)
    env.reset(seed=7)
    _force_sensor_state(env, contact=False, engagement_active=False)
    own = env.base.world.own
    target = env._flight_target(OPTION_LEAD, None, None)
    assert target.heading_rad == pytest.approx(
        np.arctan2(
            np.sin(own.yaw_rad + 0.55),
            np.cos(own.yaw_rad + 0.55),
        )
    )
    assert env._canonical_option(OPTION_LEAD) == OPTION_SEARCH
    assert env._canonical_option(OPTION_PURE) == OPTION_SEARCH
    assert wvr_ace_option_for_observation(env) == OPTION_SEARCH


def test_wvr_pure_never_silently_searches_and_search_requires_contact() -> None:
    env = WvrTacticsEnv(seed=8, randomize=False, max_time_s=30.0)
    env.reset(seed=8)
    _force_sensor_state(env, contact=True, engagement_active=True)
    env.previous_option = OPTION_PURE
    env.option_hold_steps = 5
    assert env._canonical_option(OPTION_SEARCH) == OPTION_LEAD
    search_target = env._flight_target(
        OPTION_PURE,
        env._perceived()[0],
        env.base.world.target,
    )
    own = env.base.world.own
    bearing_to_target = np.arctan2(
        -(env.base.world.target.position_ned_m[1] - own.position_ned_m[1]),
        env.base.world.target.position_ned_m[0] - own.position_ned_m[0],
    )
    assert abs(
        np.arctan2(
            np.sin(search_target.heading_rad - bearing_to_target),
            np.cos(search_target.heading_rad - bearing_to_target),
        )
    ) < 0.3


def test_wvr_dwell_blocks_switch_but_threat_preempts() -> None:
    env = WvrTacticsEnv(seed=9, randomize=False, max_time_s=30.0)
    env.reset(seed=9)
    _force_sensor_state(env, contact=True, engagement_active=True)
    env.previous_option = OPTION_LEAD
    env.option_hold_steps = 1
    assert env._canonical_option(OPTION_LAG) == OPTION_LEAD

    _force_sensor_state(
        env,
        contact=True,
        engagement_active=True,
        enemy_gun_threat=True,
    )
    assert env._canonical_option(OPTION_LAG) == OPTION_LAG


def test_wvr_timeout_is_mission_failure_not_better_than_death() -> None:
    cfg = WvrTacticRewardConfig()
    assert cfg.timeout_penalty <= cfg.death_penalty
    assert cfg.timeout_penalty < 0.0
    assert cfg.win_bonus > 0.0
    assert cfg.gun_solution_bonus_per_step > 0.0
    assert cfg.reacquisition_bonus > 0.0


def test_wvr_observation_includes_memory_and_missing_bearing_cue() -> None:
    env = WvrTacticsEnv(seed=10, randomize=False, max_time_s=30.0)
    env.reset(seed=10)
    names = list(WVR_TACTICS_OBSERVATION_NAMES)
    assert len(names) == 59
    assert names[-1] == "tactic_previous_SEARCH"
    assert "tactic_time_since_contact_norm" in names
    assert "tactic_last_seen_bearing_error_norm" in names
    assert "tactic_last_seen_bearing_valid" in names
    assert "tactic_track_age_norm" in names
    _force_sensor_state(env, contact=False, engagement_active=False)
    env.previous_option = OPTION_SEARCH
    env.last_seen_bearing_rad = None
    env.time_since_contact_s = 4.0
    observation = env._observation()
    assert observation.shape == (59,)
    assert observation[names.index("tactic_last_seen_bearing_valid")] == 0.0
    assert observation[names.index("tactic_last_seen_bearing_error_norm")] == 0.0
    assert observation[names.index("tactic_previous_SEARCH")] > 0.5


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


def test_wvr_moe_checkpoint_rejects_changed_names(tmp_path) -> None:
    gate = OptionActorCritic(
        observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
        n_options=len(WVR_OPTION_NAMES),
        hidden_sizes=(16, 16),
    )
    expert = ActorCritic(33, 3, hidden_sizes=(16, 16))
    path = tmp_path / "wvr_moe_bad.pt"
    save_wvr_moe_checkpoint(path, gate, expert, {"stage": "test"})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["observation_names"] = list(
        reversed(WVR_TACTICS_OBSERVATION_NAMES)
    )
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_wvr_moe_checkpoint(path)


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
    assert defensive_range > 1000.0
    assert abs(defensive_range - merge_range) > 50.0
    assert (
        high_low.world.own.altitude_m - high_low.world.target.altitude_m
        > 2000.0
    )


def test_wvr_defensive_start_is_recoverable_by_visual_search() -> None:
    env = WvrTacticsEnv(
        seed=11,
        randomize=False,
        max_time_s=60.0,
        observation_mode="sensor",
        start_kind="defensive",
    )
    env.reset(seed=11, options={"start_kind": "defensive"})
    initial_range = float(
        np.linalg.norm(
            env.base.world.target.position_ned_m
            - env.base.world.own.position_ned_m
        )
    )
    assert initial_range > 2500.0
    assert wvr_ace_option_for_observation(env) == OPTION_SEARCH
    reacquired = False
    termination_reason = None
    for _ in range(120):
        option = wvr_ace_option_for_observation(env)
        _, _, terminated, truncated, info = env.step(option)
        if env.contact:
            reacquired = True
        if terminated or truncated:
            termination_reason = info.get("termination_reason")
            break
    assert reacquired
    assert termination_reason == "gun_hit"


def test_hard_residual_starts_equivalent_to_frozen_king(tmp_path) -> None:
    king = ActorCritic(33, 3, hidden_sizes=(16, 16))
    challenger = WvrHardResidualPolicy(king, hidden_sizes=(16, 16))
    observations = torch.randn((4, len(WVR_TACTICS_OBSERVATION_NAMES)))
    base_indices = [
        WVR_TACTICS_OBSERVATION_NAMES.index(name)
        for name in OBSERVATION_NAMES
    ]
    assert challenger.actor._base_index.tolist() == base_indices
    with torch.no_grad():
        challenger_mean = torch.tanh(challenger.actor(observations))
        king_mean = torch.tanh(
            king.actor(observations.index_select(1, torch.tensor(base_indices)))
        )
    assert torch.allclose(challenger_mean, king_mean, atol=1e-6)

    king_path = tmp_path / "king.pt"
    save_policy_checkpoint(king_path, king, {"stage": "king"})
    path = tmp_path / "hard.pt"
    save_wvr_hard_checkpoint(
        path,
        challenger,
        {
            "king_checkpoint": str(king_path),
            "stage": "test",
        },
    )
    loaded, metadata = load_wvr_hard_checkpoint(path)
    assert metadata["stage"] == "test"
    assert loaded.observation_dim == len(WVR_TACTICS_OBSERVATION_NAMES)


def test_residual_actor_selects_features_by_index_not_position() -> None:
    base_actor = ActorCritic(2, 3, hidden_sizes=(8,)).actor
    actor = WvrResidualActor(
        base_actor,
        base_feature_indices=(4, 1),
        residual_feature_indices=(0, 2, 3),
    )
    observations = torch.randn((3, 5))
    with torch.no_grad():
        expected = base_actor(observations[:, [4, 1]])
        actual = actor(observations)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_wvr_replay_runner_initializes_adapter_and_memory() -> None:
    from skyweave.core.gym_env import AirCombatEnv
    from skyweave.core.simulation import SCENARIOS
    from skyweave.replay.wvr_tactics import _Runner

    policy = OptionActorCritic(
        observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
        n_options=len(WVR_OPTION_NAMES),
        hidden_sizes=(8, 8),
    )
    runner = _Runner(policy)
    env = AirCombatEnv(SCENARIOS["wvr"], observation_mode="sensor")
    observation, _ = env.reset(seed=2)
    action = runner(env, observation)
    assert action.shape == (3,)
    assert runner.adapter is not None
    assert runner.adapter.base is env
    assert hasattr(runner.adapter, "time_since_contact_s")
    assert hasattr(runner.adapter, "option_hold_steps")
    assert hasattr(runner.adapter, "last_seen_bearing_rad")
    assert runner.last_option in range(len(WVR_OPTION_NAMES))


def test_wvr_versus_tactic_step_is_symmetric_and_honors_timeout() -> None:
    env = WvrVersusEnv(seed=23, max_time_s=2.0)
    env.reset(seed=23)
    assert env.world.scenario.max_time_s == pytest.approx(2.0)
    while not env.done:
        blue_obs, red_obs, blue_reward, red_reward, done, info = (
            env.tactic_step(OPTION_PURE, OPTION_PURE)
        )
        assert blue_obs.shape == (len(WVR_TACTICS_OBSERVATION_NAMES),)
        assert red_obs.shape == (len(WVR_TACTICS_OBSERVATION_NAMES),)
        assert np.isfinite(blue_reward)
        assert np.isfinite(red_reward)
        for key in (
            "blue_option",
            "red_option",
            "blue_option_name",
            "red_option_name",
            "blue_flight_target",
            "red_flight_target",
            "tactic_action_blue",
            "tactic_action_red",
            "blue_reward_terms",
            "red_reward_terms",
        ):
            assert key in info
        assert set(info["blue_flight_target"]) >= {
            "heading_rad",
            "altitude_m",
            "speed_mps",
            "flight_path_angle_rad",
        }
        assert set(info["blue_reward_terms"]) >= {
            "potential_shaping",
            "option_switch",
            "burst",
            "gun_solution",
            "reacquire",
            "terminal",
        }
    assert info["termination_reason"] in {
        "timeout",
        "gun_hit",
        "blue_shot_down",
        "target_altitude_loss",
        "own_altitude_loss",
        "mutual_gun_hit",
        "mutual_gun_solution",
    }
    assert env.time_s <= 2.0 + 1e-6


def test_wvr_option_match_and_versus_episode_replay_builder() -> None:
    from skyweave.replay.wvr_tactics import record_wvr_versus_episode
    from skyweave.training.wvr_tactics import evaluate_wvr_option_match

    policy = OptionActorCritic(
        observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
        n_options=WVR_N_OPTIONS,
        hidden_sizes=(16, 16),
        exploration_mix=0.0,
    )
    report = evaluate_wvr_option_match(
        policy,
        policy,
        episodes=1,
        seed=41,
        max_time_s=2.0,
    )
    assert report["episodes"] == 1
    assert (
        report["candidate_a_direct_wins"]
        + report["candidate_b_direct_wins"]
        + report["mutual_rate"] * 1.0
        + report["timeout_rate"]
        == pytest.approx(1.0)
    )
    episode = record_wvr_versus_episode(
        policy,
        policy,
        seed=41,
        max_time_s=2.0,
    )
    assert episode.segments
    assert episode.termination_reason is not None
    segment = episode.segments[0]
    assert np.isfinite(float(segment.flight_target["heading_rad"]))
    assert segment.decision is not None
    assert segment.decision["selected_skill"] in WVR_OPTION_NAMES
    assert segment.end_time_s <= 2.0 + 1e-6


def test_wvr_league_selects_king_and_evaluates_against_initial_king(
    tmp_path,
) -> None:
    from skyweave.training.wvr_league import (
        WvrLeagueConfig,
        train_wvr_selfplay_league,
    )
    from skyweave.training.wvr_tactics import (
        load_wvr_tactics_checkpoint,
        save_wvr_tactics_checkpoint,
    )

    king = OptionActorCritic(
        observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
        n_options=WVR_N_OPTIONS,
        hidden_sizes=(16, 16),
        exploration_mix=0.0,
    )
    king_path = tmp_path / "king_init.pt"
    save_wvr_tactics_checkpoint(
        king_path,
        king,
        {"stage": "test_initial_king"},
    )
    config = WvrLeagueConfig(
        generations=1,
        candidates_per_generation=1,
        iteration_steps=128,
        num_envs=2,
        rollout_steps=32,
        hidden_sizes=(16, 16),
        tournament_episodes=1,
        final_eval_episodes=1,
        eval_interval=64,
        eval_episodes=1,
        max_time_s=2.0,
        seed=53,
        teacher_opponent_probability=0.5,
    )
    summary = train_wvr_selfplay_league(
        config,
        tmp_path / "league",
        initial_king_checkpoint=king_path,
    )
    assert summary["initial_king_checkpoint"] == str(king_path)
    assert summary["king"] in {"g1_c0", "initial_king"}
    assert "initial_king" in summary["generations"][0]["standings"]
    assert tmp_path.joinpath("league", "king.pt").exists()
    assert summary["self_play_eval"]["episodes"] == 1
    if summary["king"] != "initial_king":
        assert summary["vs_initial_king"]["episodes"] == 1
    loaded, metadata = load_wvr_tactics_checkpoint(
        tmp_path / "league" / "king.pt"
    )
    assert loaded.observation_dim == len(WVR_TACTICS_OBSERVATION_NAMES)
    assert metadata["stage"] == "wvr_league_king"
    assert summary["config"]["teacher_opponent_probability"] == 0.5


def test_wvr_league_refuses_a_single_side_champion(tmp_path, monkeypatch) -> None:
    from skyweave.training import wvr_league
    from skyweave.training.wvr_tactics import (
        OptionActorCritic,
        save_wvr_tactics_checkpoint,
    )

    def save(path):
        model = OptionActorCritic(
            observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
            n_options=WVR_N_OPTIONS,
            hidden_sizes=(16, 16),
            exploration_mix=0.0,
        )
        save_wvr_tactics_checkpoint(path, model, {"stage": "test"})
        return path

    old = save(tmp_path / "old.pt")
    biased = save(tmp_path / "biased.pt")

    def biased_match(*_args, paired=False, **_kwargs):
        assert paired is True
        return {
            "candidate_a_direct_wins": 2,
            "candidate_b_direct_wins": 2,
            "pairing": {
                "by_candidate_a_side": {
                    "blue": {"candidate_a_direct_wins": 0, "candidate_b_direct_wins": 2},
                    "red": {"candidate_a_direct_wins": 2, "candidate_b_direct_wins": 0},
                }
            },
        }

    monkeypatch.setattr(wvr_league, "evaluate_wvr_option_match", biased_match)
    champion, table = wvr_league._run_wvr_round_robin(
        {"initial_king": old, "biased": biased},
        episodes=2,
        seed=1,
        max_time_s=10.0,
    )
    assert champion == "initial_king"
    assert table["standings"]["biased"]["balanced_wins"] == 0
    assert wvr_league.WvrLeagueConfig().randomize_rotation is True


def test_wvr_v3_local_observation_checkpoint_and_adapter(tmp_path) -> None:
    from skyweave.core.wvr_tactics import WVR_V3_OBSERVATION_NAMES
    from skyweave.core.wvr_versus import WvrVersusEnv
    from skyweave.evaluation.wvr import WvrDuel, WvrOptionPilot
    from skyweave.training.wvr_tactics import (
        OptionActorCritic,
        load_wvr_tactics_checkpoint,
        save_wvr_tactics_checkpoint,
    )

    policy = OptionActorCritic(
        observation_dim=len(WVR_V3_OBSERVATION_NAMES),
        n_options=WVR_N_OPTIONS,
        hidden_sizes=(16, 16),
        exploration_mix=0.0,
    )
    path = tmp_path / "v3.pt"
    save_wvr_tactics_checkpoint(
        path, policy, {"stage": "test", "observation_schema": "v3"}
    )
    loaded, metadata = load_wvr_tactics_checkpoint(path)
    assert loaded.observation_dim == len(WVR_V3_OBSERVATION_NAMES) == 57
    assert metadata["observation_schema"] == "v3"
    assert tuple(metadata["observation_names"]) == WVR_V3_OBSERVATION_NAMES

    pilot = WvrOptionPilot(loaded, observation_schema="v3")
    assert pilot.size == 57 and pilot.observation_schema == "v3"
    env = WvrVersusEnv(observation_schema="v3", max_time_s=2.0)
    duel = WvrDuel(env, pilot, WvrOptionPilot(loaded, observation_schema="v3"))
    duel.reset(seed=1)
    assert duel.step()[0].shape == (57,)
    with pytest.raises(ValueError, match="schema"):
        WvrDuel(env, WvrOptionPilot(loaded, observation_schema="v2"), pilot)
