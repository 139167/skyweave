from __future__ import annotations

import numpy as np

from skyweave.core.a2a import (
    A2A_BVR_SLICE,
    A2A_OBSERVATION_NAMES,
    A2A_WVR_SLICE,
    A2AEnv,
)
from skyweave.core.bvr import BVR_OBSERVATION_NAMES
from skyweave.core.gym_env import OBSERVATION_NAMES, AirCombatEnv
from skyweave.core.missiles import MissileState
from skyweave.training.a2a import (
    HierarchicalA2APolicy,
    evaluate_a2a_hierarchical,
)
from skyweave.training.policy import ActorCritic


def _set_bvr_geometry(
    env: A2AEnv,
    *,
    range_km: float = 8.0,
    closing: bool = True,
    red_missiles: int = 0,
    blue_missiles: int = 0,
    red_flares: int | None = None,
) -> None:
    blue, red = env.bvr.agents
    half = range_km * 500.0
    blue.position_ned_m = np.array([-half, 0.0, -8000.0])
    red.position_ned_m = np.array([half, 0.0, -8000.0])
    if closing:
        blue.velocity_ned_mps = np.array([260.0, 0.0, 0.0])
        red.velocity_ned_mps = np.array([-260.0, 0.0, 0.0])
        blue.yaw_rad = 0.0
        red.yaw_rad = np.pi
    else:
        blue.velocity_ned_mps = np.array([-220.0, 0.0, 0.0])
        red.velocity_ned_mps = np.array([220.0, 0.0, 0.0])
        blue.yaw_rad = np.pi
        red.yaw_rad = 0.0
    blue.pitch_rad = 0.0
    red.pitch_rad = 0.0
    blue.missiles = blue_missiles
    red.missiles = red_missiles
    if red_flares is not None:
        red.flares = red_flares
    env.bvr._update_radar_locks()


def test_wvr_reset_from_state_preserves_full_aircraft_state() -> None:
    source = A2AEnv(seed=0, randomize=False)
    source.reset(seed=0)
    _set_bvr_geometry(source, range_km=8.5, closing=False)
    own = source.bvr.agents[0].copy()
    target = source.bvr.agents[1].copy()
    own.fuel_fraction = 0.73
    own.ammo_fraction = 0.61
    own.health = 0.88
    own.flares = 7
    own.missiles = 2
    target.fuel_fraction = 0.64
    target.ammo_fraction = 0.52
    target.health = 0.79
    target.flares = 3
    target.missiles = 1

    env = AirCombatEnv()
    observation, info = env.reset_from_state(
        own,
        target,
        seed=7,
        max_time_s=60.0,
        require_merge=False,
        reactive_target=True,
    )
    assert observation.shape == (len(OBSERVATION_NAMES),)
    assert np.isfinite(observation).all()
    assert info["state_source"] == "injected"
    assert not info["require_merge"]
    assert env.world.engagement_active
    assert np.allclose(env.world.own.position_ned_m, own.position_ned_m)
    assert np.allclose(env.world.target.velocity_ned_mps, target.velocity_ned_mps)
    assert env.world.own.fuel_fraction == 0.73
    assert env.world.own.ammo_fraction == 0.61
    assert env.world.own.health == 0.88
    assert env.world.own.flares == 7
    assert env.world.own.missiles == 2
    assert env.world.target.health == 0.79


def test_a2a_closing_handoff_preserves_state_and_switches_expert() -> None:
    env = A2AEnv(seed=0, randomize=False)
    observation, info = env.reset(seed=0)
    assert observation.shape == (len(A2A_OBSERVATION_NAMES),)
    assert len(A2A_OBSERVATION_NAMES) == 88
    assert len(BVR_OBSERVATION_NAMES) == A2A_BVR_SLICE.stop
    assert len(OBSERVATION_NAMES) == (
        A2A_WVR_SLICE.stop - A2A_WVR_SLICE.start
    )
    assert info["phase"] == "bvr"
    assert info["router_decision"]["selected_expert"] == "BVR"
    assert np.all(observation[A2A_WVR_SLICE] == 0.0)
    assert observation[-2] == 1.0 and observation[-1] == 0.0
    assert np.allclose(
        observation[A2A_BVR_SLICE],
        env.expert_observation("bvr"),
    )

    _set_bvr_geometry(env, range_km=8.0, closing=True)
    observation, reward, terminated, truncated, info = env.step(
        np.zeros(4, dtype=np.float32)
    )
    transition_states = [agent.copy() for agent in env.bvr.agents]
    assert not terminated and not truncated
    assert env.phase == "wvr"
    assert info["phase"] == "wvr"
    assert info["reward_source_phase"] == "bvr"
    assert info["router_decision"]["selected_expert"] == "WVR"
    assert info["handoff"]["require_merge"]
    assert env.wvr.scenario.require_merge
    assert len(info["phase_history"]) == 1
    assert np.allclose(
        env.wvr.world.own.position_ned_m,
        transition_states[0].position_ned_m,
    )
    assert np.allclose(
        env.wvr.world.target.position_ned_m,
        transition_states[1].position_ned_m,
    )
    assert np.all(observation[A2A_BVR_SLICE] == 0.0)
    assert np.any(observation[A2A_WVR_SLICE] != 0.0)
    assert observation[-1] == 1.0 and observation[-2] == 0.0
    assert "bvr__wvr_transition" not in info["reward_terms"]
    assert not any(key.startswith("a2a__") for key in info["reward_terms"])
    assert np.isclose(reward, sum(info["reward_terms"].values()))


def test_a2a_nonclosing_handoff_activates_guns_immediately() -> None:
    env = A2AEnv(seed=1, randomize=False)
    env.reset(seed=1)
    _set_bvr_geometry(env, range_km=8.0, closing=False)
    _, _, terminated, truncated, info = env.step(
        np.zeros(4, dtype=np.float32)
    )
    assert not terminated and not truncated
    assert env.phase == "wvr"
    assert not info["handoff"]["require_merge"]
    assert env.wvr.world.engagement_active
    assert not env.wvr.scenario.require_merge


def test_a2a_direct_bvr_win_uses_one_canonical_terminal_reward() -> None:
    env = A2AEnv(seed=4, randomize=False, max_bvr_time_s=120.0)
    env.reset(seed=4)
    _set_bvr_geometry(
        env,
        range_km=50.0,
        closing=True,
        red_missiles=0,
        red_flares=0,
    )
    red = env.bvr.agents[1]
    missile = MissileState(
        missile_id=77,
        owner_index=0,
        target_index=1,
        position_ned_m=red.position_ned_m + np.array([20.0, 0.0, 0.0]),
        velocity_ned_mps=np.array([-900.0, 0.0, 0.0]),
        age_s=10.0,
    )
    env.bvr.missiles.append(missile)
    env.bvr._missile_guidance[77] = (True, True, True)
    env.bvr._missile_guidance_previous[77] = True

    _, reward, terminated, truncated, info = env.step(
        np.zeros(4, dtype=np.float32)
    )
    assert terminated and not truncated
    assert info["final_result"] == "blue_win"
    assert info["resolution_phase"] == "bvr"
    assert info["resolution_reason"] == "blue_win"
    assert not info["phase_history"]
    assert "bvr__kill" not in info["reward_terms"]
    assert info["reward_terms"]["bvr__missile_hit"] == 60.0
    assert info["reward_terms"]["a2a__win"] == 200.0
    assert np.isclose(reward, sum(info["reward_terms"].values()))


def test_a2a_wvr_win_replaces_wvr_terminal_reward() -> None:
    env = A2AEnv(seed=2, randomize=False)
    env.reset(seed=2)
    _set_bvr_geometry(env, range_km=8.0, closing=True)
    env.step(np.zeros(4, dtype=np.float32))
    assert env.phase == "wvr"

    # Force the WVR referee to end on target loss in this reward-path test.
    env.wvr.world.target.alive = False
    _, reward, terminated, truncated, info = env.step(
        np.zeros(3, dtype=np.float32)
    )
    assert terminated and not truncated
    assert info["final_result"] == "blue_win"
    assert info["resolution_phase"] == "wvr"
    assert info["resolution_reason"] == "target_altitude_loss"
    assert "wvr__terminal" not in info["reward_terms"]
    assert info["reward_terms"]["a2a__win"] == 200.0
    assert np.isclose(reward, sum(info["reward_terms"].values()))


def test_hierarchical_policy_and_evaluation_smoke() -> None:
    env = A2AEnv(seed=3, randomize=False)
    env.reset(seed=3)
    bvr_policy = ActorCritic(len(BVR_OBSERVATION_NAMES), 4, hidden_sizes=(16, 16))
    wvr_policy = ActorCritic(len(OBSERVATION_NAMES), 3, hidden_sizes=(16, 16))
    policy = HierarchicalA2APolicy(bvr_policy=bvr_policy, wvr_policy=wvr_policy)
    bvr_action = policy.act(env)
    assert bvr_action.shape == (4,)

    _set_bvr_geometry(env, range_km=8.0, closing=False)
    env.step(bvr_action)
    wvr_action = policy.act(env)
    assert wvr_action.shape == (3,)

    metrics = evaluate_a2a_hierarchical(
        policy,
        episodes=1,
        seed=5,
        randomize=False,
        max_bvr_time_s=1.0,
        max_wvr_time_s=1.0,
    )
    assert metrics["episodes"] == 1
    assert metrics["handoff_rate"] == 0.0
    assert metrics["timeout_rate"] == 1.0
    assert metrics["full_win_rate"] == 0.0
    assert np.isfinite(metrics["mean_return"])
