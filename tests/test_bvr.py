from __future__ import annotations

from pathlib import Path

import numpy as np

from skyweave.core.bvr import BVR_OBSERVATION_NAMES, BVREnv
from skyweave.core.missiles import MissileState
from skyweave.training.bvr import evaluate_bvr_rule, train_bvr
from skyweave.training.ppo import PPOConfig


def _set_close_head_on(
    env: BVREnv,
    *,
    range_km: float = 50.0,
    red_missiles: int = 0,
    red_flares: int | None = None,
) -> None:
    blue, red = env.agents
    half = range_km * 500.0
    blue.position_ned_m = np.array([-half, 0.0, -8000.0])
    blue.velocity_ned_mps = np.array([260.0, 0.0, 0.0])
    blue.yaw_rad = 0.0
    blue.pitch_rad = 0.0
    red.position_ned_m = np.array([half, 0.0, -8000.0])
    red.velocity_ned_mps = np.array([-260.0, 0.0, 0.0])
    red.yaw_rad = np.pi
    red.pitch_rad = 0.0
    red.missiles = red_missiles
    if red_flares is not None:
        red.flares = red_flares
    env._update_radar_locks()


def _launch_event(info: dict) -> dict:
    return next(
        event
        for event in info["missile_events"]
        if event["type"] == "launch" and event["actor"] == 0
    )


def test_bvr_reset_observation_contract_and_seed_reproducibility() -> None:
    first = BVREnv(seed=7, randomize=True)
    observation, info = first.reset(seed=7)
    assert observation.shape == (len(BVR_OBSERVATION_NAMES),)
    assert len(BVR_OBSERVATION_NAMES) == 53
    assert np.isfinite(observation).all()
    assert info["observation_names"] == BVR_OBSERVATION_NAMES
    assert info["phase"] == "bvr"
    assert info["range_km"] > 65.0
    assert set(info["sensor_picture"]) == {
        "target_detected",
        "radar_lock",
        "rwr_warning",
        "missile_inbound",
    }

    second = BVREnv(seed=7, randomize=True)
    second_observation, _ = second.reset(seed=7)
    assert np.allclose(observation, second_observation)
    assert np.allclose(
        first.agents[0].position_ned_m,
        second.agents[0].position_ned_m,
    )


def test_bvr_launch_command_consumes_missile_and_enters_guidance() -> None:
    env = BVREnv(seed=0, randomize=False, max_time_s=120.0)
    env.reset(seed=0)
    _set_close_head_on(env, range_km=50.0, red_missiles=0)
    _, reward, terminated, truncated, info = env.step(
        np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    )
    event = _launch_event(info)
    assert event["accepted"]
    assert event["reason"] == "launched"
    assert env.agents[0].missiles == env.max_missiles - 1
    assert env.launch_count_by_owner[0] == 1
    assert len(env.missiles) == 1
    assert env.missiles[0].owner_index == 0
    assert env.missiles[0].target_index == 1
    assert info["weapon_mode"] == "launch"
    assert info["decision_intent"] == "launch_authorized"
    assert info["reward_terms"]["first_launch"] == 3.0
    assert info["missile_guidance"]["1"]["guided"]
    assert not terminated and not truncated
    assert reward > 0.0


def test_bvr_out_of_envelope_launch_is_rejected_with_reason() -> None:
    env = BVREnv(seed=1, randomize=False)
    env.reset(seed=1)
    _, _, _, _, info = env.step(
        np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    )
    event = _launch_event(info)
    assert not event["accepted"]
    assert event["reason"] == "outside_max_launch_range"
    assert env.agents[0].missiles == env.max_missiles
    assert not env.missiles
    assert info["decision_intent"].startswith("launch_rejected:")


def test_bvr_countermeasure_commands_respect_cooldown_and_inventory() -> None:
    env = BVREnv(seed=2, randomize=False)
    env.reset(seed=2)
    env.agents[0].flares = 2
    events = []
    for _ in range(5):
        _, _, _, _, info = env.step(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        )
        events.append(
            next(
                event
                for event in info["missile_events"]
                if event["type"] == "countermeasure"
                and event["actor"] == 0
            )
        )
    assert events[0]["accepted"] and events[0]["reason"] == "deployed"
    assert not events[1]["accepted"]
    assert events[1]["reason"] == "countermeasure_cooldown"
    assert events[2]["accepted"] and events[2]["reason"] == "deployed"
    assert not events[3]["accepted"]
    assert events[3]["reason"] == "countermeasure_cooldown"
    assert not events[4]["accepted"]
    assert events[4]["reason"] == "no_countermeasures"
    assert env.agents[0].flares == 0


def test_bvr_notching_target_breaks_observed_radar_lock() -> None:
    env = BVREnv(seed=3, randomize=False)
    env.reset(seed=3)
    _set_close_head_on(env, range_km=50.0)
    assert env.radar_lock[0]

    target = env.agents[1]
    target.velocity_ned_mps = np.array([0.0, 260.0, 0.0])
    target.yaw_rad = np.pi / 2.0
    env._update_radar_locks()
    assert not env.radar_lock[0]
    assert env._target_beaming_against(0, 1)

    target.velocity_ned_mps = np.array([-260.0, 0.0, 0.0])
    target.yaw_rad = np.pi
    env._update_radar_locks()
    assert env.radar_lock[0]


def test_bvr_missile_hit_terminates_as_win_with_separate_reward_terms() -> None:
    env = BVREnv(seed=4, randomize=False, max_time_s=120.0)
    env.reset(seed=4)
    _set_close_head_on(env, range_km=50.0, red_missiles=0, red_flares=0)
    red = env.agents[1]
    missile = MissileState(
        missile_id=77,
        owner_index=0,
        target_index=1,
        position_ned_m=red.position_ned_m + np.array([20.0, 0.0, 0.0]),
        velocity_ned_mps=np.array([-900.0, 0.0, 0.0]),
        age_s=10.0,
    )
    env.missiles.append(missile)
    env._missile_guidance[77] = (True, True, True)
    env._missile_guidance_previous[77] = True

    _, reward, terminated, truncated, info = env.step(
        np.zeros(4, dtype=np.float32)
    )
    hits = [event for event in info["missile_events"] if event["type"] == "hit"]
    assert len(hits) == 1
    assert hits[0]["actor"] == 0
    assert hits[0]["target"] == 1
    assert not env.agents[1].alive
    assert env.agents[1].health == 0.0
    assert terminated and not truncated
    assert env.termination_reason == "blue_win"
    assert info["reward_terms"]["missile_hit"] == 80.0
    assert info["reward_terms"]["kill"] == 100.0
    assert reward == sum(info["reward_terms"].values())
    assert info["total_reward"] == reward


def test_bvr_rule_baseline_and_training_smoke(tmp_path: Path) -> None:
    metrics = evaluate_bvr_rule(episodes=2, seed=100, randomize=False)
    assert metrics["episodes"] == 2
    assert 0.0 <= metrics["win_rate"] <= 1.0
    assert 0.0 <= metrics["death_rate"] <= 1.0
    assert metrics["mean_launches"] > 0.0
    assert np.isfinite(metrics["mean_return"])

    config = PPOConfig(
        total_steps=8,
        num_envs=1,
        rollout_steps=8,
        epochs=1,
        minibatch_size=8,
        hidden_sizes=(16, 16),
        eval_interval=8,
        eval_episodes=1,
        save_interval=8,
        seed=0,
        behavior_coef=0.0,
        critic_warmup_iterations=0,
        randomize=False,
    )
    result = train_bvr(
        config,
        tmp_path,
        bc_steps=16,
        bc_epochs=1,
        dagger_rounds=0,
        init_action_std=0.1,
    )
    assert Path(result.checkpoint_path).exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "metrics.jsonl").exists()
    assert result.final_eval is not None


def test_bvr_default_loadout_is_two_medium_range_missiles() -> None:
    env = BVREnv(seed=13, randomize=False)
    env.reset(seed=13)
    assert env.max_missiles == 2
    assert [agent.missiles for agent in env.agents] == [2, 2]


def test_bvr_does_not_end_at_first_death_with_live_enemy_missile() -> None:
    env = BVREnv(seed=14, randomize=False, max_time_s=60.0)
    env.reset(seed=14)
    env.agents[1].alive = False
    env.agents[1].health = 0.0
    blue = env.agents[0]
    missile = MissileState(
        missile_id=91,
        owner_index=1,
        target_index=0,
        position_ned_m=blue.position_ned_m + np.array([4000.0, 0.0, 0.0]),
        velocity_ned_mps=np.array([-900.0, 0.0, 0.0]),
        age_s=8.0,
    )
    env.missiles.append(missile)
    env._missile_guidance[91] = (True, False, True)
    env._missile_guidance_previous[91] = True
    env._check_termination(set())
    assert not env.done

    # Once the dead shooter's round is ballistic and its CPA is outside the
    # hit radius, the survivor is safe and only then is victory awarded.
    env._missile_guidance[91] = (False, False, False)
    missile.position_ned_m = blue.position_ned_m + np.array([5000.0, 0.0, 0.0])
    missile.velocity_ned_mps = np.array([900.0, 0.0, 0.0])
    events: list[dict] = []
    env._check_termination(set(), events)
    assert env.done
    assert env.termination_reason == "blue_win"
    assert not missile.alive
    assert any(event.get("type") == "missile_harmless" for event in events)
