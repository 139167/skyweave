from __future__ import annotations

import numpy as np

from skyweave.core.a2a import A2AEnv
from skyweave.core.bvr import (
    BVREnv,
    SENSOR_BVR_OBSERVATION_NAMES,
)
from skyweave.core.gym_env import AirCombatEnv, OBSERVATION_NAMES
from skyweave.core.sensors import SensorConfig
from skyweave.core.sensors import RadarRWRModel
from skyweave.core.opponent import ReactiveTargetPolicy
from skyweave.core.state import AircraftState


def _always_detect_config(**overrides) -> SensorConfig:
    base = {
        "radar_max_detection_probability": 1.0,
        "radar_min_detection_probability": 1.0,
        "radar_range_falloff": 0.0,
    }
    base.update(overrides)
    return SensorConfig(**base)


def test_sensor_bvr_observation_is_noisy_and_not_ground_truth() -> None:
    env = BVREnv(
        seed=1,
        randomize=False,
        observation_mode="sensor",
        sensor_config=_always_detect_config(),
    )
    observation, info = env.reset(seed=1)
    assert observation.shape == (len(SENSOR_BVR_OBSERVATION_NAMES),)
    assert info["observation_mode"] == "sensor"
    assert info["policy_observation_uses_ground_truth_target"] is False
    assert info["sensor_track"]["valid"]
    observed_range_km = float(observation[10] * 120.0)
    true_range_km = float(info["range_km"])
    assert true_range_km == 80.0
    assert abs(observed_range_km - true_range_km) > 1e-3
    assert abs(observed_range_km - true_range_km) < 5.0
    assert not np.allclose(
        observation[11:13],
        np.array([80_000.0 / 120_000.0, 0.0]),
    )

    again = BVREnv(
        seed=1,
        randomize=False,
        observation_mode="sensor",
        sensor_config=_always_detect_config(),
    )
    second, _ = again.reset(seed=1)
    assert np.allclose(observation, second)


def test_sensor_bvr_without_detection_has_no_target_truth() -> None:
    env = BVREnv(
        seed=2,
        randomize=False,
        observation_mode="sensor",
        sensor_config=SensorConfig(
            radar_max_detection_probability=0.0,
            radar_min_detection_probability=0.0,
        ),
    )
    observation, info = env.reset(seed=2)
    assert not info["sensor_track"]["valid"]
    assert info["policy_observation_uses_ground_truth_target"] is False
    assert not info["sensor_picture"]["target_detected"]
    # No track: target-relative channels are neutral rather than true geometry.
    assert np.isclose(observation[10], 1.0)
    assert np.allclose(observation[11:14], 0.0)
    assert np.allclose(observation[14:16], 0.0)
    assert np.isclose(observation[16], 1.0)
    assert np.isclose(observation[17], 0.5)
    assert np.allclose(observation[18:21], 0.0)
    assert observation[21] == 0.0
    assert observation[22] == 0.0


def test_rwr_replaces_incoming_missile_truth_channels() -> None:
    env = BVREnv(
        seed=3,
        randomize=False,
        observation_mode="sensor",
        sensor_config=_always_detect_config(),
    )
    env.reset(seed=3)
    env.sensor_model.notify_launch(
        target_index=0,
        shooter=env.agents[1],
        target=env.agents[0],
        time_s=env.time_s,
    )
    observation = env._observation(0)
    index = {
        name: position
        for position, name in enumerate(SENSOR_BVR_OBSERVATION_NAMES)
    }
    assert "incoming_seeker_locked" not in index
    assert "incoming_datalink_locked" not in index
    assert "nearest_incoming_range_norm" not in index
    assert observation[index["rwr_launch_age_norm"]] == 0.0
    assert 0.0 < observation[index["rwr_launch_signal_strength_norm"]] <= 1.0
    assert 0.0 < observation[index["rwr_signal_strength_norm"]] <= 1.0
    # An RWR only exposes a coarse bearing, not missile elevation/range.
    assert -1.0 <= observation[index["rwr_emitter_bearing_norm"]] <= 1.0


def test_pd_stt_lock_breaks_after_notch_dwell() -> None:
    config = _always_detect_config()
    model = RadarRWRModel(config)
    model.reset(seed=1)
    blue = AircraftState(
        entity_id="blue",
        team="blue",
        position_ned_m=np.array([-40_000.0, 0.0, -8000.0]),
        velocity_ned_mps=np.array([260.0, 0.0, 0.0]),
        yaw_rad=0.0,
    )
    red = AircraftState(
        entity_id="red",
        team="red",
        position_ned_m=np.array([40_000.0, 0.0, -8000.0]),
        velocity_ned_mps=np.array([-260.0, 0.0, 0.0]),
        yaw_rad=np.pi,
    )
    model.update([blue, red], time_s=0.0, dt=0.0)
    assert model.tracks[0].lock
    assert model.tracks[0].scan_mode == "stt"

    # Turn to a 3-9 beam. STT survives briefly through track memory, then
    # leaves lock after the configured PD notch dwell.
    red.velocity_ned_mps = np.array([0.0, 260.0, 0.0])
    red.yaw_rad = np.pi / 2.0
    for index, time_s in enumerate((0.5, 1.0, 1.5), start=1):
        blue.position_ned_m += blue.velocity_ned_mps * 0.5
        red.position_ned_m += red.velocity_ned_mps * 0.5
        model.update([blue, red], time_s=time_s, dt=0.5)
        if index < 3:
            assert model.tracks[0].lock
        else:
            assert not model.tracks[0].lock
            assert model.tracks[0].scan_mode == "search"
    assert not model.rwr[1].lock_warning


def test_lookdown_ground_clutter_is_stronger_for_low_targets() -> None:
    model = RadarRWRModel(_always_detect_config())
    sensor = model.radars[0]
    observer = AircraftState(
        entity_id="blue",
        team="blue",
        position_ned_m=np.array([0.0, 0.0, -6000.0]),
        velocity_ned_mps=np.array([250.0, 0.0, 0.0]),
    )
    low_target = AircraftState(
        entity_id="low",
        team="red",
        position_ned_m=np.array([30_000.0, 0.0, -500.0]),
        velocity_ned_mps=np.array([-250.0, 0.0, 0.0]),
    )
    high_target = AircraftState(
        entity_id="high",
        team="red",
        position_ned_m=np.array([30_000.0, 0.0, -9000.0]),
        velocity_ned_mps=np.array([-250.0, 0.0, 0.0]),
    )
    assert sensor._lookdown_clutter(observer, low_target) > 0.45
    assert sensor._lookdown_clutter(observer, high_target) == 0.0


def test_search_scan_advances_one_antenna_block_region_at_a_time() -> None:
    config = SensorConfig(
        radar_max_detection_probability=0.0,
        radar_min_detection_probability=0.0,
        radar_scan_blocks=6,
        radar_scan_period_s=2.0,
    )
    model = RadarRWRModel(config)
    model.reset(seed=2)
    blue = AircraftState(
        entity_id="blue",
        team="blue",
        position_ned_m=np.array([-40_000.0, 0.0, -8000.0]),
        velocity_ned_mps=np.array([260.0, 0.0, 0.0]),
    )
    red = AircraftState(
        entity_id="red",
        team="red",
        position_ned_m=np.array([40_000.0, 0.0, -8000.0]),
        velocity_ned_mps=np.array([-260.0, 0.0, 0.0]),
    )
    model.update([blue, red], time_s=0.0, dt=0.0)
    first_block = model.tracks[0].scan_block
    blue.position_ned_m += blue.velocity_ned_mps * 0.5
    red.position_ned_m += red.velocity_ned_mps * 0.5
    model.update([blue, red], time_s=0.5, dt=0.5)
    assert model.tracks[0].scan_mode == "search"
    assert model.tracks[0].scan_block != first_block


def test_wvr_visual_observation_is_estimated_without_target_truth() -> None:
    env = AirCombatEnv(
        observation_mode="sensor",
        sensor_config=SensorConfig(
            visual_position_sigma_base_m=180.0,
            visual_position_sigma_per_km_m=100.0,
            visual_velocity_sigma_base_mps=25.0,
            visual_velocity_sigma_per_km_mps=4.0,
        ),
    )
    source = BVREnv(seed=0, randomize=False)
    source.reset(seed=0)
    own = source.agents[0].copy()
    target = source.agents[1].copy()
    target.position_ned_m = own.position_ned_m + np.array([8000.0, 0.0, 0.0])
    target.velocity_ned_mps = np.array([-250.0, 0.0, 0.0])
    observation, info = env.reset_from_state(
        own,
        target,
        seed=9,
        require_merge=False,
    )
    assert observation.shape == (len(OBSERVATION_NAMES),)
    assert info["observation_mode"] == "sensor"
    assert info["policy_observation_uses_ground_truth_target"] is False
    observed_range_km = float(observation[9] * 120.0)
    assert abs(observed_range_km - 8.0) > 0.05
    assert abs(observed_range_km - 8.0) < 3.0
    assert observation[21] == 1.0
    assert env._visual_perception is not None
    assert env._visual_perception.detected


def test_wvr_sensor_without_visual_contact_is_neutral() -> None:
    env = AirCombatEnv(observation_mode="sensor")
    source = BVREnv(seed=0, randomize=False)
    source.reset(seed=0)
    own = source.agents[0].copy()
    target = source.agents[1].copy()
    target.position_ned_m = own.position_ned_m + np.array([15_000.0, 0.0, 0.0])
    observation, _ = env.reset_from_state(
        own,
        target,
        seed=4,
        require_merge=False,
    )
    assert observation[21] == 0.0
    assert np.allclose(observation[9:21], 0.0)
    assert observation[21] == 0.0
    assert observation[22] == 0.0


def test_visual_sensor_cannot_see_target_behind_forward_cone() -> None:
    env = AirCombatEnv(observation_mode="sensor")
    source = BVREnv(seed=0, randomize=False)
    source.reset(seed=0)
    own = source.agents[0].copy()
    target = source.agents[1].copy()
    own.position_ned_m = np.array([0.0, 0.0, -4000.0])
    own.velocity_ned_mps = np.array([240.0, 0.0, 0.0])
    own.yaw_rad = 0.0
    target.position_ned_m = own.position_ned_m + np.array([-8000.0, 2500.0, 0.0])
    target.velocity_ned_mps = np.array([-200.0, 0.0, 0.0])
    observation, _ = env.reset_from_state(
        own,
        target,
        seed=4,
        require_merge=False,
    )
    assert env._visual_perception is not None
    assert not env._visual_perception.detected
    index = {name: i for i, name in enumerate(OBSERVATION_NAMES)}
    assert observation[index["target_detected"]] == 0.0
    assert observation[index["rwr_warning"]] == 0.0
    assert observation[index["range_norm"]] == 0.0


def test_bvr_sensor_has_no_target_track_outside_radar_and_visual_fov() -> None:
    env = BVREnv(
        seed=5,
        randomize=False,
        observation_mode="sensor",
        sensor_config=_always_detect_config(),
    )
    env.reset(seed=5)
    own, target = env.agents
    own.position_ned_m = np.array([0.0, 0.0, -6000.0])
    own.velocity_ned_mps = np.array([260.0, 0.0, 0.0])
    own.yaw_rad = 0.0
    target.position_ned_m = np.array([-8000.0, 2000.0, -6000.0])
    target.velocity_ned_mps = np.array([250.0, 0.0, 0.0])
    env.sensor_model.reset(seed=7)
    env._update_radar_locks(dt=0.0)
    observation = env._observation(0)
    index = {name: i for i, name in enumerate(SENSOR_BVR_OBSERVATION_NAMES)}
    assert observation[index["target_detected"]] == 0.0
    assert not env.sensor_model.tracks[0].valid


def test_reactive_rule_pilot_does_not_reply_to_unseen_target() -> None:
    env = AirCombatEnv(observation_mode="sensor")
    env.reset(seed=2)
    red = env.world.target
    blue = env.world.own
    red.position_ned_m = np.array([0.0, 0.0, -5000.0])
    red.velocity_ned_mps = np.array([230.0, 0.0, 0.0])
    red.yaw_rad = 0.0
    blue.position_ned_m = np.array([-800.0, 500.0, -5000.0])
    blue.velocity_ned_mps = np.array([230.0, 0.0, 0.0])
    env.world.engagement_active = True
    target = ReactiveTargetPolicy().target(
        env.world,
        np.random.default_rng(0),
    )
    assert target.heading_rad == red.heading_rad
    observation = env._sensor_observation()
    assert np.allclose(observation[24:29], 0.0)
    assert observation[29] == 1.0


def test_a2a_sensor_mode_uses_estimates_in_both_phases() -> None:
    env = A2AEnv(
        seed=5,
        randomize=False,
        bvr_observation_mode="sensor",
        wvr_observation_mode="sensor",
        sensor_config=_always_detect_config(
            visual_position_sigma_base_m=160.0,
            visual_position_sigma_per_km_m=90.0,
        ),
    )
    observation, info = env.reset(seed=5)
    assert env.bvr.observation_mode == "sensor"
    assert env.wvr.observation_mode == "sensor"
    assert info["bvr_step_info"]["policy_observation_uses_ground_truth_target"] is False
    assert not np.isclose(observation[10] * 120.0, 80.0)

    blue, red = env.bvr.agents
    blue.position_ned_m = np.array([-4000.0, 0.0, -8000.0])
    red.position_ned_m = np.array([4000.0, 0.0, -8000.0])
    blue.velocity_ned_mps = np.array([260.0, 0.0, 0.0])
    red.velocity_ned_mps = np.array([-260.0, 0.0, 0.0])
    blue.missiles = 0
    red.missiles = 0
    env.bvr._update_radar_locks(dt=0.0)
    _, _, _, _, handoff_info = env.step(np.zeros(4, dtype=np.float32))
    assert env.phase == "wvr"
    assert env.wvr.world.engagement_active or env.wvr.scenario.require_merge
    _, _, _, _, wvr_info = env.step(np.zeros(3, dtype=np.float32))
    assert wvr_info["wvr_step_info"]["policy_observation_uses_ground_truth_target"] is False
    assert env._current_decision is not None
    assert not np.isclose(
        env._current_decision.range_km,
        handoff_info["handoff"]["range_km"],
        atol=1e-6,
    )
