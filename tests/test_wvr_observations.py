"""Geometry, sensor timing and compatibility checks for WVR observation schemas."""

import json
import math

import numpy as np
import pytest
import torch

from skyweave.cli import main
from skyweave.core.geometry import sightline_rates, wrap_angle
from skyweave.core.wvr_tactics import (
    WVR_N_OPTIONS,
    WVR_TACTICS_OBSERVATION_NAMES,
    WVR_V3_OBSERVATION_NAMES,
    WvrTacticsEnv,
)
from skyweave.core.wvr_versus import WvrVersusEnv
from skyweave.evaluation.rotation import QUIET
from skyweave.evaluation.wvr import WvrDuel, WvrOptionPilot
from skyweave.training.wvr_tactics import (
    OptionActorCritic,
    load_wvr_tactics_checkpoint,
    save_wvr_tactics_checkpoint,
)


def test_rates_match_independent_angular_differences():
    def angles(ned):
        n, e, d = ned
        return math.atan2(e, n), math.atan2(-d, math.hypot(n, e))

    rng = np.random.default_rng(28)
    dt = 1e-4
    for _ in range(128):
        r = rng.normal(size=3) * 1000
        v = rng.normal(size=3) * 100
        before, after = angles(r - dt * v), angles(r + dt * v)
        expected = [wrap_angle(b - a) / (2 * dt) for a, b in zip(before, after, strict=True)]
        np.testing.assert_allclose(sightline_rates(r, v), expected, rtol=1e-7, atol=1e-9)
    for down in (0.0, -800.0, 800.0):
        assert sightline_rates(np.array([0, 0, down]), np.ones(3)) == (0, 0)


@pytest.mark.parametrize("angle", [0, 37, 90, 180, 259])
def test_v3_rotated_sensor_sample_has_expected_sign_and_scale(angle):
    env = WvrVersusEnv(observation_schema="v3", sensor_config=QUIET)
    env.reset(seed=10)
    yaw = math.radians(angle)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    own, other = env.blue.own, env.blue.target
    own.yaw_rad = yaw
    own.velocity_ned_mps = rotation @ [250, 0, 0]
    other.position_ned_m = own.position_ned_m + rotation @ [1000, 100, 0]
    other.velocity_ned_mps = own.velocity_ned_mps + rotation @ [-10, 100, -20]
    env.blue.reset_station(10)
    env.wt_blue.reset_tactics()
    inputs = dict(zip(env.observation_names, env.tactic_observation(0), strict=True))
    assert inputs["relative_forward_horizontal_norm"] == pytest.approx(1000 / 120000)
    assert inputs["relative_right_horizontal_norm"] == pytest.approx(100 / 120000)
    assert inputs["tactic_los_azimuth_rate_norm"] == pytest.approx(0.1 * 0.5 / 0.2)
    expected = (20 / math.hypot(1000, 100)) * 0.5 / 0.25
    assert inputs["tactic_los_elevation_rate_norm"] == pytest.approx(expected)


def test_track_duration_follows_samples_across_loss_and_reacquisition():
    env = WvrVersusEnv(observation_schema="v3", sensor_config=QUIET)
    env.reset(seed=7)
    index = env.observation_names.index("tactic_continuous_contact_norm")
    zero = np.zeros(3)
    assert env.tactic_observation(0)[index] == 0
    for _ in range(3):
        env.step(zero, zero)
    for _ in range(2):
        assert env.tactic_observation(0)[index] == pytest.approx(1.5 / 15)
    # A dropped visual sample resets duration even if the policy never reads it.
    env.blue.own.yaw_rad += math.pi
    env.blue._update_visual_sensor()
    assert not env.blue.visual_sensor.valid
    env.blue.own.yaw_rad -= math.pi
    env.step(zero, zero)
    assert env.blue.visual_sensor.valid
    assert env.tactic_observation(0)[index] == 0
    assert env.tactic_observation(1)[index] == pytest.approx(2.0 / 15)
    env.step(zero, zero)
    assert env.tactic_observation(0)[index] == pytest.approx(0.5 / 15)
    env.reset(seed=7)
    assert env.tactic_observation(0)[index] == 0


def test_v3_unseen_target_cannot_change_current_observation():
    env = WvrVersusEnv(observation_schema="v3", start_kind="defensive")
    env.reset(seed=15)
    before = env.tactic_observation(0)
    assert not env.wt_blue.contact
    env.blue.target.position_ned_m[0] -= 1200
    env.blue.target.velocity_ned_mps[2] += 40
    env.blue._update_visual_sensor()
    np.testing.assert_array_equal(before, env.tactic_observation(0))


def test_default_gym_contract_and_explicit_v3():
    assert len(WVR_TACTICS_OBSERVATION_NAMES) == 59
    assert len(set(WVR_V3_OBSERVATION_NAMES)) == len(WVR_V3_OBSERVATION_NAMES) == 57
    assert {"yaw_sin", "yaw_cos"}.isdisjoint(WVR_V3_OBSERVATION_NAMES)
    for env, names in (
        (WvrTacticsEnv(), WVR_TACTICS_OBSERVATION_NAMES),
        (WvrTacticsEnv(observation_schema="v3"), WVR_V3_OBSERVATION_NAMES),
    ):
        obs, info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert info["observation_names"] == names
        obs, _, _, _, info = env.step(0)
        assert env.observation_space.contains(obs)
        assert info["observation_names"] == names
        if env.observation_schema == "v2":
            assert obs[names.index("tactic_track_age_norm")] == 0
    with pytest.raises(ValueError, match="schema"):
        WvrVersusEnv(observation_schema="invalid")


def test_legacy_pilots_and_checkpoints_reject_wrong_schema(tmp_path):
    def policy(names):
        return OptionActorCritic(observation_dim=len(names), n_options=WVR_N_OPTIONS, hidden_sizes=(8,))

    old = policy(WVR_TACTICS_OBSERVATION_NAMES)
    with pytest.raises(ValueError, match="schema v2"):
        WvrDuel(WvrVersusEnv(observation_schema="v3"), WvrOptionPilot(old), WvrOptionPilot(old))
    path = tmp_path / "policy.pt"
    with pytest.raises(ValueError, match="dimensions"):
        save_wvr_tactics_checkpoint(path, policy(WVR_V3_OBSERVATION_NAMES), {})
    assert not path.exists()
    save_wvr_tactics_checkpoint(path, old, {})
    payload = torch.load(path, weights_only=True)
    for key, value in [("schema_version", 3), ("observation_dim", 57), ("n_options", 8)]:
        torch.save({**payload, key: value}, path)
        with pytest.raises(ValueError, match="schema"):
            load_wvr_tactics_checkpoint(path)


def test_observation_audit_cli(tmp_path):
    path = tmp_path / "audit.json"
    assert main(["audit-wvr-observations", "--episodes", "2", "--max-time", "2",
                 "--output", str(path)]) == 0
    report = json.loads(path.read_text())
    assert [t["seed"] for t in report["trials"]] == [982800, 982801]
    assert report["samples"] == report["in_contact"] == 16
    assert report["termination_mismatches"] == 0
    old, new = report["schemas"]["v2"], report["schemas"]["v3"]
    assert old["different"] == 16 and old["positive_duration"] == 0
    assert old["duration_mismatches"] == new["positive_duration"] == 12
    assert new["duration_mismatches"] == new["different"] == 0
    assert new["features"] == {}
