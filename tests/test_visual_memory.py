"""The sensor owns sighting history even when the pilot skips a frame."""

import json
import math

import numpy as np
import pytest

from skyweave.cli import main
from skyweave.core.geometry import bearing_to_points, wrap_angle
from skyweave.core.wvr_tactics import WvrTacticsEnv
from skyweave.core.wvr_versus import WvrVersusEnv
from skyweave.evaluation.visual import audit_visual


def _read(env, side=0):
    return dict(zip(env.observation_names, env.tactic_observation(side), strict=True))


def test_v4_history_survives_skipped_reads_and_ignores_hidden_truth():
    env = WvrVersusEnv(observation_schema="v4")
    env.reset(seed=992900)
    control = np.array([0.02, 0.0, 0.0])
    while env.blue.visual_sensor.valid and not env.done:
        measured = env.blue.perceived_target()
        bearing = bearing_to_points(env.blue.own.position_ned_m, measured.position_ned_m)
        last_time = env.time_s
        env.step(control, np.zeros(3))
    assert not env.done and last_time > 0
    fields = _read(env)
    assert fields["tactic_memory_only"] == fields["tactic_last_seen_bearing_valid"] == 1
    assert fields["target_detected"] == fields["relative_forward_horizontal_norm"] == 0
    assert fields["tactic_continuous_contact_norm"] == 0
    assert fields["altitude_norm"] == pytest.approx(env.blue.own.altitude_m / 15000)
    assert fields["previous_heading_action"] == pytest.approx(0.02)
    assert fields["tactic_time_since_contact_norm"] == pytest.approx((env.time_s - last_time) / 30)
    assert fields["tactic_last_seen_bearing_error_norm"] == pytest.approx(
        wrap_angle(bearing - env.blue.own.yaw_rad) / math.pi
    )
    env.blue.target.position_ned_m += [25000, 0, 0]
    env.blue.target.velocity_ned_mps += [1, 2, 3]
    env.world.engagement_active = not env.world.engagement_active
    env.blue._update_visual_sensor()
    assert _read(env) == fields
    assert env.blue.perceived_target() is None


def test_v4_unknown_current_memory_and_reset_are_distinct():
    env = WvrVersusEnv(observation_schema="v4", start_kind="defensive")
    env.reset(seed=99)
    initial = _read(env)
    assert initial["target_detected"] == initial["tactic_memory_only"] == 0
    assert initial["tactic_last_seen_bearing_valid"] == 0
    assert initial["speed_norm"] > 0
    assert _read(env, 1)["target_detected"] == 1
    for step, yaw in enumerate((math.pi, 0.0, math.pi), start=1):
        env.world.time_s = step * 0.5
        env.blue.own.yaw_rad = yaw
        env.blue._update_visual_sensor()
        sample = _read(env)
        assert sample["target_detected"] == int(step != 2)
        assert sample["tactic_memory_only"] == int(step == 2)
        assert sample["tactic_last_seen_bearing_valid"] == 1
        assert sample["tactic_continuous_contact_norm"] == 0
        assert sample == _read(env)
    assert env.blue.visual_sensor.reacquired_s == 1.5
    env.reset(seed=99)
    assert env.blue.visual_sensor.reacquired_s is None
    assert initial == _read(env)


def test_v4_sensor_only_gym():
    with pytest.raises(ValueError, match="sensor"):
        WvrVersusEnv(observation_schema="v4", observation_mode="privileged")
    env = WvrTacticsEnv(observation_schema="v4", start_kind="defensive")
    obs, info = env.reset(seed=28)
    assert obs.shape == (58,) and env.observation_space.contains(obs)
    assert info["observation_names"][-1] == "tactic_memory_only"
    assert env.observation_space.contains(env.step(0)[0])


def test_visual_audit_repeats_and_separates_noise_from_filter(tmp_path):
    path = tmp_path / "visual.json"
    assert main(["audit-wvr-visual", "--episodes", "2", "--output", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report == audit_visual(seed=992900, episodes=2, max_time_s=30.0)
    original, rotated = report["orientations"].values()
    assert original["counts"] == rotated["counts"]
    for group in (original, rotated):
        counts = group["counts"]
        assert counts["current"] > 0 and counts["read_checks"] >= counts["memory"] > 0
        assert not any(value for key, value in counts.items() if key.endswith("_mismatches"))
        for unit in ("m", "mps"):
            errors = group["errors"]
            noise, lag, total = (errors[f"{k}_{unit}"] for k in ("noise", "filter", "total"))
            assert total["count"] == counts["current"]
            assert noise["rms_norm"] > 0 and lag["rms_norm"] > 0
            np.testing.assert_allclose(np.add(noise["mean"], lag["mean"]), total["mean"])
    assert original["errors"]["filter_m"]["mean"] == pytest.approx(
        rotated["errors"]["filter_m"]["mean"]
    )
    assert original["errors"]["noise_m"] != rotated["errors"]["noise_m"]


@pytest.mark.parametrize("episodes, duration", [(0, 1), (1, float("nan")), (1, 0)])
def test_visual_audit_rejects_empty_or_unbounded_runs(episodes, duration):
    with pytest.raises(ValueError):
        audit_visual(seed=1, episodes=episodes, max_time_s=duration)
