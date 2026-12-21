"""The WVR pilot boundary and its compatibility with direct option calls."""

import json

import numpy as np
import pytest
import torch

from skyweave.cli import main
from skyweave.core.wvr_tactics import (
    OPTION_LEAD,
    OPTION_SEARCH,
    WVR_N_OPTIONS,
    WVR_TACTICS_OBSERVATION_NAMES,
)
from skyweave.core.wvr_versus import WvrVersusEnv
from skyweave.evaluation.rotation import audit_rotation
from skyweave.evaluation.wvr import WvrDuel, WvrOptionPilot
from skyweave.training.wvr_tactics import OptionActorCritic, save_wvr_tactics_checkpoint


def _policy():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return OptionActorCritic(
            observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES),
            n_options=WVR_N_OPTIONS,
            hidden_sizes=(16, 16),
        ).eval()


@pytest.mark.parametrize("kind", ["standard", "merge", "defensive", "offensive", "low_energy",
                                  "cross_angle", "high_low"])
def test_pilot_adapter_matches_direct_policy_calls(kind):
    policies = [_policy(), _policy()]
    direct = WvrVersusEnv(start_kind=kind, max_time_s=4)
    duel = WvrDuel(
        WvrVersusEnv(start_kind=kind, max_time_s=4),
        WvrOptionPilot(policies[0]), WvrOptionPilot(policies[1]),
    )
    direct.reset(seed=41)
    duel.reset(seed=41)
    while not direct.done:
        with torch.no_grad():
            requests = [
                int(policy.act(torch.from_numpy(direct.tactic_observation(i))[None],
                               deterministic=True)[0].item())
                for i, policy in enumerate(policies)
            ]
        expected = direct.tactic_step(*requests)
        actual = duel.step()
        for i in (0, 1):
            np.testing.assert_array_equal(actual[i], expected[i])
        assert actual[2:] == expected[2:]
    with pytest.raises(RuntimeError):
        duel.step()


class RecordingPilot:
    def reset(self):
        self.times = []
        self.observations = []

    def decide(self, observation, *, time_s):
        self.times.append(time_s)
        self.observations.append(observation.copy())
        observation.fill(np.nan)
        return OPTION_LEAD


def test_episode_reset_and_executed_option_memory():
    blue, red = RecordingPilot(), RecordingPilot()
    duel = WvrDuel(WvrVersusEnv(start_kind="defensive"), blue, red)
    with pytest.raises(RuntimeError):
        duel.step()
    duel.reset(seed=17)
    result = duel.step()
    assert result[-1]["blue_requested_option"] == OPTION_LEAD
    assert result[-1]["blue_option"] == OPTION_SEARCH
    result[0].fill(np.nan)
    duel.step()
    assert blue.times == red.times == [0.0, 0.5]
    assert np.isfinite(blue.observations[1]).all()
    assert blue.observations[1][WVR_TACTICS_OBSERVATION_NAMES.index("tactic_previous_SEARCH")] == 1
    first = red.observations[0]
    duel.reset(seed=17)
    duel.step()
    assert blue.times == red.times == [0.0]
    np.testing.assert_array_equal(red.observations[0], first)


def test_pilot_boundary_rejects_shared_memory_and_privileged_mode():
    pilot = RecordingPilot()
    with pytest.raises(ValueError, match="own pilot"):
        WvrDuel(WvrVersusEnv(), pilot, pilot)
    with pytest.raises(ValueError, match="sensor"):
        WvrDuel(WvrVersusEnv(observation_mode="privileged"), pilot, RecordingPilot())


def test_red_sensor_never_reorders_the_shared_world(monkeypatch):
    env = WvrVersusEnv()
    env.reset(seed=9)
    world = env.world
    original = env.red.visual_sensor.update

    def check_view(**kwargs):
        assert world is env.red.world is env.blue.world
        assert world.own.team == "blue" and world.target.team == "red"
        assert kwargs["observer"] is world.target and kwargs["target"] is world.own
        return original(**kwargs)

    monkeypatch.setattr(env.red.visual_sensor, "update", check_view)
    env.step(np.zeros(3), np.zeros(3))
    env.tactic_step(0, 0)
    with pytest.raises(ValueError, match="side"):
        env.tactic_observation(-1)


def test_external_history_is_local_to_one_observation():
    env = WvrVersusEnv(start_kind="defensive")
    env.reset(seed=17)
    before = env.tactic_observation(0)
    assert env.wt_blue.previous_option == OPTION_SEARCH
    override = env.tactic_observation(0, OPTION_LEAD)
    assert override[WVR_TACTICS_OBSERVATION_NAMES.index("tactic_previous_LEAD_PURSUIT")] == 1
    np.testing.assert_array_equal(env.tactic_observation(0), before)


def test_rotation_audit_attributes_heading_only_policy():
    policy = _policy()
    # Only the sign of the cosine can change this synthetic policy's choice.
    with torch.no_grad():
        for param in policy.actor.parameters():
            param.zero_()
        policy.actor[0].weight[0, WVR_TACTICS_OBSERVATION_NAMES.index("yaw_cos")] = 1
        policy.actor[2].weight[0, 0] = 1
        policy.actor[4].weight[0, 0] = 1
        policy.actor[4].weight[1, 0] = -1
    report = audit_rotation(policy, seed=972700, episodes=1, max_time_s=35)
    assert report["differing_requests"] > 0
    assert report["restored_by_group"] == {
        "heading": report["differing_requests"], "horizontal_position": 0, "los_component": 0,
    }
    assert report["episodes_with_difference"] == {"request": 1}


def test_rotation_audit_cli(tmp_path):
    model = tmp_path / "policy.pt"
    output = tmp_path / "rotation.json"
    save_wvr_tactics_checkpoint(model, _policy(), {})
    assert main(["audit-wvr-rotation", "--checkpoint", str(model), "--episodes", "2",
                 "--max-time", "2", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["total_requests"] == 16
    assert report["termination_mismatches"] == 0
    assert [trial["seed"] for trial in report["trials"]] == [972700, 972701]
    for trial in report["trials"]:
        assert trial["steps"] == 4
        assert set(trial["changed_features"]) == set(report["aligned_features"])
        assert trial["max_position_error_m"] < 1e-7
        assert trial["max_velocity_error_mps"] < 1e-7
        assert "aligned_observation" not in trial["first_difference_s"]
        assert "aligned_request" not in trial["first_difference_s"]
