import csv
import json

import numpy as np
import pytest

from skyweave.cli import main
from skyweave.evaluation.heading import _trial
from skyweave.evaluation.matches import MatchSchedule


def test_legacy_schedule_preserves_alternation_and_seed_progression():
    schedule = MatchSchedule(3, 100)
    assert list(schedule) == [(100, False), (101, True), (102, False)]
    assert schedule.report() == {}


def test_side_totals_distinguish_models_from_aircraft():
    schedule = MatchSchedule(4, 17, paired=True)
    assert list(schedule) == [(17, False), (17, True), (18, False), (18, True)]
    for (seed, swap), winner in zip(schedule, ("blue", "blue", None, "red"), strict=True):
        schedule.record(seed, swap, "timeout" if winner is None else "win", winner)
    result = schedule.report()["pairing"]
    assert result["pairs"] == 2
    assert result["direct_wins_by_side"] == {"blue": 2, "red": 1}
    blue = result["by_candidate_a_side"]["blue"]
    red = result["by_candidate_a_side"]["red"]
    assert (blue["candidate_a_direct_wins"], blue["candidate_b_direct_wins"]) == (1, 0)
    assert (red["candidate_a_direct_wins"], red["candidate_b_direct_wins"]) == (1, 1)


@pytest.mark.parametrize("episodes", [0, -2, 1, 3])
def test_paired_requires_complete_pairs(episodes):
    with pytest.raises(ValueError, match="positive even"):
        MatchSchedule(episodes, 17, paired=True)


@pytest.mark.parametrize("domain", ["wvr", "bvr"])
def test_cli_pairs_reset_to_the_same_observations(domain, tmp_path, monkeypatch):
    from skyweave.training.bvr_duel import OptionActorCritic, save_option_checkpoint

    if domain == "wvr":
        from skyweave.core.wvr_tactics import WVR_N_OPTIONS, WVR_TACTICS_OBSERVATION_NAMES
        from skyweave.training.wvr_tactics import save_wvr_tactics_checkpoint

        command = "wvr-tactics-match"
        policy = OptionActorCritic(
            observation_dim=len(WVR_TACTICS_OBSERVATION_NAMES), n_options=WVR_N_OPTIONS,
        )
        save = save_wvr_tactics_checkpoint
    else:
        command = "bvr-duel-match"
        policy = OptionActorCritic()
        save = save_option_checkpoint

    model = tmp_path / "policy.pt"
    save(model, policy, {})
    calls = []
    original = OptionActorCritic.act

    def capture(self, observation, *args, **kwargs):
        calls.append((self, observation.clone()))
        return original(self, observation, *args, **kwargs)

    monkeypatch.setattr(OptionActorCritic, "act", capture)
    output = tmp_path / "match.json"
    extra = ["--rotate-180"] if domain == "wvr" else []
    assert main([command, *extra, "--paired", "--episodes", "2", "--seed", "21",
                 "--max-time", "0.5", "--output", str(output),
                 "--checkpoint-a", str(model), "--checkpoint-b", str(model)]) == 0
    report = json.loads(output.read_text())
    if domain == "wvr":
        assert report["rotation_deg"] == 180
    assert report["timeout_rate"] == 1
    games = report["pairing"]["games"]
    assert [(g["seed"], g["candidate_a_side"]) for g in games] == [(21, "blue"), (21, "red")]
    assert len(calls) == 4
    assert calls[0][0] is calls[3][0] and calls[1][0] is calls[2][0]
    assert calls[0][0] is not calls[1][0]
    np.testing.assert_array_equal(calls[0][1].numpy(), calls[2][1].numpy())
    np.testing.assert_array_equal(calls[1][1].numpy(), calls[3][1].numpy())


def test_heading_kinematic_cli(tmp_path):
    assert main(["validate-heading", "--backend", "kinematic", "--output", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    with (tmp_path / "trials.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == summary["trials"] == 486
    group = summary["backends"]["kinematic"]
    assert group["reverse_minus_continue"]["tied"] == 162
    assert group["histories"]["level"]["mean_deg"] == pytest.approx(0.60437, abs=1e-4)
    assert group["histories"]["continue"]["within_2deg_last_three"] == 162


def test_jsbsim_heading_retains_history():
    pytest.importorskip("jsbsim")
    cell = (4000, 220, 2, 1, 10)
    cont = _trial("jsbsim", "continue", cell)
    reverse = _trial("jsbsim", "reverse", cell)
    assert cont["prior_bank_deg"] > 0 > reverse["prior_bank_deg"]
    assert cont["abs_error_500ms_deg"] != pytest.approx(reverse["abs_error_500ms_deg"])


@pytest.mark.parametrize("kind", ["standard", "merge", "defensive", "high_low"])
def test_wvr_initial_visual_tracks_only_use_current_geometry(kind):
    from skyweave.core.wvr_versus import WvrVersusEnv

    env = WvrVersusEnv(start_kind=kind)
    env.reset(seed=52)
    before = [env.base_observation(side).copy() for side in (0, 1)]
    # A fresh sensor update at the same seed must give the exact initial track.
    env.blue._reset_visual_sensor(52)
    env._swap()
    try:
        env.red._reset_visual_sensor(52 ^ 0x71A5)
    finally:
        env._swap()
    for side in (0, 1):
        np.testing.assert_array_equal(env.base_observation(side), before[side])


@pytest.mark.parametrize("seed", [21, 52, 962600])
def test_wvr_rotation_preserves_aircraft_and_relative_geometry(seed):
    from skyweave.core.wvr_versus import WvrVersusEnv

    env = WvrVersusEnv()
    env.reset(seed=seed)
    original = env.world
    env.reset(seed=seed, rotate_180=True)
    rotated = env.world
    rotation = np.array([-1, -1, 1])
    for before, after in ((original.own, rotated.own), (original.target, rotated.target)):
        assert (before.team, before.fuel_fraction) == (after.team, after.fuel_fraction)
        for field in ("position_ned_m", "velocity_ned_mps"):
            np.testing.assert_allclose(getattr(after, field), getattr(before, field) * rotation, atol=1e-9)
        np.testing.assert_allclose(after.forward(), before.forward() * rotation, atol=1e-12)
    assert rotated.concepts().angle_off_deg == pytest.approx(original.concepts().angle_off_deg)
    assert rotated.concepts().target_aspect_deg == pytest.approx(original.concepts().target_aspect_deg)


def test_wvr_rotation_rejects_replaced_starts():
    from skyweave.core.wvr_versus import WvrVersusEnv

    for env in (WvrVersusEnv(curriculum_mix=True), WvrVersusEnv(start_kind="merge")):
        with pytest.raises(ValueError, match="standard"):
            env.reset(seed=52, rotate_180=True)
