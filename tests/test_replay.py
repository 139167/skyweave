from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from skyweave.core.simulation import SCENARIOS
from skyweave.replay import record_episode, render_replay, rule_decision
from skyweave.training.ppo import rule_action


def test_record_episode_with_rule_policy() -> None:
    episode = record_episode(
        scenario=SCENARIOS["wvr"],
        policy_name="rule",
        action_fn=rule_action,
        decision_fn=rule_decision,
        seed=0,
        max_steps=3,
        title="test",
    )
    assert len(episode.segments) == 3
    assert episode.backend == "3dof"
    assert episode.segments[0].decision is not None
    assert episode.segments[0].decision["selected_skill"] == "WVR"
    assert episode.segments[0].action.shape == (3,)
    assert episode.segments[0].end_time_s > episode.segments[0].start_time_s
    assert episode.segments[-1].end_termination_reason is None
    assert episode.segments[-1].end_concepts["engagement_active"] is False


def test_render_replay_mp4_and_poster(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    episode = record_episode(
        scenario=SCENARIOS["wvr"],
        policy_name="rule",
        action_fn=rule_action,
        decision_fn=rule_decision,
        seed=0,
        max_steps=2,
        title="Replay smoke test",
    )
    output = tmp_path / "replay.mp4"
    poster = tmp_path / "poster.png"
    result = render_replay(
        episode,
        output,
        poster_path=poster,
        width=640,
        height=360,
        fps=5,
        hold_seconds=0.2,
    )
    assert output.exists()
    assert output.stat().st_size > 1000
    assert poster.exists()
    assert result["width"] == 640
    assert result["height"] == 360
    assert result["frames"] > 0
