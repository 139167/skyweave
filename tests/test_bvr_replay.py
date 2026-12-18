from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from skyweave.core.bvr import BVR_OBSERVATION_NAMES
from skyweave.replay.bvr import (
    record_bvr_episode,
    render_bvr_replay,
)
from skyweave.training.policy import ActorCritic


def test_bvr_replay_records_real_missile_state_and_renders_mp4(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    del torch
    policy = ActorCritic(
        len(BVR_OBSERVATION_NAMES),
        4,
        hidden_sizes=(16, 16),
    )
    episode = record_bvr_episode(
        policy=policy,
        seed=3,
        randomize=False,
        max_steps=3,
    )
    assert len(episode.frames) == 3
    assert episode.frames[0].start_time_s == 0.0
    assert episode.frames[-1].end_time_s == 1.5
    assert np.allclose(episode.frames[0].start_states[0].position_ned_m, [-40_000, 0, -8000])
    assert episode.termination_reason is None

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    output = tmp_path / "bvr_smoke.mp4"
    poster = tmp_path / "bvr_smoke.png"
    result = render_bvr_replay(
        episode,
        output,
        poster_path=poster,
        width=1280,
        height=720,
        fps=2,
        hold_seconds=0.5,
    )
    assert output.exists() and output.stat().st_size > 1000
    assert poster.exists() and poster.stat().st_size > 1000
    assert result["frames"] >= 4
    assert result["width"] == 1280
    assert result["height"] == 720
