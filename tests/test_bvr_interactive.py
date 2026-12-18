from __future__ import annotations

import json
import re
from pathlib import Path

from skyweave.core.bvr import BVR_OBSERVATION_NAMES
from skyweave.replay.bvr import record_bvr_episode
from skyweave.replay.bvr_interactive import export_bvr_interactive_html
from skyweave.training.policy import ActorCritic


def test_interactive_viewer_contains_three_views_and_aircraft_selector(
    tmp_path: Path,
) -> None:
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
    output = tmp_path / "viewer.html"
    result = export_bvr_interactive_html(
        episode,
        output,
        initial_view="sensor",
        initial_aircraft="red",
    )
    assert output.exists() and output.stat().st_size > 10_000
    html = output.read_text(encoding="utf-8")
    for marker in (
        'data-view="global"',
        'data-view="chase"',
        'data-view="sensor"',
        'data-aircraft="0"',
        'data-aircraft="1"',
        "GLOBAL VIEW",
        "载机视角",
        "载机传感器",
        "NO GROUND-TRUTH",
    ):
        assert marker in html
    match = re.search(r"const DATA = (\{.*?\});\nconst W =", html, re.S)
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["initialView"] == "sensor"
    assert payload["initialAircraft"] == 1
    assert len(payload["frames"]) == 3
    assert len(payload["frames"][0]["sensors0"]) == 2
    assert result["views"] == ["global", "chase", "sensor"]
    assert result["aircraft"] == ["blue", "red"]
