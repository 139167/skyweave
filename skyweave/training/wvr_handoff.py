"""Handoff-state collection and continuation training for continuous WVR BFM."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from ..core.airman import Airman, _BvrPolicy, _Rules
from ..core.sortie import Sortie
from .bvr_duel import load_option_checkpoint
from .policy import load_policy_checkpoint
from .wvr_bfm import WvrBfmConfig, train_wvr_bfm


def collect_bvr_handoff_states(
    bvr_checkpoint: str | Path | Sequence[str | Path],
    *,
    seed_start: int = 1_000,
    episodes: int = 200,
) -> list[tuple[Any, Any]]:
    """Collect only the states where a BVR learner actually hands off to WVR.

    The blue seat runs the requested learned BVR option policy without a
    defensive supervisor. The red seat uses the same rule pilot as the
    complete-Pilot evaluation. Only sorties that reach ``wvr_transition`` are
    retained; BVR kills, deaths and timeouts are not valid WVR starts.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    checkpoints = (
        (bvr_checkpoint,)
        if isinstance(bvr_checkpoint, (str, Path))
        else tuple(bvr_checkpoint)
    )
    if not checkpoints:
        raise ValueError("At least one BVR checkpoint is required")
    red = Airman(_Rules("bvr"), _Rules("wvr"), "handoff_rules")
    states: list[tuple[Any, Any]] = []
    for checkpoint in checkpoints:
        bvr, _metadata = load_option_checkpoint(checkpoint)
        blue = Airman(_BvrPolicy(bvr), _Rules("wvr"), "handoff_bvr_collector")
        for seed in range(seed_start, seed_start + episodes):
            sortie = Sortie(blue, red, seed=seed, start="standard")
            while sortie.result is None and sortie.handoff_s is None:
                sortie.step()
            if sortie.handoff_s is not None:
                states.append(
                    (
                        sortie.wvr.world.own.copy(),
                        sortie.wvr.world.target.copy(),
                    )
                )
    return states


def train_wvr_handoff_candidate(
    config: WvrBfmConfig,
    output_dir: str | Path,
    *,
    bvr_checkpoint: str | Path | Sequence[str | Path],
    base_checkpoint: str | Path,
    train_seed_start: int = 1_000,
    train_bvr_episodes: int = 200,
    eval_seed_start: int = 0,
    eval_bvr_episodes: int = 100,
    progress_callback=None,
) -> dict[str, Any]:
    """Train and evaluate a WVR continuation model on real BVR handoffs.

    Collection and evaluation use disjoint BVR seed ranges. The returned
    summary records both captured-state evaluation and the source seed ranges
    so a candidate can be reproduced and audited.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _base_policy, base_metadata = load_policy_checkpoint(base_checkpoint)
    base_schema = base_metadata.get("observation_schema")
    if base_schema and base_schema != config.observation_schema:
        config = replace(config, observation_schema=str(base_schema))
    training_states = collect_bvr_handoff_states(
        bvr_checkpoint,
        seed_start=train_seed_start,
        episodes=train_bvr_episodes,
    )
    evaluation_states = collect_bvr_handoff_states(
        bvr_checkpoint,
        seed_start=eval_seed_start,
        episodes=eval_bvr_episodes,
    )
    if not training_states or not evaluation_states:
        raise RuntimeError("BVR collection produced no handoff states")
    summary = train_wvr_bfm(
        config,
        output,
        init_checkpoint=base_checkpoint,
        progress_callback=progress_callback,
        handoff_training_states=training_states,
        handoff_evaluation_states=evaluation_states,
    )
    checkpoints = (
        (bvr_checkpoint,)
        if isinstance(bvr_checkpoint, (str, Path))
        else tuple(bvr_checkpoint)
    )
    handoff_meta = {
        "bvr_checkpoints": [str(checkpoint) for checkpoint in checkpoints],
        "base_checkpoint": str(base_checkpoint),
        "training_seed_start": train_seed_start,
        "training_bvr_episodes": train_bvr_episodes,
        "training_handoff_states": len(training_states),
        "evaluation_seed_start": eval_seed_start,
        "evaluation_bvr_episodes": eval_bvr_episodes,
        "evaluation_handoff_states": len(evaluation_states),
    }
    summary["handoff_collection"] = handoff_meta
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf8",
    )
    return summary
