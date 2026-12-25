"""Replay recording and export for sensor-only tactical-option BVR policies."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.bvr_duel import (
    OPTION_NAMES,
    OPTION_PRESS_DRY,
    OPPONENT_PROFILES,
    BVRDuelEnv,
)
from ..training.bvr_duel import load_option_checkpoint
from .bvr import (
    BVRReplayEpisode,
    BVRReplayStep,
    _sensor_snapshots,
    render_bvr_replay,
)
from .bvr_interactive import export_bvr_interactive_html


def record_duel_episode(
    policy: Any,
    *,
    seed: int = 30_008,
    opponent_profile: str = "ace_crank",
    opponent_side: int = 1,
    self_play: bool = True,
    opponent_policy: Any | None = None,
    max_time_s: float = 210.0,
    title: str = "Skyweave | Sensor-Only BVR Option Duel",
    policy_name: str = "sensor-only option policy",
) -> BVRReplayEpisode:
    if opponent_profile not in OPPONENT_PROFILES:
        raise ValueError(f"Unknown opponent profile {opponent_profile!r}")
    policy_schema = getattr(policy, "observation_schema", "bvr_world_v2") or "bvr_world_v2"
    env = BVRDuelEnv(
        seed=seed,
        randomize=True,
        max_time_s=max_time_s,
        observation_schema=policy_schema,
    )
    observation, _ = env.reset(
        seed=seed,
        options={
            "opponent_profile": opponent_profile,
            "opponent_side": opponent_side,
        },
    )
    device = next(policy.parameters()).device
    policy.eval()
    red_policy = opponent_policy or policy
    red_schema = getattr(red_policy, "observation_schema", "bvr_world_v2") or "bvr_world_v2"
    red_device = next(red_policy.parameters()).device
    red_policy.eval()
    frames: list[BVRReplayStep] = []
    total_reward = 0.0
    previous_missiles: list[dict[str, Any]] = []
    previous_sensors = _sensor_snapshots(env.env)
    previous_red = OPTION_PRESS_DRY
    while not env._done:
        base = env.env
        start_states = [agent.copy() for agent in base.agents]
        with torch.no_grad():
            blue_option = int(
                policy.act(
                    torch.as_tensor(
                        observation,
                        dtype=torch.float32,
                        device=device,
                    ),
                    deterministic=True,
                )[0].item()
            )
            if self_play:
                red_observation = env._observation_for(
                    1,
                    previous_red,
                    observation_schema=red_schema,
                )
                red_option = int(
                    red_policy.act(
                        torch.as_tensor(
                            red_observation,
                            dtype=torch.float32,
                            device=red_device,
                        ),
                        deterministic=True,
                    )[0].item()
                )
                observation, reward, terminated, truncated, info = env.step(
                    blue_option,
                    opponent_option=red_option,
                )
                previous_red = red_option
            else:
                observation, reward, terminated, truncated, info = env.step(
                    blue_option
                )
        base_info = info["bvr_step_info"]
        end_sensors = _sensor_snapshots(base)
        frames.append(
            BVRReplayStep(
                start_time_s=float(base.time_s - base.tactical.decision_interval_s),
                end_time_s=float(base.time_s),
                start_states=start_states,
                end_states=[agent.copy() for agent in base.agents],
                start_missiles=copy.deepcopy(previous_missiles),
                end_missiles=copy.deepcopy(base_info.get("missiles", [])),
                action=np.asarray(
                    base_info.get("raw_control_action", [0.0, 0.0, 0.0, 0.0]),
                    dtype=np.float32,
                ),
                reward=float(reward),
                reward_terms=dict(info.get("duel_reward_terms", {})),
                sensor_picture=dict(base_info.get("sensor_picture", {})),
                weapon_mode=str(base_info.get("weapon_mode", "hold")),
                decision_intent=(
                    f"BLUE {OPTION_NAMES[blue_option]} | "
                    f"RED {info['opponent_option_name']}"
                ),
                missile_events=copy.deepcopy(
                    base_info.get("missile_events", [])
                ),
                range_km=float(base_info.get("range_km", 0.0)),
                termination_reason=base_info.get("termination_reason"),
                start_sensors=copy.deepcopy(previous_sensors),
                end_sensors=copy.deepcopy(end_sensors),
            )
        )
        total_reward += float(reward)
        previous_missiles = frames[-1].end_missiles
        previous_sensors = end_sensors
        if terminated or truncated:
            break
    if not frames:
        raise RuntimeError("No duel replay frames were recorded.")
    episode = BVRReplayEpisode(
        title=title,
        policy_name=policy_name,
        tactical=env.env.tactical,
        frames=frames,
        total_reward=total_reward,
        termination_reason=env.env.termination_reason,
        seed=seed,
        randomize=True,
        max_time_s=float(env.env.max_time_s),
        observation_mode="sensor",
        sensor_config=asdict(env.env.sensor_model.config),
        red_label=(
            "LEARNED OPPONENT" if self_play else "RULE OPPONENT"
        ),
    )
    env.close()
    return episode


def render_duel_checkpoint_replay(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    opponent_checkpoint: str | Path | None = None,
    seed: int = 30_008,
    opponent_profile: str = "ace_crank",
    self_play: bool = True,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    title: str = "Skyweave | Sensor-Only BVR Option Duel",
) -> dict[str, Any]:
    policy, metadata = load_option_checkpoint(checkpoint)
    opponent_policy = (
        load_option_checkpoint(opponent_checkpoint)[0]
        if opponent_checkpoint is not None
        else None
    )
    stage = metadata.get("stage", "checkpoint")
    gate_name = metadata.get("gate_name")
    policy_name = f"sensor-only option policy ({stage}"
    if gate_name:
        policy_name += f"; {gate_name}"
    policy_name += ")"
    episode = record_duel_episode(
        policy,
        seed=seed,
        opponent_profile=opponent_profile,
        self_play=self_play,
        opponent_policy=opponent_policy,
        title=title,
        policy_name=policy_name,
    )
    result = render_bvr_replay(
        episode,
        output_path,
        poster_path=poster_path,
        width=width,
        height=height,
        fps=fps,
        view_aircraft=None,
        poster_fraction=0.93 if self_play else 0.78,
    )
    return {
        **result,
        "opponent_profile": (
            str(opponent_checkpoint)
            if opponent_checkpoint is not None
            else ("self_play_learned" if self_play else opponent_profile)
        ),
        "termination_reason": episode.termination_reason,
        "duration_s": episode.frames[-1].end_time_s,
        "seed": seed,
    }


def build_duel_checkpoint_viewer(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    seed: int = 30_008,
    opponent_profile: str = "ace_crank",
    self_play: bool = True,
    initial_view: str = "global",
    initial_aircraft: str = "blue",
    title: str = "Skyweave | Sensor-Only BVR Option Duel",
) -> dict[str, Any]:
    policy, metadata = load_option_checkpoint(checkpoint)
    episode = record_duel_episode(
        policy,
        seed=seed,
        opponent_profile=opponent_profile,
        self_play=self_play,
        title=title,
        policy_name=str(metadata.get("stage", "sensor option policy")),
    )
    return {
        **export_bvr_interactive_html(
            episode,
            output_path,
            initial_view=initial_view,
            initial_aircraft=initial_aircraft,
        ),
        "seed": seed,
        "opponent_profile": (
            "self_play_learned" if self_play else opponent_profile
        ),
        "termination_reason": episode.termination_reason,
    }
