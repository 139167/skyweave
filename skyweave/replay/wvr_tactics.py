"""Replay adapter for the sensor-only WVR tactical MoE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.gym_env import OBSERVATION_NAMES, AirCombatEnv
from ..core.wvr_tactics import (
    OPTION_LEAD,
    OPTION_PURE,
    WVR_OPTION_NAMES,
    WvrTacticRewardConfig,
    WvrTacticsEnv,
)
from ..training.wvr_tactics import (
    OptionActorCritic,
    WvrMoEPolicy,
    load_wvr_moe_checkpoint,
    load_wvr_tactics_checkpoint,
)
from ..training.wvr_hard import (
    WvrHardResidualPolicy,
    load_wvr_hard_checkpoint,
)
from ..core.wvr_versus import WvrVersusEnv
from .recorder import ReplayEpisode, ReplaySegment, record_episode
from .renderer import render_replay


class _Runner:
    def __init__(
        self,
        policy: (
            WvrMoEPolicy
            | OptionActorCritic
            | WvrHardResidualPolicy
        ),
    ) -> None:
        self.policy = policy
        self.adapter: WvrTacticsEnv | None = None
        self.base_env: AirCombatEnv | None = None
        self.previous_option = OPTION_LEAD
        self.last_option = OPTION_LEAD

    def __call__(
        self,
        env: AirCombatEnv,
        base_observation: np.ndarray,
    ) -> np.ndarray:
        del base_observation
        if self.base_env is not env:
            adapter = object.__new__(WvrTacticsEnv)
            adapter.base = env
            adapter.reward_config = WvrTacticRewardConfig()
            WvrTacticsEnv._init_tactical_state(adapter)
            self.adapter = adapter
            self.base_env = env
            self.previous_option = OPTION_LEAD
        assert self.adapter is not None
        self.adapter.previous_option = self.previous_option
        tactic_observation = self.adapter._observation()
        device = next(self.policy.parameters()).device
        if isinstance(self.policy, WvrHardResidualPolicy):
            with torch.no_grad():
                action = (
                    self.policy.act(
                        torch.as_tensor(
                            tactic_observation,
                            dtype=torch.float32,
                            device=device,
                        ).unsqueeze(0),
                        deterministic=True,
                    )[0][0]
                    .cpu()
                    .numpy()
                )
            return np.asarray(action, dtype=np.float32)
        with torch.no_grad():
            option = int(
                self.policy.act(
                    torch.as_tensor(
                        tactic_observation,
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(0),
                    deterministic=True,
                )[0].item()
            )
        option = self.adapter._canonical_option(option)
        self.previous_option = option
        self.last_option = option
        tactic_action = self.adapter._option_to_action(option)
        if option in {OPTION_LEAD, OPTION_PURE} and hasattr(
            self.policy,
            "bfm_action",
        ):
            with torch.no_grad():
                bfm_action = (
                    self.policy.bfm_action(
                        torch.as_tensor(
                            env._observation(env.world.concepts())[
                                : len(OBSERVATION_NAMES)
                            ],
                            dtype=torch.float32,
                            device=device,
                        ).unsqueeze(0)
                    )[0]
                    .cpu()
                    .numpy()
                )
            blend = float(self.policy.metadata.get("speed_blend", 0.55))
            action = np.asarray(bfm_action, dtype=np.float32)
            action[2] = (
                (1.0 - blend) * action[2] + blend * tactic_action[2]
            )
            return action
        return tactic_action


def render_wvr_moe_replay(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    seed: int = 730000,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    title: str = "Skyweave | Sensor-Only WVR | Tactical MoE",
) -> dict[str, Any]:
    try:
        policy, metadata = load_wvr_moe_checkpoint(checkpoint)
    except ValueError:
        try:
            policy, metadata = load_wvr_tactics_checkpoint(checkpoint)
        except ValueError:
            policy, metadata = load_wvr_hard_checkpoint(checkpoint)
    runner = _Runner(policy)

    def decision_fn(env: AirCombatEnv) -> dict[str, Any]:
        del env
        return {
            "routing": {
                "selected_skill": WVR_OPTION_NAMES[runner.last_option],
                "confidence": 1.0,
            },
            "proposal": {"rationale": ["sensor-only tactical MoE option selection"]},
        }

    episode = record_episode(
        scenario=__import__(
            "skyweave.core.simulation",
            fromlist=["SCENARIOS"],
        ).SCENARIOS["wvr"],
        policy_name=f"WVR tactical MoE ({metadata.get('stage', 'moe')})",
        action_fn=runner,
        randomize=True,
        seed=seed,
        max_steps=220,
        decision_fn=decision_fn,
        title=title,
        observation_mode="sensor",
    )
    result = render_replay(
        episode,
        output_path,
        poster_path=poster_path,
        width=width,
        height=height,
        fps=fps,
    )
    return {
        **result,
        "seed": seed,
        "termination_reason": episode.termination_reason,
        "duration_s": episode.segments[-1].end_time_s,
        "final_option": WVR_OPTION_NAMES[runner.last_option],
    }


def _load_wvr_option_policy(
    checkpoint: str | Path,
) -> tuple[OptionActorCritic | WvrMoEPolicy, dict[str, Any]]:
    try:
        return load_wvr_tactics_checkpoint(checkpoint)
    except ValueError:
        return load_wvr_moe_checkpoint(checkpoint)


def _policy_option(
    policy: OptionActorCritic | WvrMoEPolicy,
    env: WvrVersusEnv,
    side: int,
) -> int:
    adapter = env.wt_blue if side == 0 else env.wt_red
    observation = env.tactic_observation(side, int(adapter.previous_option))
    device = next(policy.parameters()).device
    with torch.no_grad():
        option = int(
            policy.act(
                torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0),
                deterministic=True,
            )[0].item()
        )
    return option


def record_wvr_versus_episode(
    blue_policy: OptionActorCritic | WvrMoEPolicy,
    red_policy: OptionActorCritic | WvrMoEPolicy,
    *,
    seed: int = 730_000,
    max_time_s: float = 90.0,
    start_kind: str | None = None,
    curriculum_mix: bool = False,
    title: str = "Skyweave | Sensor-Only WVR | Model vs Model",
    policy_name: str = "WVR option policy (model vs model)",
) -> ReplayEpisode:
    """Record one deterministic model-vs-model WVR tactical duel."""
    env = WvrVersusEnv(
        seed=seed,
        max_time_s=max_time_s,
        observation_mode="sensor",
        curriculum_mix=curriculum_mix,
        start_kind=start_kind,
    )
    blue_policy.eval()
    red_policy.eval()
    env.reset(seed=seed)
    segments: list[ReplaySegment] = []
    total_reward = 0.0
    termination_reason: str | None = None
    final_concepts = env.world.concepts().to_dict()
    max_steps = max(1, int(round(max_time_s / 0.5)) + 10)
    for _ in range(max_steps):
        start_time = float(env.time_s)
        start_own = env.world.own.copy()
        start_target = env.world.target.copy()
        blue_option = _policy_option(blue_policy, env, 0)
        red_option = _policy_option(red_policy, env, 1)
        _blue_obs, _red_obs, blue_reward, _red_reward, done, info = (
            env.tactic_step(blue_option, red_option)
        )
        end_concepts = dict(info["concepts_blue"])
        termination_reason = info.get("termination_reason")
        segments.append(
            ReplaySegment(
                start_time_s=start_time,
                end_time_s=float(env.time_s),
                start_own=start_own,
                end_own=env.world.own.copy(),
                start_target=start_target,
                end_target=env.world.target.copy(),
                action=np.asarray(
                    info["tactic_action_blue"],
                    dtype=np.float32,
                ),
                flight_target=dict(info["blue_flight_target"]),
                decision={
                    "selected_skill": info["blue_option_name"],
                    "confidence": 1.0,
                    "rationale": [
                        (
                            f"blue {info['blue_option_name']} vs "
                            f"red {info['red_option_name']}"
                        )
                    ],
                },
                reward=float(blue_reward),
                reward_terms=dict(info["blue_reward_terms"]),
                gun_event=(
                    dict(info["gun_event"])
                    if info.get("gun_event")
                    else None
                ),
                end_concepts=end_concepts,
                end_termination_reason=termination_reason,
            )
        )
        total_reward += float(blue_reward)
        final_concepts = end_concepts
        if done:
            break
    if not segments:
        raise RuntimeError("No WVR versus replay segments were recorded.")
    return ReplayEpisode(
        title=title,
        policy_name=policy_name,
        scenario_name=str(env.blue.scenario.name),
        backend=str(env.world.own_fidelity),
        tactical_config=env.blue.scenario.tactical,
        segments=segments,
        total_reward=total_reward,
        termination_reason=termination_reason,
        final_concepts=final_concepts,
    )


def render_wvr_versus_replay(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    opponent_checkpoint: str | Path | None = None,
    seed: int = 730_000,
    start_kind: str | None = None,
    max_time_s: float = 90.0,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    title: str = "Skyweave | Sensor-Only WVR | Model vs Model",
) -> dict[str, Any]:
    """Render a model-vs-model WVR replay; self-play when no opponent given."""
    blue_policy, blue_metadata = _load_wvr_option_policy(checkpoint)
    if opponent_checkpoint is None:
        red_policy = blue_policy
        red_metadata = blue_metadata
        opponent_label = "self-play"
    else:
        red_policy, red_metadata = _load_wvr_option_policy(
            opponent_checkpoint
        )
        opponent_label = str(opponent_checkpoint)
    episode = record_wvr_versus_episode(
        blue_policy,
        red_policy,
        seed=seed,
        max_time_s=max_time_s,
        start_kind=start_kind,
        title=title,
        policy_name=(
            f"blue {blue_metadata.get('stage', 'wvr')} vs "
            f"red {red_metadata.get('stage', 'wvr')}"
        ),
    )
    result = render_replay(
        episode,
        output_path,
        poster_path=poster_path,
        width=width,
        height=height,
        fps=fps,
    )
    return {
        **result,
        "mode": "model_vs_model",
        "seed": seed,
        "blue_checkpoint": str(checkpoint),
        "red_checkpoint": opponent_label,
        "termination_reason": episode.termination_reason,
        "duration_s": episode.segments[-1].end_time_s,
        "steps": len(episode.segments),
    }
