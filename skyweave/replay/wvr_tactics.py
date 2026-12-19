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
    WvrMoEPolicy,
    load_wvr_moe_checkpoint,
)
from ..training.wvr_hard import (
    WvrHardResidualPolicy,
    load_wvr_hard_checkpoint,
)
from .recorder import record_episode
from .renderer import render_replay


class _Runner:
    def __init__(self, policy: WvrMoEPolicy | WvrHardResidualPolicy) -> None:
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
            adapter.previous_option = OPTION_LEAD
            adapter.reward_config = WvrTacticRewardConfig()
            adapter._done = False
            adapter._previous_phi = 0.0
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
        self.previous_option = option
        self.last_option = option
        tactic_action = self.adapter._option_to_action(option)
        if option in {OPTION_LEAD, OPTION_PURE}:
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
