"""Run frozen WVR experts through the same interface in evaluation and replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ..core.pilot import Pilot
from ..core.wvr_tactics import (
    WVR_N_OPTIONS,
    WVR_OBSERVATION_SCHEMAS,
    WVR_TACTICS_OBSERVATION_NAMES,
)
from ..core.wvr_versus import WvrVersusEnv

if TYPE_CHECKING:
    from ..training.wvr_tactics import OptionActorCritic, WvrMoEPolicy


class WvrOptionPilot:
    """Deterministic adapter for a WVR option checkpoint and its observation schema."""

    def __init__(
        self,
        policy: OptionActorCritic | WvrMoEPolicy,
        observation_schema: str = "v2",
    ) -> None:
        if observation_schema not in WVR_OBSERVATION_SCHEMAS:
            raise ValueError(f"Unknown WVR observation schema {observation_schema!r}")
        self.observation_schema = observation_schema
        self.observation_names = tuple(WVR_OBSERVATION_SCHEMAS[observation_schema])
        self.size = len(self.observation_names)
        if policy.observation_dim != self.size or policy.n_options != WVR_N_OPTIONS:
            raise ValueError("Incompatible WVR option policy dimensions or observation schema")
        self.policy = policy.eval()
        self.device = next(policy.parameters()).device

    def reset(self) -> None:
        # These feed-forward policies keep their history in the station features.
        pass

    @torch.no_grad()
    def decide(self, observation: np.ndarray, *, time_s: float) -> int:
        if observation.shape != (self.size,):
            raise ValueError(f"Expected {self.size} WVR features, got {observation.shape}")
        inputs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        return int(self.policy.act(inputs.unsqueeze(0), deterministic=True)[0].item())


class WvrDuel:
    """Own the episode lifecycle. Pilots never receive the world or referee data."""

    def __init__(self, env: WvrVersusEnv, blue: Pilot, red: Pilot) -> None:
        if env.observation_mode != "sensor":
            raise ValueError("Pilot evaluation requires sensor observations")
        for pilot in (blue, red):
            if (
                isinstance(pilot, WvrOptionPilot)
                and pilot.observation_schema != env.observation_schema
            ):
                raise ValueError(
                    "WVR option pilot observation schema must match the environment"
                )
        if blue is red:
            raise ValueError("Each seat needs its own pilot instance")
        self.env = env
        self.pilots = (blue, red)
        self._observations: tuple[np.ndarray, np.ndarray] | None = None

    def reset(self, *, seed: int, rotate_180: bool = False) -> None:
        self._observations = None
        self.env.reset(seed=seed, rotate_180=rotate_180)
        for pilot in self.pilots:
            pilot.reset()
        self._observations = self.env.tactic_observation(0), self.env.tactic_observation(1)

    def step(self):
        if self._observations is None or self.env.done:
            raise RuntimeError("Reset the duel before stepping")
        requests = [
            pilot.decide(obs.copy(), time_s=self.env.time_s)
            for pilot, obs in zip(self.pilots, self._observations, strict=True)
        ]
        result = self.env.tactic_step(*requests)
        self._observations = result[0].copy(), result[1].copy()
        return result
