"""Actor-critic policy and checkpoint helpers for PPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.distributions import Normal


def _build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_sizes: tuple[int, ...],
    *,
    output_gain: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_sizes:
        linear = nn.Linear(previous, width)
        nn.init.orthogonal_(linear.weight, gain=2**0.5)
        nn.init.constant_(linear.bias, 0.0)
        layers.append(linear)
        layers.append(nn.Tanh())
        previous = width
    output = nn.Linear(previous, output_dim)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.constant_(output.bias, 0.0)
    layers.append(output)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs with a squashed Gaussian policy."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
        *,
        init_log_std: float = -2.5,
    ) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.actor = _build_mlp(
            observation_dim,
            action_dim,
            self.hidden_sizes,
            output_gain=0.01,
        )
        self.critic = _build_mlp(
            observation_dim,
            1,
            self.hidden_sizes,
            output_gain=1.0,
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std))

    def _distribution(self, observations: torch.Tensor) -> Normal:
        raw_mean = self.actor(observations)
        log_std = torch.clamp(self.log_std, -3.0, 0.5).expand_as(raw_mean)
        return Normal(raw_mean, log_std.exp())

    def act(
        self,
        observations: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self._distribution(observations)
        raw_action = distribution.mean if deterministic else distribution.rsample()
        action = torch.tanh(raw_action)
        log_prob = (
            distribution.log_prob(raw_action)
            - torch.log(1.0 - action.pow(2) + 1e-6)
        ).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.critic(observations).squeeze(-1)
        return action, raw_action, log_prob, entropy, value

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        raw_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self._distribution(observations)
        action = torch.tanh(raw_actions)
        log_prob = (
            distribution.log_prob(raw_actions)
            - torch.log(1.0 - action.pow(2) + 1e-6)
        ).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.critic(observations).squeeze(-1)
        return log_prob, entropy, value

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.critic(observations).squeeze(-1)


def save_policy_checkpoint(
    path: str | Path,
    policy: ActorCritic,
    metadata: dict[str, Any],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "skyweave-policy-v1",
        "observation_dim": policy.observation_dim,
        "action_dim": policy.action_dim,
        "hidden_sizes": list(policy.hidden_sizes),
        "model_state_dict": policy.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, output)


def load_policy_checkpoint(
    path: str | Path,
    *,
    map_location: str = "cpu",
) -> tuple[ActorCritic, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("format") != "skyweave-policy-v1":
        raise ValueError("Unsupported policy checkpoint format.")
    policy = ActorCritic(
        observation_dim=int(payload["observation_dim"]),
        action_dim=int(payload["action_dim"]),
        hidden_sizes=tuple(int(width) for width in payload["hidden_sizes"]),
    )
    policy.load_state_dict(payload["model_state_dict"])
    policy.eval()
    return policy, dict(payload.get("metadata", {}))

