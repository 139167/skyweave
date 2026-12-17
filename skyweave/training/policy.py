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


class ResidualActor(nn.Module):
    """Frozen WVR prior plus a trainable correction from FFA context features."""

    def __init__(
        self,
        base_actor: nn.Module,
        *,
        residual_start: int,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        super().__init__()
        self.base_actor = base_actor
        self.residual_start = int(residual_start)
        for parameter in self.base_actor.parameters():
            parameter.requires_grad_(False)
        residual_input_dim = observation_dim - self.residual_start
        if residual_input_dim <= 0:
            raise ValueError("Residual input dimension must be positive.")
        self.residual = nn.Linear(residual_input_dim, action_dim)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        single = observations.ndim == 1
        if single:
            observations = observations.unsqueeze(0)
        base_output = self.base_actor(observations)
        context = observations[:, self.residual_start :]
        output = base_output + self.residual(context)
        return output.squeeze(0) if single else output


def save_policy_checkpoint(
    path: str | Path,
    policy: ActorCritic,
    metadata: dict[str, Any],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    residual_actor = isinstance(policy.actor, ResidualActor)
    payload = {
        "format": "skyweave-policy-v1",
        "architecture": "residual" if residual_actor else "standard",
        "observation_dim": policy.observation_dim,
        "action_dim": policy.action_dim,
        "hidden_sizes": list(policy.hidden_sizes),
        "residual_start": (
            policy.actor.residual_start if residual_actor else None
        ),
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
    state_dict = payload["model_state_dict"]
    if payload.get("architecture") == "residual":
        residual_start = int(payload["residual_start"])
        policy.actor = ResidualActor(
            policy.actor,
            residual_start=residual_start,
            observation_dim=policy.observation_dim,
            action_dim=policy.action_dim,
        )
        base_state: dict[str, torch.Tensor] = {}
        residual_state: dict[str, torch.Tensor] = {}
        other_state: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith("actor.base_actor."):
                base_state[key.removeprefix("actor.base_actor.")] = value
            elif key.startswith("actor.residual."):
                residual_state[key.removeprefix("actor.residual.")] = value
            else:
                other_state[key] = value
        policy.actor.base_actor.load_state_dict(base_state)
        policy.actor.residual.load_state_dict(residual_state)
        critic_state: dict[str, torch.Tensor] = {}
        for key, value in other_state.items():
            if key.startswith("critic."):
                critic_state[key.removeprefix("critic.")] = value
            elif key != "log_std":
                raise ValueError(f"Unexpected residual checkpoint key {key!r}.")
        policy.critic.load_state_dict(critic_state)
        with torch.no_grad():
            policy.log_std.copy_(other_state["log_std"])
    else:
        policy.load_state_dict(state_dict)
    policy.eval()
    return policy, dict(payload.get("metadata", {}))


def transfer_policy_checkpoint(
    policy: ActorCritic,
    path: str | Path,
    *,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint into a policy with equal or expanded observations.

    When the destination observation vector is wider (for example, transferring
    a 33-dim 1v1 WVR policy into the 68-dim FFA observation), the first-layer
    columns for the old features are copied exactly and new-feature columns are
    initialized to zero.  The resulting policy starts functionally identical to
    the source policy until PPO learns to rely on the new situational features.
    """
    source, metadata = load_policy_checkpoint(path, map_location=map_location)
    if source.action_dim != policy.action_dim:
        raise ValueError(
            f"Checkpoint action_dim={source.action_dim}, expected {policy.action_dim}."
        )
    if source.hidden_sizes != policy.hidden_sizes:
        raise ValueError(
            f"Checkpoint hidden_sizes={source.hidden_sizes}, "
            f"expected {policy.hidden_sizes}."
        )
    if source.observation_dim > policy.observation_dim:
        raise ValueError(
            f"Checkpoint observation_dim={source.observation_dim} is wider than "
            f"destination observation_dim={policy.observation_dim}."
        )

    source_state = source.state_dict()
    destination_state = policy.state_dict()
    if source.observation_dim == policy.observation_dim:
        policy.load_state_dict(source_state)
        return metadata

    transferred: dict[str, torch.Tensor] = {}
    for key, destination_tensor in destination_state.items():
        if key not in source_state:
            raise ValueError(f"Checkpoint is missing parameter {key!r}.")
        source_tensor = source_state[key]
        if source_tensor.shape == destination_tensor.shape:
            transferred[key] = source_tensor.clone()
            continue
        if (
            key.endswith(".0.weight")
            and source_tensor.ndim == 2
            and destination_tensor.ndim == 2
            and source_tensor.shape[0] == destination_tensor.shape[0]
            and source_tensor.shape[1] == source.observation_dim
            and destination_tensor.shape[1] == policy.observation_dim
        ):
            expanded = torch.zeros_like(destination_tensor)
            expanded[:, : source_tensor.shape[1]] = source_tensor
            transferred[key] = expanded
            continue
        raise ValueError(
            f"Cannot transfer parameter {key!r} from {tuple(source_tensor.shape)} "
            f"to {tuple(destination_tensor.shape)}."
        )
    policy.load_state_dict(transferred)
    return metadata


def _expand_tensor_columns(
    source: torch.Tensor,
    destination: torch.Tensor,
    source_input_dim: int,
    destination_input_dim: int,
) -> torch.Tensor:
    if source.shape == destination.shape:
        return source.clone()
    if (
        source.ndim == 2
        and destination.ndim == 2
        and source.shape[0] == destination.shape[0]
        and source.shape[1] == source_input_dim
        and destination.shape[1] == destination_input_dim
    ):
        expanded = torch.zeros_like(destination)
        expanded[:, :source_input_dim] = source
        return expanded
    raise ValueError(
        f"Cannot expand tensor from {tuple(source.shape)} to "
        f"{tuple(destination.shape)} for input dims "
        f"{source_input_dim} -> {destination_input_dim}."
    )


def _copy_mlp_expanded(
    source_mlp: nn.Module,
    destination_mlp: nn.Module,
    *,
    source_input_dim: int,
    destination_input_dim: int,
) -> None:
    source_state = source_mlp.state_dict()
    destination_state = destination_mlp.state_dict()
    transferred: dict[str, torch.Tensor] = {}
    for key, destination_tensor in destination_state.items():
        if key not in source_state:
            raise ValueError(f"Source MLP is missing parameter {key!r}.")
        transferred[key] = _expand_tensor_columns(
            source_state[key],
            destination_tensor,
            source_input_dim,
            destination_input_dim,
        )
    destination_mlp.load_state_dict(transferred)


def initialize_policy_from_checkpoint(
    policy: ActorCritic,
    path: str | Path,
    *,
    residual_start: int,
    wrap_residual: bool,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Initialize standard or residual FFA policy from a narrower checkpoint.

    Supports 33-dim 1v1 checkpoints, 66-dim FFA checkpoints and residual
    checkpoints, expanding input columns with zero weights for new features.
    """
    source, metadata = load_policy_checkpoint(path, map_location=map_location)
    if source.action_dim != policy.action_dim:
        raise ValueError(
            f"Checkpoint action_dim={source.action_dim}, expected {policy.action_dim}."
        )
    if source.hidden_sizes != policy.hidden_sizes:
        raise ValueError(
            f"Checkpoint hidden_sizes={source.hidden_sizes}, "
            f"expected {policy.hidden_sizes}."
        )
    if source.observation_dim > policy.observation_dim:
        raise ValueError(
            f"Checkpoint observation_dim={source.observation_dim} is wider than "
            f"destination observation_dim={policy.observation_dim}."
        )
    source_is_residual = isinstance(source.actor, ResidualActor)
    if source_is_residual and not wrap_residual:
        raise ValueError(
            "Cannot initialize a non-residual actor from a residual checkpoint."
        )
    source_base_actor = (
        source.actor.base_actor if source_is_residual else source.actor
    )
    _copy_mlp_expanded(
        source_base_actor,
        policy.actor,
        source_input_dim=source.observation_dim,
        destination_input_dim=policy.observation_dim,
    )
    _copy_mlp_expanded(
        source.critic,
        policy.critic,
        source_input_dim=source.observation_dim,
        destination_input_dim=policy.observation_dim,
    )
    with torch.no_grad():
        policy.log_std.copy_(source.log_std)

    if wrap_residual:
        device = next(policy.parameters()).device
        policy.actor = ResidualActor(
            policy.actor,
            residual_start=residual_start,
            observation_dim=policy.observation_dim,
            action_dim=policy.action_dim,
        ).to(device)
        if source_is_residual:
            source_residual = source.actor.residual
            destination_residual = policy.actor.residual
            source_context_dim = source.observation_dim - residual_start
            destination_context_dim = policy.observation_dim - residual_start
            with torch.no_grad():
                destination_residual.weight.copy_(
                    _expand_tensor_columns(
                        source_residual.weight,
                        destination_residual.weight,
                        source_context_dim,
                        destination_context_dim,
                    )
                )
                destination_residual.bias.copy_(source_residual.bias)
    return metadata

