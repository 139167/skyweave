"""Discrete-option BVR trainer with sensor-only observations.

The policy selects one of nine auditable tactical options every 0.5 s. A
small stable flight controller converts the selected option into the ordinary
four-dimensional aircraft action. Only the option selector is learned.
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..evaluation.matches import MatchSchedule
from ..core.bvr_duel import (
    BVR_DUEL_OBSERVATION_SCHEMAS,
    DUEL_OBSERVATION_NAMES,
    N_OPTIONS,
    OPTION_BEAM_LEFT,
    OPTION_BEAM_RIGHT,
    OPTION_CRANK_LEFT,
    OPTION_CRANK_RIGHT,
    OPTION_LAUNCH_INTERCEPT,
    OPTION_NAMES,
    OPTION_NOTCH_LEFT,
    OPTION_NOTCH_RIGHT,
    OPTION_PRESS_DRY,
    OPPONENT_PROFILES,
    BVRDuelEnv,
    OptionDuelRewardConfig,
    ace_option_for_observation,
)


def _mlp(
    observation_dim: int,
    output_dim: int,
    hidden_sizes: tuple[int, ...],
    *,
    gain: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = observation_dim
    for width in hidden_sizes:
        linear = nn.Linear(previous, width)
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.Tanh()])
        previous = width
    output = nn.Linear(previous, output_dim)
    nn.init.orthogonal_(output.weight, gain=gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


class OptionActorCritic(nn.Module):
    """Categorical tactical-option policy with an independent value head."""

    def __init__(
        self,
        observation_dim: int = len(DUEL_OBSERVATION_NAMES),
        n_options: int = N_OPTIONS,
        hidden_sizes: tuple[int, ...] = (128, 128),
        exploration_mix: float = 0.04,
        observation_names: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.n_options = int(n_options)
        self.hidden_sizes = tuple(int(width) for width in hidden_sizes)
        self.exploration_mix = float(exploration_mix)
        if observation_names is None and self.observation_dim != len(
            DUEL_OBSERVATION_NAMES
        ):
            # OptionActorCritic historically also backs non-BVR smoke tests
            # with matching MLP dimensions. Such models have no schema until
            # explicitly constructed with observation_names.
            self.observation_names: tuple[str, ...] = ()
            self.observation_schema = ""
        else:
            names = tuple(observation_names or DUEL_OBSERVATION_NAMES)
            if len(names) != self.observation_dim:
                raise ValueError("Observation names do not match observation_dim.")
            if names not in BVR_DUEL_OBSERVATION_SCHEMAS.values():
                raise ValueError("Unsupported BVR duel observation schema.")
            self.observation_names = names
            self.observation_schema = next(
                schema
                for schema, schema_names in BVR_DUEL_OBSERVATION_SCHEMAS.items()
                if schema_names == names
            )
        if not 0.0 <= self.exploration_mix < 1.0:
            raise ValueError("exploration_mix must lie in [0, 1).")
        self.actor = _mlp(
            self.observation_dim,
            self.n_options,
            self.hidden_sizes,
            gain=0.01,
        )
        self.critic = _mlp(
            self.observation_dim,
            1,
            self.hidden_sizes,
            gain=1.0,
        )

    def logits(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(observations)

    def distribution(self, observations: torch.Tensor) -> Categorical:
        base_probabilities = torch.softmax(self.logits(observations), dim=-1)
        mixed = (
            (1.0 - self.exploration_mix) * base_probabilities
            + self.exploration_mix / self.n_options
        )
        return Categorical(probs=mixed)

    def act(
        self,
        observations: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(observations)
        action = (
            torch.argmax(distribution.logits, dim=-1)
            if deterministic
            else distribution.sample()
        )
        return (
            action,
            distribution.log_prob(action),
            distribution.entropy(),
            self.value(observations),
        )

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(observations)
        return (
            distribution.log_prob(actions),
            distribution.entropy(),
            self.value(observations),
        )

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.critic(observations).squeeze(-1)


class OptionEnsemblePolicy(nn.Module):
    """Static-gate ensemble over independently trained option policies."""

    def __init__(
        self,
        experts: list[OptionActorCritic],
        weights: list[float],
        *,
        gate_name: str = "static_equal_logit_average",
    ) -> None:
        super().__init__()
        if not experts or len(experts) != len(weights):
            raise ValueError("Experts and weights must be non-empty and aligned.")
        if any(weight <= 0.0 for weight in weights):
            raise ValueError("Ensemble weights must be positive.")
        self.experts = nn.ModuleList(experts)
        normalized = torch.tensor(weights, dtype=torch.float32)
        normalized /= normalized.sum()
        self.register_buffer("weights", normalized)
        self.gate_name = gate_name
        self.observation_dim = experts[0].observation_dim
        self.n_options = experts[0].n_options
        self.hidden_sizes = experts[0].hidden_sizes
        self.exploration_mix = 0.0
        self.observation_names = experts[0].observation_names
        self.observation_schema = experts[0].observation_schema

    def logits(self, observations: torch.Tensor) -> torch.Tensor:
        mixed: torch.Tensor | None = None
        for weight, expert in zip(self.weights, self.experts):
            contribution = float(weight.item()) * expert.logits(observations)
            mixed = contribution if mixed is None else mixed + contribution
        assert mixed is not None
        return mixed

    def act(
        self,
        observations: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = Categorical(logits=self.logits(observations))
        action = (
            torch.argmax(distribution.logits, dim=-1)
            if deterministic
            else distribution.sample()
        )
        return (
            action,
            distribution.log_prob(action),
            distribution.entropy(),
            self.value(observations),
        )

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        mixed: torch.Tensor | None = None
        for weight, expert in zip(self.weights, self.experts):
            contribution = float(weight.item()) * expert.value(observations)
            mixed = contribution if mixed is None else mixed + contribution
        assert mixed is not None
        return mixed


def save_option_checkpoint(
    path: str | Path,
    policy: OptionActorCritic,
    metadata: dict[str, Any],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "skyweave-option-policy-v2",
            "schema_version": 2,
            "observation_dim": policy.observation_dim,
            "n_options": policy.n_options,
            "hidden_sizes": list(policy.hidden_sizes),
            "observation_names": list(policy.observation_names),
            "observation_schema": policy.observation_schema,
            "option_names": list(OPTION_NAMES),
            "exploration_mix": policy.exploration_mix,
            "model_state_dict": policy.state_dict(),
            "metadata": metadata,
        },
        output,
    )


def save_option_ensemble_checkpoint(
    path: str | Path,
    experts: list[OptionActorCritic],
    weights: list[float],
    metadata: dict[str, Any],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "skyweave-option-ensemble-v2",
            "schema_version": 2,
            "observation_dim": experts[0].observation_dim,
            "n_options": experts[0].n_options,
            "hidden_sizes": list(experts[0].hidden_sizes),
            "expert_state_dicts": [expert.state_dict() for expert in experts],
            "weights": [float(weight) for weight in weights],
            "gate_name": metadata.get(
                "gate_name",
                "static_equal_logit_average",
            ),
            "observation_names": list(experts[0].observation_names),
            "observation_schema": experts[0].observation_schema,
            "option_names": list(OPTION_NAMES),
            "metadata": metadata,
        },
        output,
    )


def load_option_checkpoint(
    path: str | Path,
    *,
    map_location: str = "cpu",
) -> tuple[OptionActorCritic | OptionEnsemblePolicy, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    observation_names = tuple(payload.get("observation_names", ()))
    if observation_names not in BVR_DUEL_OBSERVATION_SCHEMAS.values():
        raise ValueError("BVR option observation schema mismatch.")
    observation_schema = next(
        schema
        for schema, names in BVR_DUEL_OBSERVATION_SCHEMAS.items()
        if names == observation_names
    )
    if payload.get("format") == "skyweave-option-ensemble-v2":
        if tuple(payload.get("option_names", ())) != OPTION_NAMES:
            raise ValueError("BVR option schema mismatch.")
        dimensions = (
            int(payload["observation_dim"]),
            int(payload["n_options"]),
            tuple(int(value) for value in payload["hidden_sizes"]),
        )
        experts: list[OptionActorCritic] = []
        for state_dict in payload["expert_state_dicts"]:
            expert = OptionActorCritic(
                observation_dim=dimensions[0],
                n_options=dimensions[1],
                hidden_sizes=dimensions[2],
                exploration_mix=0.0,
                observation_names=observation_names,
            )
            expert.load_state_dict(state_dict)
            experts.append(expert)
        ensemble = OptionEnsemblePolicy(
            experts,
            [float(value) for value in payload["weights"]],
            gate_name=str(payload.get("gate_name", "static_logit_average")),
        )
        metadata = dict(payload.get("metadata", {}))
        metadata.setdefault("observation_schema", observation_schema)
        return ensemble, metadata
    if payload.get("format") != "skyweave-option-policy-v2":
        raise ValueError("Unsupported option policy checkpoint format.")
    if tuple(payload.get("option_names", ())) != OPTION_NAMES:
        raise ValueError("BVR option schema mismatch.")
    policy = OptionActorCritic(
        observation_dim=int(payload["observation_dim"]),
        n_options=int(payload["n_options"]),
        hidden_sizes=tuple(int(value) for value in payload["hidden_sizes"]),
        exploration_mix=float(payload.get("exploration_mix", 0.04)),
        observation_names=observation_names,
    )
    policy.load_state_dict(payload["model_state_dict"])
    metadata = dict(payload.get("metadata", {}))
    metadata.setdefault("observation_schema", observation_schema)
    return policy, metadata


@dataclass(frozen=True)
class DuelPPOConfig:
    total_steps: int = 40_000
    num_envs: int = 8
    rollout_steps: int = 128
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 1.2e-4
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    behavior_coef: float = 0.25
    max_grad_norm: float = 0.5
    epochs: int = 3
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 17
    bc_steps: int = 24_000
    bc_epochs: int = 60
    bc_batch_size: int = 256
    bc_learning_rate: float = 1e-3
    bc_label_smoothing: float = 0.01
    bc_launch_weight: float = 1.0
    dagger_rounds: int = 0
    dagger_steps: int = 16_384
    dagger_epochs: int = 12
    eval_interval: int = 10_000
    eval_episodes_per_profile: int = 8
    max_time_s: float = 210.0
    randomize: bool = True
    observation_schema: str = "bvr_world_v2"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _ManualAdam:
    """Adam update without importing torch.optim's lazy Dynamo/SymPy stack."""

    def __init__(
        self,
        parameters: list[nn.Parameter],
        *,
        lr: float,
        eps: float = 1e-8,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
    ) -> None:
        self.parameters = list(parameters)
        self.lr = float(lr)
        self.eps = float(eps)
        self.beta_1 = float(beta_1)
        self.beta_2 = float(beta_2)
        self.step_count = 0
        self.first = [torch.zeros_like(p) for p in self.parameters]
        self.second = [torch.zeros_like(p) for p in self.parameters]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        self.step_count += 1
        correction_1 = 1.0 - self.beta_1**self.step_count
        correction_2 = 1.0 - self.beta_2**self.step_count
        with torch.no_grad():
            for index, parameter in enumerate(self.parameters):
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                self.first[index].mul_(self.beta_1).add_(
                    gradient,
                    alpha=1.0 - self.beta_1,
                )
                self.second[index].mul_(self.beta_2).addcmul_(
                    gradient,
                    gradient,
                    value=1.0 - self.beta_2,
                )
                first_hat = self.first[index] / correction_1
                second_hat = self.second[index] / correction_2
                parameter.addcdiv_(
                    first_hat,
                    second_hat.sqrt().add_(self.eps),
                    value=-self.lr,
                )


def _new_tally() -> dict[str, float]:
    return {
        "return": 0.0,
        "length": 0,
        "launches": 0,
        "hits": 0,
        "missile_expired": 0,
        "guidance_lost": 0,
        "red_launches": 0,
        "red_hits": 0,
        "red_expired": 0,
        "chaff": 0,
        "invalid_launch": 0,
        "option_switches": 0,
        "own_missile_alive_steps": 0,
        "own_missile_guided_steps": 0,
        "incoming_guided_steps": 0,
        "steps_with_radar_lock": 0,
        "under_fire_steps": 0,
        "notch_under_fire_steps": 0,
        "beam_under_fire_steps": 0,
        "crank_under_fire_steps": 0,
        "launch_dlz_sum": 0.0,
    }


def _update_tally(
    env: BVRDuelEnv,
    tally: dict[str, float],
    reward: float,
    info: dict[str, Any],
    *,
    selected_option: int,
    previous_option: int,
) -> None:
    base = env.env
    tally["return"] += float(reward)
    tally["length"] += 1
    if selected_option != previous_option:
        tally["option_switches"] += 1
    if base.radar_lock[0]:
        tally["steps_with_radar_lock"] += 1
    own_outgoing = base.outgoing_missiles_for(0)
    if own_outgoing:
        tally["own_missile_alive_steps"] += 1
        if any(
            base.missile_guidance_flags(missile.missile_id).guided
            for missile in own_outgoing
        ):
            tally["own_missile_guided_steps"] += 1
    if any(
        base.missile_guidance_flags(missile.missile_id).guided
        for missile in base.incoming_missiles_for(0)
    ):
        tally["incoming_guided_steps"] += 1
    if base.sensor_model.rwr[0].launch_warning:
        tally["under_fire_steps"] += 1
        if selected_option in {OPTION_NOTCH_LEFT, OPTION_NOTCH_RIGHT}:
            tally["notch_under_fire_steps"] += 1
        elif selected_option in {OPTION_BEAM_LEFT, OPTION_BEAM_RIGHT}:
            tally["beam_under_fire_steps"] += 1
        elif selected_option in {OPTION_CRANK_LEFT, OPTION_CRANK_RIGHT}:
            tally["crank_under_fire_steps"] += 1

    base_info = info.get("bvr_step_info", {})
    for event in base_info.get("missile_events", []):
        event_type = event.get("type")
        actor = event.get("actor")
        if event_type == "launch":
            if actor == 0:
                if event.get("accepted"):
                    tally["launches"] += 1
                    tally["launch_dlz_sum"] += float(
                        info.get("dlz_quality", 0.0)
                    )
                else:
                    tally["invalid_launch"] += 1
            elif actor == 1 and event.get("accepted"):
                tally["red_launches"] += 1
        elif event_type == "hit":
            if actor == 0:
                tally["hits"] += 1
            elif actor == 1:
                tally["red_hits"] += 1
        elif event_type == "missile_expired":
            if actor == 0:
                tally["missile_expired"] += 1
            elif actor == 1:
                tally["red_expired"] += 1
        elif event_type == "guidance_lost" and actor == 0:
            tally["guidance_lost"] += 1
        elif (
            event_type == "countermeasure"
            and actor == 0
            and event.get("accepted")
        ):
            tally["chaff"] += 1


def _finalize_outcome(
    env: BVRDuelEnv,
    tally: dict[str, float],
    option_counts: np.ndarray,
) -> dict[str, Any]:
    reason = str(env.env.termination_reason)
    outcome = dict(tally)
    outcome.update(
        {
            "termination_reason": reason,
            "direct_win": float(reason == "blue_win"),
            "altitude_win": float(reason == "blue_win_red_altitude_loss"),
            "death": float(
                reason
                in {
                    "blue_shot_down",
                    "blue_altitude_loss",
                    "mutual_kill",
                    "mutual_altitude_loss",
                }
            ),
            "mutual": float(
                reason in {"mutual_kill", "mutual_altitude_loss"}
            ),
            "merge": float(reason == "wvr_transition"),
            "timeout": float(reason == "timeout"),
            "option_counts": option_counts.tolist(),
            "final_range_km": float(
                np.linalg.norm(
                    env.env.agents[1].position_ned_m
                    - env.env.agents[0].position_ned_m
                )
                / 1000.0
            ),
        }
    )
    return outcome


def _run_option_episode(
    env: BVRDuelEnv,
    *,
    policy: OptionActorCritic | None,
    seed: int,
    opponent_profile: str,
    opponent_side: int,
    device: torch.device,
    deterministic: bool,
) -> dict[str, Any]:
    observation, _ = env.reset(
        seed=seed,
        options={
            "opponent_profile": opponent_profile,
            "opponent_side": opponent_side,
        },
    )
    tally = _new_tally()
    counts = np.zeros(N_OPTIONS, dtype=np.int64)
    policy.eval() if policy is not None else None
    while not env._done:
        previous_option = env.previous_option
        if policy is None:
            option = ace_option_for_observation(env)
        else:
            with torch.no_grad():
                tensor = torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0)
                option = int(
                    policy.act(tensor, deterministic=deterministic)[0]
                    .item()
                )
        counts[option] += 1
        observation, reward, terminated, truncated, info = env.step(option)
        _update_tally(
            env,
            tally,
            reward,
            info,
            selected_option=option,
            previous_option=previous_option,
        )
        if terminated or truncated:
            break
    return _finalize_outcome(env, tally, counts)


def aggregate_duel_outcomes(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    if not outcomes:
        raise ValueError("At least one outcome is required.")
    episodes = len(outcomes)
    option_counts = np.sum(
        np.asarray([item["option_counts"] for item in outcomes], dtype=float),
        axis=0,
    )
    option_total = max(float(option_counts.sum()), 1.0)
    steps = sum(float(item["length"]) for item in outcomes)
    launches = sum(float(item["launches"]) for item in outcomes)
    hits = sum(float(item["hits"]) for item in outcomes)
    red_launches = sum(float(item["red_launches"]) for item in outcomes)
    red_hits = sum(float(item["red_hits"]) for item in outcomes)
    termination_counts: dict[str, int] = {}
    for item in outcomes:
        reason = str(item["termination_reason"])
        termination_counts[reason] = termination_counts.get(reason, 0) + 1

    def mean(key: str) -> float:
        return float(np.mean([float(item[key]) for item in outcomes]))

    own_alive = sum(float(item["own_missile_alive_steps"]) for item in outcomes)
    own_guided = sum(
        float(item["own_missile_guided_steps"]) for item in outcomes
    )
    under_fire = sum(float(item["under_fire_steps"]) for item in outcomes)
    notch_under_fire = sum(
        float(item["notch_under_fire_steps"]) for item in outcomes
    )
    beam_under_fire = sum(
        float(item["beam_under_fire_steps"]) for item in outcomes
    )
    crank_under_fire = sum(
        float(item["crank_under_fire_steps"]) for item in outcomes
    )
    chaff_total = sum(float(item["chaff"]) for item in outcomes)
    launch_dlz_sum = sum(
        float(item["launch_dlz_sum"]) for item in outcomes
    )
    support_ratio = own_guided / own_alive if own_alive else 0.0
    return {
        "episodes": episodes,
        "direct_win_rate": mean("direct_win"),
        "altitude_win_rate": mean("altitude_win"),
        "death_rate": mean("death"),
        "mutual_rate": mean("mutual"),
        "merge_rate": mean("merge"),
        "timeout_rate": mean("timeout"),
        "survival_rate": 1.0 - mean("death"),
        "mean_return": mean("return"),
        "mean_length": mean("length"),
        "mean_final_range_km": mean("final_range_km"),
        "mean_launches": launches / episodes,
        "missile_hits": int(hits),
        "missile_shot_pk": hits / launches if launches else 0.0,
        "wasted_missiles_per_episode": mean("missile_expired"),
        "guidance_losses_per_episode": mean("guidance_lost"),
        "red_mean_launches": red_launches / episodes,
        "red_hits": int(red_hits),
        "red_shot_pk": red_hits / red_launches if red_launches else 0.0,
        "chaff_per_episode": mean("chaff"),
        "invalid_launches_per_episode": mean("invalid_launch"),
        "illumination_support_ratio": support_ratio,
        "supported_missile_flight_share": support_ratio,
        "chaff_per_launch": chaff_total / launches if launches else 0.0,
        "under_fire_steps_per_episode": under_fire / episodes,
        "notch_share_under_fire": (
            notch_under_fire / under_fire if under_fire else 0.0
        ),
        "beam_share_under_fire": (
            beam_under_fire / under_fire if under_fire else 0.0
        ),
        "crank_share_under_fire": (
            crank_under_fire / under_fire if under_fire else 0.0
        ),
        "mean_launch_dlz_quality": (
            launch_dlz_sum / launches if launches else 0.0
        ),
        "radar_lock_fraction": mean("steps_with_radar_lock")
        / max(mean("length"), 1.0),
        "option_switches_per_100_steps": 100.0
        * mean("option_switches")
        / max(mean("length"), 1.0),
        "option_distribution": {
            name: float(option_counts[index] / option_total)
            for index, name in enumerate(OPTION_NAMES)
        },
        "termination_counts": termination_counts,
    }


def evaluate_option_policy(
    policy: OptionActorCritic | None,
    *,
    episodes_per_profile: int = 16,
    seed: int = 20_000,
    max_time_s: float = 210.0,
    randomize: bool = True,
    safety_supervisor: bool = False,
    observation_schema: str = "bvr_world_v2",
) -> dict[str, Any]:
    device = (
        next(policy.parameters()).device
        if policy is not None
        else torch.device("cpu")
    )
    env = BVRDuelEnv(
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
        safety_supervisor=safety_supervisor,
        observation_schema=observation_schema,
    )
    all_outcomes: list[dict[str, Any]] = []
    per_profile: dict[str, Any] = {}
    for profile_index, profile in enumerate(OPPONENT_PROFILES):
        profile_outcomes: list[dict[str, Any]] = []
        for episode in range(episodes_per_profile):
            outcome = _run_option_episode(
                env,
                policy=policy,
                seed=seed
                + profile_index * 10_000
                + episode,
                opponent_profile=profile,
                opponent_side=1 if episode % 2 == 0 else -1,
                device=device,
                deterministic=True,
            )
            profile_outcomes.append(outcome)
            all_outcomes.append(outcome)
        per_profile[profile] = aggregate_duel_outcomes(profile_outcomes)
    env.close()
    aggregate = aggregate_duel_outcomes(all_outcomes)
    aggregate["per_profile"] = per_profile
    return aggregate


def _new_selfplay_tally() -> dict[str, Any]:
    return {
        "launches": [0, 0],
        "first_launch_time": [math.inf, math.inf],
        "hits": [0, 0],
        "expired": [0, 0],
        "guidance_lost": [0, 0],
        "chaff": [0, 0],
        "invalid_launch": [0, 0],
        "option_switches": [0, 0],
        "option_counts": [
            np.zeros(N_OPTIONS, dtype=np.int64),
            np.zeros(N_OPTIONS, dtype=np.int64),
        ],
        "future_alive_steps": [0, 0],
        "future_guided_steps": [0, 0],
        "length": 0,
    }


def _record_selfplay_step(
    env: BVRDuelEnv,
    tally: dict[str, Any],
    info: dict[str, Any],
    *,
    blue_option: int,
    red_option: int,
    previous_blue: int,
    previous_red: int,
) -> None:
    tally["length"] += 1
    base = env.env
    tally["option_counts"][0][blue_option] += 1
    tally["option_counts"][1][red_option] += 1
    if blue_option != previous_blue:
        tally["option_switches"][0] += 1
    if red_option != previous_red:
        tally["option_switches"][1] += 1
    for index in (0, 1):
        outgoing = base.outgoing_missiles_for(index)
        if outgoing:
            tally["future_alive_steps"][index] += 1
            if any(
                base.missile_guidance_flags(missile.missile_id).guided
                for missile in outgoing
            ):
                tally["future_guided_steps"][index] += 1
    for event in info.get("bvr_step_info", {}).get("missile_events", []):
        event_type = event.get("type")
        actor = event.get("actor")
        target = event.get("target")
        if event_type == "launch":
            if actor in (0, 1):
                owner = int(actor)
                if event.get("accepted"):
                    tally["launches"][owner] += 1
                    tally["first_launch_time"][owner] = min(
                        tally["first_launch_time"][owner],
                        float(base.time_s),
                    )
                else:
                    tally["invalid_launch"][owner] += 1
        elif event_type == "hit" and actor in (0, 1):
            tally["hits"][int(actor)] += 1
        elif event_type == "missile_expired" and actor in (0, 1):
            tally["expired"][int(actor)] += 1
        elif event_type == "guidance_lost" and actor in (0, 1):
            tally["guidance_lost"][int(actor)] += 1
        elif (
            event_type == "countermeasure"
            and actor in (0, 1)
            and event.get("accepted")
        ):
            tally["chaff"][int(actor)] += 1
        del target


def _finalize_selfplay_outcome(
    env: BVRDuelEnv,
    tally: dict[str, Any],
) -> dict[str, Any]:
    reason = str(env.env.termination_reason)
    outcome = dict(tally)
    outcome.update(
        {
            "termination_reason": reason,
            "blue_direct_win": float(reason == "blue_win"),
            "red_direct_win": float(reason == "blue_shot_down"),
            "blue_altitude_win": float(
                reason == "blue_win_red_altitude_loss"
            ),
            "red_altitude_win": float(reason == "blue_altitude_loss"),
            "mutual": float(
                reason in {"mutual_kill", "mutual_altitude_loss"}
            ),
            "merge": float(reason == "wvr_transition"),
            "timeout": float(reason == "timeout"),
            "both_launched": float(
                tally["launches"][0] > 0 and tally["launches"][1] > 0
            ),
            "blue_launched": float(tally["launches"][0] > 0),
            "red_launched": float(tally["launches"][1] > 0),
            "both_guided_at_least_once": float(
                tally["future_guided_steps"][0] > 0
                and tally["future_guided_steps"][1] > 0
            ),
            "final_range_km": float(
                np.linalg.norm(
                    env.env.agents[1].position_ned_m
                    - env.env.agents[0].position_ned_m
                )
                / 1000.0
            ),
        }
    )
    return outcome


def aggregate_selfplay_outcomes(
    outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    if not outcomes:
        raise ValueError("At least one outcome is required.")
    episodes = len(outcomes)

    def mean(key: str) -> float:
        return float(np.mean([float(item[key]) for item in outcomes]))

    def per_side(side: int) -> dict[str, Any]:
        launches = sum(int(item["launches"][side]) for item in outcomes)
        hits = sum(int(item["hits"][side]) for item in outcomes)
        alive_steps = sum(
            int(item["future_alive_steps"][side]) for item in outcomes
        )
        guided_steps = sum(
            int(item["future_guided_steps"][side]) for item in outcomes
        )
        option_counts = np.sum(
            np.asarray(
                [item["option_counts"][side] for item in outcomes],
                dtype=float,
            ),
            axis=0,
        )
        option_total = max(float(option_counts.sum()), 1.0)
        first_times = [
            float(item["first_launch_time"][side])
            for item in outcomes
            if math.isfinite(float(item["first_launch_time"][side]))
        ]
        steps = sum(int(item["length"]) for item in outcomes)
        switches = sum(
            int(item["option_switches"][side]) for item in outcomes
        )
        return {
            "launch_rate": float(
                np.mean(
                    [float(item["launches"][side] > 0) for item in outcomes]
                )
            ),
            "mean_launches": launches / episodes,
            "hits": hits,
            "missile_shot_pk": hits / launches if launches else 0.0,
            "wasted_missiles_per_episode": float(
                np.mean([int(item["expired"][side]) for item in outcomes])
            ),
            "guidance_losses_per_episode": float(
                np.mean(
                    [int(item["guidance_lost"][side]) for item in outcomes]
                )
            ),
            "chaff_per_episode": float(
                np.mean([int(item["chaff"][side]) for item in outcomes])
            ),
            "invalid_launches_per_episode": float(
                np.mean(
                    [int(item["invalid_launch"][side]) for item in outcomes]
                )
            ),
            "mean_first_launch_time_s": (
                float(np.mean(first_times)) if first_times else None
            ),
            "illumination_support_ratio": (
                guided_steps / alive_steps if alive_steps else 0.0
            ),
            "option_switches_per_100_steps": (
                100.0 * switches / max(steps, 1)
            ),
            "option_distribution": {
                name: float(option_counts[index] / option_total)
                for index, name in enumerate(OPTION_NAMES)
            },
        }

    reason_counts: dict[str, int] = {}
    for item in outcomes:
        reason = str(item["termination_reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    blue = per_side(0)
    red = per_side(1)
    return {
        "episodes": episodes,
        "blue_direct_win_rate": mean("blue_direct_win"),
        "red_direct_win_rate": mean("red_direct_win"),
        "direct_decision_rate": mean("blue_direct_win")
        + mean("red_direct_win"),
        "blue_altitude_win_rate": mean("blue_altitude_win"),
        "red_altitude_win_rate": mean("red_altitude_win"),
        "mutual_rate": mean("mutual"),
        "merge_rate": mean("merge"),
        "timeout_rate": mean("timeout"),
        "both_launched_rate": mean("both_launched"),
        "blue_launched_rate": mean("blue_launched"),
        "red_launched_rate": mean("red_launched"),
        "both_guided_at_least_once_rate": mean("both_guided_at_least_once"),
        "mean_length": mean("length"),
        "mean_final_range_km": mean("final_range_km"),
        "blue": blue,
        "red": red,
        "termination_counts": reason_counts,
    }


def evaluate_selfplay_policy(
    policy: OptionActorCritic | OptionEnsemblePolicy,
    *,
    episodes: int = 48,
    seed: int = 80_000,
    max_time_s: float = 210.0,
    safety_supervisor: bool = False,
    observation_schema: str = "bvr_world_v2",
) -> dict[str, Any]:
    device = next(policy.parameters()).device
    policy.eval()
    env = BVRDuelEnv(
        seed=seed,
        randomize=True,
        max_time_s=max_time_s,
        learner_index=0,
        safety_supervisor=safety_supervisor,
        observation_schema=observation_schema,
    )
    outcomes: list[dict[str, Any]] = []
    for episode in range(episodes):
        observation_blue, _ = env.reset(seed=seed + episode)
        tally = _new_selfplay_tally()
        previous_blue = OPTION_PRESS_DRY
        previous_red = OPTION_PRESS_DRY
        while not env._done:
            observation_red = env._observation_for(1, previous_red)
            with torch.no_grad():
                blue_option = int(
                    policy.act(
                        torch.as_tensor(
                            observation_blue,
                            dtype=torch.float32,
                            device=device,
                        ),
                        deterministic=True,
                    )[0].item()
                )
                red_option = int(
                    policy.act(
                        torch.as_tensor(
                            observation_red,
                            dtype=torch.float32,
                            device=device,
                        ),
                        deterministic=True,
                    )[0].item()
                )
            observation_blue, _reward, terminated, truncated, info = env.step(
                blue_option,
                opponent_option=red_option,
            )
            _record_selfplay_step(
                env,
                tally,
                info,
                blue_option=blue_option,
                red_option=red_option,
                previous_blue=previous_blue,
                previous_red=previous_red,
            )
            previous_blue = blue_option
            previous_red = red_option
            if terminated or truncated:
                break
        outcomes.append(_finalize_selfplay_outcome(env, tally))
    env.close()
    return aggregate_selfplay_outcomes(outcomes)


def evaluate_policy_match(
    policy_a: OptionActorCritic | OptionEnsemblePolicy,
    policy_b: OptionActorCritic | OptionEnsemblePolicy,
    *,
    episodes: int = 64,
    paired: bool = False,
    seed: int = 120_000,
    max_time_s: float = 210.0,
    safety_supervisor: bool = False,
) -> dict[str, Any]:
    """Head-to-head candidate match with blue/red assignments alternated."""
    schedule = MatchSchedule(episodes, seed, paired)
    device = next(policy_a.parameters()).device
    policy_b = policy_b.to(device)
    policy_a.eval()
    policy_b.eval()
    env = BVRDuelEnv(
        seed=seed,
        randomize=True,
        max_time_s=max_time_s,
        learner_index=0,
        safety_supervisor=safety_supervisor,
    )
    candidate_a_wins = 0
    candidate_b_wins = 0
    timeouts = 0
    mutual = 0
    merges = 0
    both_launched = 0
    a_launches = 0
    b_launches = 0
    a_hits = 0
    b_hits = 0
    for episode_seed, swap_sides in schedule:
        blue_policy = policy_b if swap_sides else policy_a
        red_policy = policy_a if swap_sides else policy_b
        env.reset(seed=episode_seed)
        tally = _new_selfplay_tally()
        previous_blue = OPTION_PRESS_DRY
        previous_red = OPTION_PRESS_DRY
        while not env._done:
            observation_blue = env._observation_for(
                0,
                previous_blue,
                observation_schema=getattr(
                    blue_policy, "observation_schema", "bvr_world_v2"
                ),
            )
            observation_red = env._observation_for(
                1,
                previous_red,
                observation_schema=getattr(
                    red_policy, "observation_schema", "bvr_world_v2"
                ),
            )
            with torch.no_grad():
                blue_option = int(
                    blue_policy.act(
                        torch.as_tensor(
                            observation_blue,
                            dtype=torch.float32,
                            device=device,
                        ),
                        deterministic=True,
                    )[0].item()
                )
                red_option = int(
                    red_policy.act(
                        torch.as_tensor(
                            observation_red,
                            dtype=torch.float32,
                            device=device,
                        ),
                        deterministic=True,
                    )[0].item()
                )
            _observation_blue, _reward, terminated, truncated, info = env.step(
                blue_option,
                opponent_option=red_option,
            )
            _record_selfplay_step(
                env,
                tally,
                info,
                blue_option=blue_option,
                red_option=red_option,
                previous_blue=previous_blue,
                previous_red=previous_red,
            )
            previous_blue = blue_option
            previous_red = red_option
            if terminated or truncated:
                break
        outcome = _finalize_selfplay_outcome(env, tally)
        reason = outcome["termination_reason"]
        direct_blue = reason in {
            "blue_win",
            "blue_win_red_altitude_loss",
        }
        direct_red = reason in {
            "blue_shot_down",
            "blue_altitude_loss",
        }
        schedule.record(
            episode_seed, swap_sides, reason,
            "blue" if direct_blue else "red" if direct_red else None,
        )
        if direct_blue:
            if swap_sides:
                candidate_b_wins += 1
            else:
                candidate_a_wins += 1
        elif direct_red:
            if swap_sides:
                candidate_a_wins += 1
            else:
                candidate_b_wins += 1
        if reason == "timeout":
            timeouts += 1
        if reason in {"mutual_kill", "mutual_altitude_loss"}:
            mutual += 1
        if reason == "wvr_transition":
            merges += 1
        both_launched += int(outcome["both_launched"])
        if swap_sides:
            a_launches += tally["launches"][1]
            b_launches += tally["launches"][0]
            a_hits += tally["hits"][1]
            b_hits += tally["hits"][0]
        else:
            a_launches += tally["launches"][0]
            b_launches += tally["launches"][1]
            a_hits += tally["hits"][0]
            b_hits += tally["hits"][1]
    env.close()
    return {
        **schedule.report(),
        "episodes": episodes,
        "candidate_a_direct_wins": candidate_a_wins,
        "candidate_b_direct_wins": candidate_b_wins,
        "candidate_a_win_rate": candidate_a_wins / max(episodes, 1),
        "candidate_b_win_rate": candidate_b_wins / max(episodes, 1),
        "timeout_rate": timeouts / max(episodes, 1),
        "mutual_rate": mutual / max(episodes, 1),
        "merge_rate": merges / max(episodes, 1),
        "both_launched_rate": both_launched / max(episodes, 1),
        "candidate_a_launches": a_launches,
        "candidate_b_launches": b_launches,
        "candidate_a_hits": a_hits,
        "candidate_b_hits": b_hits,
        "candidate_a_shot_pk": (
            a_hits / a_launches if a_launches else 0.0
        ),
        "candidate_b_shot_pk": (
            b_hits / b_launches if b_launches else 0.0
        ),
    }


def _selfplay_checkpoint_score(evaluation: dict[str, Any]) -> float:
    return float(
        evaluation["direct_decision_rate"]
        - 0.55 * evaluation["merge_rate"]
        - 0.30 * evaluation["timeout_rate"]
        + 0.20 * evaluation["both_launched_rate"]
        + 0.15 * evaluation["both_guided_at_least_once_rate"]
        - 0.05
        * (
            evaluation["blue"]["wasted_missiles_per_episode"]
            + evaluation["red"]["wasted_missiles_per_episode"]
        )
    )


def _collect_bc_dataset(
    *,
    steps: int,
    seed: int,
    max_time_s: float,
    randomize: bool,
    learner_index: int = 0,
    observation_schema: str = "bvr_world_v2",
) -> tuple[np.ndarray, np.ndarray]:
    env = BVRDuelEnv(
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
        learner_index=learner_index,
        safety_supervisor=False,
        observation_schema=observation_schema,
    )
    observations: list[np.ndarray] = []
    actions: list[int] = []
    observation, _ = env.reset(seed=seed)
    for step in range(steps):
        action = ace_option_for_observation(env)
        observations.append(np.asarray(observation, dtype=np.float32))
        actions.append(int(action))
        observation, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            next_seed = seed + 1 + step // 500
            observation, _ = env.reset(seed=next_seed)
    env.close()
    return np.asarray(observations), np.asarray(actions, dtype=np.int64)


def _collect_dagger_dataset(
    policy: OptionActorCritic,
    *,
    steps: int,
    seed: int,
    max_time_s: float,
    randomize: bool,
    observation_schema: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Label learner-visited BVR states with the onboard doctrine teacher."""
    env = BVRDuelEnv(
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
        learner_index=0,
        safety_supervisor=False,
        observation_schema=observation_schema,
    )
    observations: list[np.ndarray] = []
    actions: list[int] = []
    profile_index = 0
    observation, _ = env.reset(
        seed=seed,
        options={
            "opponent_profile": OPPONENT_PROFILES[0],
            "opponent_side": 1,
        },
    )
    for step in range(steps):
        expert_action = int(ace_option_for_observation(env))
        observations.append(np.asarray(observation, dtype=np.float32))
        actions.append(expert_action)
        with torch.no_grad():
            learner_action = int(
                policy.act(
                    torch.as_tensor(
                        observation,
                        dtype=torch.float32,
                        device=device,
                    ),
                    deterministic=True,
                )[0].item()
            )
        observation, _reward, terminated, truncated, _info = env.step(
            learner_action
        )
        if terminated or truncated:
            profile_index += 1
            observation, _ = env.reset(
                seed=seed + 1 + step // 256,
                options={
                    "opponent_profile": OPPONENT_PROFILES[
                        profile_index % len(OPPONENT_PROFILES)
                    ],
                    "opponent_side": 1 if profile_index % 2 == 0 else -1,
                },
            )
    env.close()
    return np.asarray(observations), np.asarray(actions, dtype=np.int64)


def _train_bc(
    policy: OptionActorCritic,
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    label_smoothing: float,
    device: torch.device,
    launch_weight: float = 1.0,
) -> float:
    if launch_weight <= 0.0:
        raise ValueError("launch_weight must be positive")
    optimizer = _ManualAdam(list(policy.parameters()), lr=learning_rate)
    obs_tensor = torch.as_tensor(observations, device=device)
    action_tensor = torch.as_tensor(actions, device=device)
    size = obs_tensor.shape[0]
    counts = torch.bincount(action_tensor, minlength=N_OPTIONS).float()
    # The teacher spends >75% of its time pressing and only ~0.2% launching.
    # Inverse-frequency weights make the rare launch/support decisions carry
    # comparable total gradient mass instead of being averaged away.
    class_weights = (
        size / (N_OPTIONS * counts.clamp_min(1.0))
    ).clamp_(0.25, 50.0)
    class_weights[OPTION_LAUNCH_INTERCEPT] *= float(launch_weight)
    generator = torch.Generator().manual_seed(1234)
    last_loss = 0.0
    for _epoch in range(epochs):
        permutation = torch.randperm(size, generator=generator).to(device)
        losses: list[float] = []
        for start in range(0, size, batch_size):
            indices = permutation[start : start + batch_size]
            logits = policy.logits(obs_tensor[indices])
            per_sample = nn.functional.cross_entropy(
                logits,
                action_tensor[indices],
                label_smoothing=label_smoothing,
                reduction="none",
            )
            loss = (
                per_sample * class_weights[action_tensor[indices]]
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.item()))
        last_loss = float(np.mean(losses))
    return last_loss


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps, num_envs = rewards.shape
    advantages = np.zeros_like(rewards, dtype=np.float64)
    running = np.zeros(num_envs, dtype=np.float64)
    for t in reversed(range(steps)):
        next_value = last_values if t == steps - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        running = delta + gamma * gae_lambda * nonterminal * running
        advantages[t] = running
    return advantages, advantages + values


def _ppo_update(
    policy: OptionActorCritic,
    optimizer: _ManualAdam,
    *,
    observations: np.ndarray,
    actions: np.ndarray,
    old_log_probs: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    teacher_actions: np.ndarray,
    config: DuelPPOConfig,
    device: torch.device,
) -> dict[str, float]:
    obs = torch.as_tensor(observations, dtype=torch.float32, device=device)
    action = torch.as_tensor(actions, dtype=torch.int64, device=device)
    old_log = torch.as_tensor(
        old_log_probs,
        dtype=torch.float32,
        device=device,
    )
    advantage = torch.as_tensor(
        advantages,
        dtype=torch.float32,
        device=device,
    )
    target_return = torch.as_tensor(
        returns,
        dtype=torch.float32,
        device=device,
    )
    teacher = torch.as_tensor(
        teacher_actions,
        dtype=torch.int64,
        device=device,
    )
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    size = obs.shape[0]
    generator = torch.Generator().manual_seed(config.seed + 991)
    stats: list[dict[str, float]] = []
    policy.train()
    for _epoch in range(config.epochs):
        permutation = torch.randperm(size, generator=generator).to(device)
        for start in range(0, size, config.minibatch_size):
            indices = permutation[start : start + config.minibatch_size]
            new_log, entropy, value = policy.evaluate_actions(
                obs[indices],
                action[indices],
            )
            log_ratio = new_log - old_log[indices]
            ratio = log_ratio.exp()
            surrogate_1 = ratio * advantage[indices]
            surrogate_2 = (
                torch.clamp(
                    ratio,
                    1.0 - config.clip_ratio,
                    1.0 + config.clip_ratio,
                )
                * advantage[indices]
            )
            policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
            value_loss = 0.5 * (value - target_return[indices]).pow(2).mean()
            entropy_loss = -entropy.mean()
            behavior_loss = nn.functional.cross_entropy(
                policy.logits(obs[indices]),
                teacher[indices],
            )
            loss = (
                policy_loss
                + config.value_coef * value_loss
                + config.entropy_coef * entropy_loss
                + config.behavior_coef * behavior_loss
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            stats.append(
                {
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy.mean().item()),
                    "behavior_loss": float(behavior_loss.item()),
                    "approx_kl": float(
                        ((ratio - 1.0) - log_ratio).mean().item()
                    ),
                }
            )
    return {
        key: float(np.mean([item[key] for item in stats]))
        for key in stats[0]
    }


def _checkpoint_score(evaluation: dict[str, Any]) -> float:
    # Direct BVR kills are the only success. Merge and timeout are explicitly
    # negative, and losses are penalized more than passive draws.
    return float(
        evaluation["direct_win_rate"]
        - 1.25 * evaluation["death_rate"]
        - 0.50 * evaluation["merge_rate"]
        - 0.80 * evaluation["timeout_rate"]
        + 0.08 * evaluation["survival_rate"]
        - 0.10 * evaluation["wasted_missiles_per_episode"]
        + 0.06 * evaluation.get("illumination_support_ratio", 0.0)
        - 0.02
        * min(float(evaluation.get("chaff_per_launch", 0.0)), 5.0)
        + 0.02 * evaluation["mean_return"] / 100.0
    )


def train_option_policy(
    config: DuelPPOConfig,
    output_dir: str | Path,
    *,
    init_checkpoint: str | Path | None = None,
    reward_config: OptionDuelRewardConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Behavior-clone the doctrine expert, then improve with discrete PPO."""
    set_seed(config.seed)
    device = torch.device("cpu")
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reward = reward_config or OptionDuelRewardConfig()
    if config.observation_schema not in BVR_DUEL_OBSERVATION_SCHEMAS:
        raise ValueError(
            f"Unknown BVR duel observation schema {config.observation_schema!r}"
        )
    observation_names = BVR_DUEL_OBSERVATION_SCHEMAS[
        config.observation_schema
    ]
    policy = OptionActorCritic(
        observation_dim=len(observation_names),
        hidden_sizes=config.hidden_sizes,
        observation_names=observation_names,
    ).to(device)
    if init_checkpoint is not None:
        source, _source_metadata = load_option_checkpoint(init_checkpoint)
        if not isinstance(source, OptionActorCritic):
            raise ValueError("BVR continuation init must be a single option policy")
        if (
            source.observation_dim != policy.observation_dim
            or source.n_options != policy.n_options
            or source.hidden_sizes != policy.hidden_sizes
        ):
            raise ValueError("BVR continuation init dimensions do not match")
        policy.load_state_dict(source.state_dict())
    metadata = {
        "stage": "init",
        "observation_names": list(observation_names),
        "observation_schema": config.observation_schema,
        "option_names": list(OPTION_NAMES),
        "opponent_profiles": list(OPPONENT_PROFILES),
        "duel_reward": asdict(reward),
        "config": asdict(config),
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
    }

    observations = np.zeros((0, len(observation_names)), dtype=np.float32)
    actions = np.zeros((0,), dtype=np.int64)
    bc_loss: float | None = None
    if config.bc_steps > 0 and config.bc_epochs > 0:
        observations, actions = _collect_bc_dataset(
            steps=config.bc_steps,
            seed=config.seed + 50_000,
            max_time_s=config.max_time_s,
            randomize=config.randomize,
            observation_schema=config.observation_schema,
        )
        bc_loss = _train_bc(
            policy,
            observations,
            actions,
            epochs=config.bc_epochs,
            batch_size=config.bc_batch_size,
            learning_rate=config.bc_learning_rate,
            label_smoothing=config.bc_label_smoothing,
            device=device,
            launch_weight=config.bc_launch_weight,
        )

    def teacher_accuracy_on_latest() -> float:
        if len(observations) == 0:
            return 0.0
        with torch.no_grad():
            predicted = policy.logits(
                torch.as_tensor(observations[-min(4096, len(observations)) :])
            ).argmax(dim=-1)
            target = torch.as_tensor(actions[-len(predicted) :])
            return float((predicted == target).float().mean())

    teacher_accuracy = teacher_accuracy_on_latest()
    bc_eval = evaluate_option_policy(
        policy,
        episodes_per_profile=max(2, config.eval_episodes_per_profile // 2),
        seed=config.seed + 60_000,
        max_time_s=config.max_time_s,
        randomize=config.randomize,
        observation_schema=config.observation_schema,
    )
    save_option_checkpoint(
        checkpoint_dir / "post_bc.pt",
        policy,
        {**metadata, "stage": "post_bc", "teacher_accuracy": teacher_accuracy},
    )
    dagger_history: list[dict[str, Any]] = []
    dagger_loss: float | None = None
    for dagger_round in range(config.dagger_rounds):
        dagger_observations, dagger_actions = _collect_dagger_dataset(
            policy,
            steps=config.dagger_steps,
            seed=config.seed + 70_000 + dagger_round * 10_000,
            max_time_s=config.max_time_s,
            randomize=config.randomize,
            observation_schema=config.observation_schema,
            device=device,
        )
        observations = np.concatenate(
            [observations, dagger_observations],
            axis=0,
        )
        actions = np.concatenate([actions, dagger_actions], axis=0)
        dagger_loss = _train_bc(
            policy,
            observations,
            actions,
            epochs=config.dagger_epochs,
            batch_size=config.bc_batch_size,
            learning_rate=config.bc_learning_rate * 0.2,
            label_smoothing=config.bc_label_smoothing,
            device=device,
            launch_weight=config.bc_launch_weight,
        )
        teacher_accuracy = teacher_accuracy_on_latest()
        dagger_eval = evaluate_option_policy(
            policy,
            episodes_per_profile=config.eval_episodes_per_profile,
            seed=config.seed + 65_000 + dagger_round * 1_000,
            max_time_s=config.max_time_s,
            randomize=config.randomize,
            observation_schema=config.observation_schema,
        )
        dagger_history.append(
            {
                "round": dagger_round + 1,
                "dataset_size": len(observations),
                "loss": dagger_loss,
                "teacher_accuracy": teacher_accuracy,
                "evaluation": dagger_eval,
            }
        )
        save_option_checkpoint(
            checkpoint_dir / f"dagger_r{dagger_round + 1}.pt",
            policy,
            {
                **metadata,
                "stage": f"dagger_{dagger_round + 1}",
                "teacher_accuracy": teacher_accuracy,
                "evaluation": dagger_eval,
            },
        )
        bc_eval = dagger_eval
    best_score = _checkpoint_score(bc_eval)
    best_eval = bc_eval
    best_path = checkpoint_dir / "best.pt"
    save_option_checkpoint(
        best_path,
        policy,
        {
            **metadata,
            "stage": "best_post_bc",
            "evaluation": bc_eval,
            "teacher_accuracy": teacher_accuracy,
        },
    )

    num_envs = config.num_envs
    envs = [
        BVRDuelEnv(
            seed=config.seed + index,
            randomize=config.randomize,
            max_time_s=config.max_time_s,
            reward_config=reward,
            safety_supervisor=False,
            observation_schema=config.observation_schema,
        )
        for index in range(num_envs)
    ]
    observations_now = np.zeros(
        (num_envs, len(observation_names)),
        dtype=np.float32,
    )
    for index, env in enumerate(envs):
        profile = OPPONENT_PROFILES[index % len(OPPONENT_PROFILES)]
        observations_now[index], _ = env.reset(
            seed=config.seed + index,
            options={
                "opponent_profile": profile,
                "opponent_side": 1 if index % 2 == 0 else -1,
            },
        )
    optimizer = _ManualAdam(
        list(policy.parameters()),
        lr=config.learning_rate,
        eps=1e-5,
    )
    batch_size = num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    history: list[dict[str, Any]] = []
    metrics_path = output_path / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    latest_eval = bc_eval
    completed_steps = 0
    eval_every_iterations = max(
        1,
        int(round(config.eval_interval / max(batch_size, 1))),
    )
    last_eval_steps = 0
    policy.eval()

    for iteration in range(iterations):
        obs_buf = np.zeros(
            (config.rollout_steps, num_envs, len(observation_names)),
            dtype=np.float32,
        )
        action_buf = np.zeros(
            (config.rollout_steps, num_envs),
            dtype=np.int64,
        )
        teacher_buf = np.zeros_like(action_buf)
        log_buf = np.zeros(
            (config.rollout_steps, num_envs),
            dtype=np.float32,
        )
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)
        completed_episodes: list[dict[str, Any]] = []

        for step in range(config.rollout_steps):
            obs_buf[step] = observations_now
            for index, env in enumerate(envs):
                teacher_buf[step, index] = ace_option_for_observation(env)
            with torch.no_grad():
                action_t, log_t, _entropy, value_t = policy.act(
                    torch.as_tensor(observations_now, dtype=torch.float32)
                )
            actions_np = action_t.numpy()
            action_buf[step] = actions_np
            log_buf[step] = log_t.numpy()
            value_buf[step] = value_t.numpy()
            next_observations = np.empty_like(observations_now)
            for index, env in enumerate(envs):
                previous_option = env.previous_option
                option = int(actions_np[index])
                tally = _new_tally()
                # Training episodes are recorded only for coarse telemetry;
                # authoritative evaluation is run deterministically below.
                obs_next, env_reward, terminated, truncated, info = env.step(option)
                done = terminated or truncated
                reward_buf[step, index] = float(env_reward)
                done_buf[step, index] = float(done)
                if done:
                    _update_tally(
                        env,
                        tally,
                        env_reward,
                        info,
                        selected_option=option,
                        previous_option=previous_option,
                    )
                    completed_episodes.append(
                        _finalize_outcome(
                            env,
                            tally,
                            np.eye(N_OPTIONS, dtype=np.int64)[option],
                        )
                    )
                    next_seed = (
                        config.seed
                        + 100_000
                        + iteration * batch_size
                        + step * num_envs
                        + index
                    )
                    next_profile = OPPONENT_PROFILES[
                        (step + index + iteration) % len(OPPONENT_PROFILES)
                    ]
                    obs_next, _ = env.reset(
                        seed=next_seed,
                        options={
                            "opponent_profile": next_profile,
                            "opponent_side": 1 if (step + index) % 2 else -1,
                        },
                    )
                next_observations[index] = obs_next
            observations_now = next_observations

        with torch.no_grad():
            last_values = (
                policy.value(
                    torch.as_tensor(observations_now, dtype=torch.float32)
                )
                .numpy()
            )
        advantages, returns = _compute_gae(
            reward_buf,
            value_buf,
            done_buf,
            last_values,
            config.gamma,
            config.gae_lambda,
        )
        update_stats = _ppo_update(
            policy,
            optimizer,
            observations=obs_buf.reshape(-1, obs_buf.shape[-1]),
            actions=action_buf.reshape(-1),
            old_log_probs=log_buf.reshape(-1),
            advantages=advantages.reshape(-1),
            returns=returns.reshape(-1),
            teacher_actions=teacher_buf.reshape(-1),
            config=config,
            device=device,
        )
        completed_steps += batch_size
        record: dict[str, Any] = {
            "iteration": iteration + 1,
            "env_steps": completed_steps,
            "completed_rollout_episodes": len(completed_episodes),
            "mean_rollout_reward": float(np.mean(reward_buf)),
            **update_stats,
        }
        if (
            iteration == 0
            or (iteration + 1) % eval_every_iterations == 0
            or iteration == iterations - 1
        ) and completed_steps != last_eval_steps:
            last_eval_steps = completed_steps
            latest_eval = evaluate_option_policy(
                policy,
                episodes_per_profile=config.eval_episodes_per_profile,
                seed=config.seed + completed_steps,
                max_time_s=config.max_time_s,
                randomize=config.randomize,
                observation_schema=config.observation_schema,
            )
            score = _checkpoint_score(latest_eval)
            record.update(
                {
                    "eval_direct_win_rate": latest_eval["direct_win_rate"],
                    "eval_death_rate": latest_eval["death_rate"],
                    "eval_merge_rate": latest_eval["merge_rate"],
                    "eval_timeout_rate": latest_eval["timeout_rate"],
                    "eval_shot_pk": latest_eval["missile_shot_pk"],
                    "eval_score": score,
                }
            )
            if score > best_score:
                best_score = score
                best_eval = latest_eval
                save_option_checkpoint(
                    best_path,
                    policy,
                    {
                        **metadata,
                        "stage": "best_ppo",
                        "env_steps": completed_steps,
                        "evaluation": latest_eval,
                    },
                )
        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if progress_callback is not None:
            progress_callback(record)

    final_eval = evaluate_option_policy(
        policy,
        episodes_per_profile=config.eval_episodes_per_profile,
        seed=config.seed + 900_000,
        max_time_s=config.max_time_s,
        randomize=config.randomize,
        observation_schema=config.observation_schema,
    )
    save_option_checkpoint(
        checkpoint_dir / "latest.pt",
        policy,
        {
            **metadata,
            "stage": "latest",
            "env_steps": completed_steps,
            "evaluation": final_eval,
        },
    )
    for env in envs:
        env.close()
    summary = {
        "config": asdict(config),
        "duel_reward": asdict(reward),
        "bc_loss": bc_loss,
        "dagger_loss": dagger_loss,
        "dagger_history": dagger_history,
        "teacher_accuracy": teacher_accuracy,
        "post_bc_eval": bc_eval,
        "best_eval": best_eval,
        "final_eval": final_eval,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(checkpoint_dir / "latest.pt"),
        "history": history,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def train_selfplay_option_policy(
    config: DuelPPOConfig,
    output_dir: str | Path,
    *,
    reward_config: OptionDuelRewardConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    frozen_opponent_fraction: float = 0.25,
    init_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Train one symmetric option policy with both aircraft learning.

    Half of environments expose the red aircraft's onboard observation and
    reward, half expose blue's. The shared network supplies both aircraft, so
    every gradient update teaches offensive employment and counter-play from
    both sides. A frozen post-BC snapshot is mixed in as a league opponent to
    reduce simultaneous-policy cycling.
    """
    if not 0.0 <= frozen_opponent_fraction <= 1.0:
        raise ValueError("frozen_opponent_fraction must lie in [0, 1].")
    set_seed(config.seed)
    device = torch.device("cpu")
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reward = reward_config or OptionDuelRewardConfig()
    if config.observation_schema not in BVR_DUEL_OBSERVATION_SCHEMAS:
        raise ValueError(
            f"Unknown BVR duel observation schema {config.observation_schema!r}"
        )
    observation_names = BVR_DUEL_OBSERVATION_SCHEMAS[
        config.observation_schema
    ]
    policy = OptionActorCritic(
        observation_dim=len(observation_names),
        hidden_sizes=config.hidden_sizes,
        exploration_mix=0.04,
        observation_names=observation_names,
    ).to(device)
    metadata = {
        "stage": "selfplay_init",
        "training_mode": "symmetric_shared_selfplay",
        "observation_names": list(observation_names),
        "observation_schema": config.observation_schema,
        "option_names": list(OPTION_NAMES),
        "observation_mode": "sensor",
        "policy_observation_uses_ground_truth_target": False,
        "duel_reward": asdict(reward),
        "config": asdict(config),
        "frozen_opponent_fraction": frozen_opponent_fraction,
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
    }

    if init_checkpoint is not None:
        source, _source_metadata = load_option_checkpoint(init_checkpoint)
        if (
            source.observation_dim != policy.observation_dim
            or source.n_options != policy.n_options
        ):
            raise ValueError(
                "Self-play init checkpoint does not match current option "
                "observation/action dimensions."
            )
        policy.load_state_dict(source.state_dict())
        if config.behavior_coef > 0.0:
            agreement_obs, agreement_actions = _collect_bc_dataset(
                steps=min(2048, max(config.bc_steps, 2048)),
                seed=config.seed + 50_000,
                max_time_s=config.max_time_s,
                randomize=config.randomize,
                learner_index=0,
                observation_schema=config.observation_schema,
            )
            observations = agreement_obs
            actions = agreement_actions
        else:
            observations = np.zeros(
                (0, policy.observation_dim),
                dtype=np.float32,
            )
            actions = np.zeros((0,), dtype=np.int64)
        bc_loss = 0.0
    else:
        half_bc = max(1, config.bc_steps // 2)
        blue_obs, blue_actions = _collect_bc_dataset(
            steps=half_bc,
            seed=config.seed + 50_000,
            max_time_s=config.max_time_s,
            randomize=config.randomize,
            learner_index=0,
            observation_schema=config.observation_schema,
        )
        red_obs, red_actions = _collect_bc_dataset(
            steps=half_bc,
            seed=config.seed + 51_000,
            max_time_s=config.max_time_s,
            randomize=config.randomize,
            learner_index=1,
            observation_schema=config.observation_schema,
        )
        observations = np.concatenate([blue_obs, red_obs], axis=0)
        actions = np.concatenate([blue_actions, red_actions], axis=0)
        bc_loss = _train_bc(
            policy,
            observations,
            actions,
            epochs=config.bc_epochs,
            batch_size=config.bc_batch_size,
            learning_rate=config.bc_learning_rate,
            label_smoothing=config.bc_label_smoothing,
            device=device,
            launch_weight=config.bc_launch_weight,
        )
    if len(observations) > 0:
        with torch.no_grad():
            sample = torch.as_tensor(
                observations[: min(4096, len(observations))]
            )
            predicted = policy.logits(sample).argmax(dim=-1)
            teacher_accuracy = float(
                (
                    predicted
                    == torch.as_tensor(actions[: len(predicted)])
                )
                .float()
                .mean()
            )
    else:
        teacher_accuracy = 0.0
    eval_episodes = max(8, config.eval_episodes_per_profile * 2)
    bc_eval = evaluate_selfplay_policy(
        policy,
        episodes=eval_episodes,
        seed=config.seed + 60_000,
        max_time_s=config.max_time_s,
        observation_schema=config.observation_schema,
    )
    save_option_checkpoint(
        checkpoint_dir / "post_bc.pt",
        policy,
        {
            **metadata,
            "stage": "selfplay_post_bc",
            "teacher_accuracy": teacher_accuracy,
            "evaluation": bc_eval,
        },
    )
    best_score = _selfplay_checkpoint_score(bc_eval)
    best_eval = bc_eval
    best_path = checkpoint_dir / "best.pt"
    save_option_checkpoint(
        best_path,
        policy,
        {
            **metadata,
            "stage": "selfplay_best_post_bc",
            "teacher_accuracy": teacher_accuracy,
            "evaluation": bc_eval,
        },
    )
    frozen = copy.deepcopy(policy)
    frozen.eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)

    num_envs = config.num_envs
    envs = [
        BVRDuelEnv(
            seed=config.seed + index,
            randomize=config.randomize,
            max_time_s=config.max_time_s,
            reward_config=reward,
            learner_index=index % 2,
            safety_supervisor=False,
            observation_schema=config.observation_schema,
        )
        for index in range(num_envs)
    ]
    observations_now = np.zeros(
        (num_envs, len(observation_names)),
        dtype=np.float32,
    )
    opponent_previous = np.full(
        num_envs,
        OPTION_PRESS_DRY,
        dtype=np.int64,
    )
    for index, env in enumerate(envs):
        observations_now[index], _ = env.reset(
            seed=config.seed + index,
            options={
                "opponent_profile": OPPONENT_PROFILES[
                    index % len(OPPONENT_PROFILES)
                ],
                "opponent_side": 1 if index % 2 == 0 else -1,
            },
        )
    optimizer = _ManualAdam(
        list(policy.parameters()),
        lr=config.learning_rate,
        eps=1e-5,
    )
    batch_size = num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    eval_every_iterations = max(
        1,
        int(round(config.eval_interval / max(batch_size, 1))),
    )
    history: list[dict[str, Any]] = []
    metrics_path = output_path / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    completed_steps = 0
    last_eval_steps = 0
    policy.eval()

    for iteration in range(iterations):
        obs_buf = np.zeros(
            (config.rollout_steps, num_envs, len(observation_names)),
            dtype=np.float32,
        )
        action_buf = np.zeros(
            (config.rollout_steps, num_envs),
            dtype=np.int64,
        )
        teacher_buf = np.zeros_like(action_buf)
        log_buf = np.zeros((config.rollout_steps, num_envs), dtype=np.float32)
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)

        for step in range(config.rollout_steps):
            obs_buf[step] = observations_now
            if config.behavior_coef > 0.0:
                for index, env in enumerate(envs):
                    teacher_buf[step, index] = ace_option_for_observation(env)
            opponent_observations = np.zeros_like(observations_now)
            for index, env in enumerate(envs):
                opponent_observations[index] = env._observation_for(
                    env.opponent_index,
                    int(opponent_previous[index]),
                )
            with torch.no_grad():
                learner_tensor = torch.as_tensor(
                    observations_now,
                    dtype=torch.float32,
                )
                action_t, log_t, _entropy, value_t = policy.act(learner_tensor)
                opponent_tensor = torch.as_tensor(
                    opponent_observations,
                    dtype=torch.float32,
                )
                frozen_actions = frozen.act(opponent_tensor)[0]
                current_actions = policy.act(opponent_tensor)[0]
            actions_np = action_t.numpy()
            opponent_actions_np = current_actions.numpy()
            frozen_env_count = int(
                round(frozen_opponent_fraction * num_envs)
            )
            if frozen_env_count > 0:
                for index in range(num_envs):
                    if ((index + step) % num_envs) < frozen_env_count:
                        opponent_actions_np[index] = frozen_actions[
                            index
                        ].item()
            action_buf[step] = actions_np
            log_buf[step] = log_t.numpy()
            value_buf[step] = value_t.numpy()
            next_observations = np.empty_like(observations_now)
            for index, env in enumerate(envs):
                action = int(actions_np[index])
                opponent_action = int(opponent_actions_np[index])
                obs_next, env_reward, terminated, truncated, _info = env.step(
                    action,
                    opponent_option=opponent_action,
                )
                done = terminated or truncated
                reward_buf[step, index] = float(env_reward)
                done_buf[step, index] = float(done)
                opponent_previous[index] = opponent_action
                if done:
                    next_seed = (
                        config.seed
                        + 200_000
                        + iteration * batch_size
                        + step * num_envs
                        + index
                    )
                    obs_next, _ = env.reset(seed=next_seed)
                    opponent_previous[index] = OPTION_PRESS_DRY
                next_observations[index] = obs_next
            observations_now = next_observations

        with torch.no_grad():
            last_values = (
                policy.value(
                    torch.as_tensor(observations_now, dtype=torch.float32)
                )
                .numpy()
            )
        advantages, returns = _compute_gae(
            reward_buf,
            value_buf,
            done_buf,
            last_values,
            config.gamma,
            config.gae_lambda,
        )
        update_stats = _ppo_update(
            policy,
            optimizer,
            observations=obs_buf.reshape(-1, obs_buf.shape[-1]),
            actions=action_buf.reshape(-1),
            old_log_probs=log_buf.reshape(-1),
            advantages=advantages.reshape(-1),
            returns=returns.reshape(-1),
            teacher_actions=teacher_buf.reshape(-1),
            config=config,
            device=device,
        )
        completed_steps += batch_size
        record: dict[str, Any] = {
            "iteration": iteration + 1,
            "env_steps": completed_steps,
            "mean_rollout_reward": float(np.mean(reward_buf)),
            "teacher_action_fraction": (
                float(np.mean(action_buf == teacher_buf))
                if config.behavior_coef > 0.0
                else 0.0
            ),
            "both_sides_sampled": True,
            **update_stats,
        }
        if (
            iteration == 0
            or (iteration + 1) % eval_every_iterations == 0
            or iteration == iterations - 1
        ) and completed_steps != last_eval_steps:
            last_eval_steps = completed_steps
            evaluation = evaluate_selfplay_policy(
                policy,
                episodes=eval_episodes,
                seed=config.seed + completed_steps,
                max_time_s=config.max_time_s,
                observation_schema=config.observation_schema,
            )
            score = _selfplay_checkpoint_score(evaluation)
            record.update(
                {
                    "eval_direct_rate": evaluation["direct_decision_rate"],
                    "eval_blue_direct_win_rate": evaluation[
                        "blue_direct_win_rate"
                    ],
                    "eval_red_direct_win_rate": evaluation[
                        "red_direct_win_rate"
                    ],
                    "eval_both_launched_rate": evaluation[
                        "both_launched_rate"
                    ],
                    "eval_both_guided_rate": evaluation[
                        "both_guided_at_least_once_rate"
                    ],
                    "eval_merge_rate": evaluation["merge_rate"],
                    "eval_timeout_rate": evaluation["timeout_rate"],
                    "eval_score": score,
                }
            )
            if score > best_score:
                best_score = score
                best_eval = evaluation
                save_option_checkpoint(
                    best_path,
                    policy,
                    {
                        **metadata,
                        "stage": "selfplay_best_ppo",
                        "env_steps": completed_steps,
                        "evaluation": evaluation,
                    },
                )
        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if progress_callback is not None:
            progress_callback(record)

    final_eval = evaluate_selfplay_policy(
        policy,
        episodes=eval_episodes,
        seed=config.seed + 900_000,
        max_time_s=config.max_time_s,
        observation_schema=config.observation_schema,
    )
    save_option_checkpoint(
        checkpoint_dir / "latest.pt",
        policy,
        {
            **metadata,
            "stage": "selfplay_latest",
            "env_steps": completed_steps,
            "evaluation": final_eval,
        },
    )
    for env in envs:
        env.close()
    summary = {
        "config": asdict(config),
        "training_mode": "symmetric_shared_selfplay",
        "duel_reward": asdict(reward),
        "bc_loss": bc_loss,
        "teacher_accuracy": teacher_accuracy,
        "post_bc_eval": bc_eval,
        "best_eval": best_eval,
        "final_eval": final_eval,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(checkpoint_dir / "latest.pt"),
        "history": history,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


@dataclass(frozen=True)
class LeagueConfig:
    generations: int = 2
    candidates_per_generation: int = 2
    generation1_steps: int = 24_576
    iteration_steps: int = 10_240
    bc_steps: int = 16_000
    bc_epochs: int = 50
    num_envs: int = 8
    rollout_steps: int = 128
    eval_interval: int = 4_096
    inner_eval_episodes: int = 4
    tournament_episodes: int = 32
    final_eval_episodes: int = 96
    max_time_s: float = 210.0
    seed: int = 101
    observation_schema: str = "bvr_world_v2"


def _run_round_robin(
    candidates: dict[str, Path],
    *,
    episodes: int,
    seed: int,
    max_time_s: float,
) -> tuple[str, dict[str, Any]]:
    loaded = {
        name: load_option_checkpoint(path)[0]
        for name, path in candidates.items()
    }
    standings = {
        name: {
            "wins": 0,
            "losses": 0,
            "direct_for": 0,
            "direct_against": 0,
        }
        for name in candidates
    }
    pairings: list[dict[str, Any]] = []
    names = list(candidates)
    for left_index in range(len(names)):
        for right_index in range(left_index + 1, len(names)):
            left = names[left_index]
            right = names[right_index]
            result = evaluate_policy_match(
                loaded[left],
                loaded[right],
                episodes=episodes,
                seed=seed + left_index * 10_000 + right_index * 1_000,
                max_time_s=max_time_s,
            )
            standings[left]["wins"] += result["candidate_a_direct_wins"]
            standings[left]["losses"] += result["candidate_b_direct_wins"]
            standings[left]["direct_for"] += result["candidate_a_direct_wins"]
            standings[left]["direct_against"] += result[
                "candidate_b_direct_wins"
            ]
            standings[right]["wins"] += result["candidate_b_direct_wins"]
            standings[right]["losses"] += result["candidate_a_direct_wins"]
            standings[right]["direct_for"] += result["candidate_b_direct_wins"]
            standings[right]["direct_against"] += result[
                "candidate_a_direct_wins"
            ]
            pairings.append(
                {"left": left, "right": right, **result}
            )
    champion = max(
        names,
        key=lambda name: (
            standings[name]["wins"] - standings[name]["losses"],
            standings[name]["wins"],
            -standings[name]["direct_against"],
        ),
    )
    return champion, {
        "standings": standings,
        "pairings": pairings,
        "champion": champion,
    }


def train_selfplay_league(
    config: LeagueConfig,
    output_dir: str | Path,
    *,
    initial_king_checkpoint: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Iterated king-of-the-hill: duel, select king, fine-tune challengers."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    generations: list[dict[str, Any]] = []
    candidate_paths: dict[str, Path] = {}
    king_name: str | None = None
    king_path: Path | None = None
    original_king_path: Path | None = None
    if initial_king_checkpoint is not None:
        source_path = Path(initial_king_checkpoint)
        load_option_checkpoint(source_path)
        king_name = "initial_king"
        king_path = source_path
        original_king_path = source_path

    for generation in range(1, config.generations + 1):
        new_names: list[str] = []
        for candidate_index in range(config.candidates_per_generation):
            name = f"g{generation}_c{candidate_index}"
            candidate_dir = output_path / name
            is_scratch_generation = (
                generation == 1 and initial_king_checkpoint is None
            )
            init_checkpoint = (
                None if is_scratch_generation else king_path
            )
            train_config = DuelPPOConfig(
                total_steps=(
                    config.generation1_steps
                    if is_scratch_generation
                    else config.iteration_steps
                ),
                num_envs=config.num_envs,
                rollout_steps=config.rollout_steps,
                bc_steps=config.bc_steps if is_scratch_generation else 0,
                bc_epochs=config.bc_epochs if is_scratch_generation else 1,
                eval_interval=config.eval_interval,
                eval_episodes_per_profile=config.inner_eval_episodes,
                max_time_s=config.max_time_s,
                seed=config.seed
                + generation * 1_000
                + candidate_index * 137,
                learning_rate=(
                    1.2e-4 if is_scratch_generation else 6e-5
                ),
                behavior_coef=0.0,
                observation_schema=config.observation_schema,
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "train_start",
                        "generation": generation,
                        "candidate": name,
                        "init_checkpoint": (
                            None
                            if init_checkpoint is None
                            else str(init_checkpoint)
                        ),
                    }
                )
            result = train_selfplay_option_policy(
                train_config,
                candidate_dir,
                init_checkpoint=init_checkpoint,
                frozen_opponent_fraction=(
                    1.0 if init_checkpoint is not None else 0.25
                ),
                progress_callback=None,
            )
            path = Path(result["final_checkpoint"])
            candidate_paths[name] = path
            new_names.append(name)
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "train_complete",
                        "generation": generation,
                        "candidate": name,
                        "checkpoint": str(path),
                    }
                )

        contenders = {name: candidate_paths[name] for name in new_names}
        if king_name is not None and king_path is not None:
            contenders[king_name] = king_path
        champion, tournament = _run_round_robin(
            contenders,
            episodes=config.tournament_episodes,
            seed=config.seed + generation * 20_000,
            max_time_s=config.max_time_s,
        )
        king_name = champion
        king_path = contenders[champion]
        generation_record = {
            "generation": generation,
            "new_candidates": new_names,
            **tournament,
        }
        generations.append(generation_record)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "king_selected",
                    "generation": generation,
                    "king": champion,
                    "checkpoint": str(king_path),
                    "standings": tournament["standings"],
                }
            )

    assert king_path is not None
    champion_policy, _champion_metadata = load_option_checkpoint(king_path)
    final_eval = evaluate_selfplay_policy(
        champion_policy,
        episodes=config.final_eval_episodes,
        seed=config.seed + 900_000,
        max_time_s=config.max_time_s,
        observation_schema=config.observation_schema,
    )
    vs_initial_king: dict[str, Any] | None = None
    if (
        original_king_path is not None
        and original_king_path != king_path
    ):
        initial_policy, _ = load_option_checkpoint(original_king_path)
        vs_initial_king = evaluate_policy_match(
            champion_policy,
            initial_policy,
            episodes=config.final_eval_episodes,
            seed=config.seed + 950_000,
            max_time_s=config.max_time_s,
        )
    champion_copy = output_path / "king.pt"
    save_option_checkpoint(
        champion_copy,
        champion_policy,
        {
            "stage": "league_king",
            "training_mode": "model_vs_model_king_league",
            "source_checkpoint": str(king_path),
            "initial_king_checkpoint": (
                str(original_king_path)
                if original_king_path is not None
                else None
            ),
            "league_config": asdict(config),
            "evaluation": final_eval,
            "vs_initial_king": vs_initial_king,
        },
    )
    summary = {
        "config": asdict(config),
        "initial_king_checkpoint": (
            str(original_king_path)
            if original_king_path is not None
            else None
        ),
        "generations": generations,
        "king": king_name,
        "king_checkpoint": str(champion_copy),
        "final_eval": final_eval,
        "vs_initial_king": vs_initial_king,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def fine_tune_alert_response(
    checkpoint: str | Path,
    output_checkpoint: str | Path,
    *,
    rollout_steps: int = 18_000,
    epochs: int = 12,
    seed: int = 191,
) -> dict[str, Any]:
    """DAgger-style alert fine-tune: focus only on RWR warning states."""
    policy, metadata = load_option_checkpoint(checkpoint)
    device = next(policy.parameters()).device
    policy.eval()
    env = BVRDuelEnv(
        seed=seed,
        randomize=True,
        max_time_s=210.0,
        learner_index=0,
        safety_supervisor=False,
    )
    observations: list[np.ndarray] = []
    actions: list[int] = []
    search_alert_count = 0
    lock_alert_count = 0
    launch_alert_count = 0
    observation, _ = env.reset(seed=seed)
    profiles = list(OPPONENT_PROFILES)
    for step in range(rollout_steps):
        if step % 500 == 0:
            observation, _ = env.reset(
                seed=seed + step,
                options={
                    "opponent_profile": profiles[(step // 500) % len(profiles)],
                    "opponent_side": 1 if step % 2 == 0 else -1,
                },
            )
        rwr = env.env.sensor_model.rwr[env.learner_index]
        search_alert = bool(
            rwr.emitter_warning
            and not rwr.lock_warning
            and not rwr.launch_warning
        )
        lock_alert = bool(
            rwr.lock_warning and not rwr.launch_warning
        )
        if search_alert or lock_alert or rwr.launch_warning:
            teacher_action = ace_option_for_observation(env)
            observations.append(np.asarray(observation, dtype=np.float32))
            actions.append(int(teacher_action))
            if search_alert:
                search_alert_count += 1
            elif lock_alert:
                lock_alert_count += 1
            else:
                launch_alert_count += 1
        with torch.no_grad():
            action = int(
                policy.act(
                    torch.as_tensor(
                        observation,
                        dtype=torch.float32,
                        device=device,
                    ),
                    deterministic=True,
                )[0].item()
            )
        observation, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset(
                seed=seed + step + 1,
                options={
                    "opponent_profile": profiles[(step // 500) % len(profiles)],
                    "opponent_side": 1 if step % 2 == 0 else -1,
                },
            )
    if not observations:
        raise RuntimeError("No RWR alert states were encountered.")
    alert_observations = np.asarray(observations, dtype=np.float32)
    alert_actions = np.asarray(actions, dtype=np.int64)
    defensive = {
        OPTION_NAMES.index("BEAM_L"),
        OPTION_NAMES.index("BEAM_R"),
        OPTION_NAMES.index("NOTCH_L"),
        OPTION_NAMES.index("NOTCH_R"),
        OPTION_NAMES.index("CRANK_SUPPORT_L"),
        OPTION_NAMES.index("CRANK_SUPPORT_R"),
        OPTION_NAMES.index("DRAG_EXTEND"),
    }
    tensor_obs = torch.as_tensor(
        alert_observations,
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        before_actions = policy.logits(tensor_obs).argmax(dim=-1)
        before_defensive_rate = float(
            torch.isin(
                before_actions.cpu(),
                torch.tensor(sorted(defensive)),
            ).float().mean()
        )
    # Preserve the rest of the policy with a small learning rate; only alert
    # observations are replayed into the update.
    loss = _train_bc(
        policy,
        alert_observations,
        alert_actions,
        epochs=epochs,
        batch_size=128,
        learning_rate=2e-4,
        label_smoothing=0.01,
        device=device,
    )
    with torch.no_grad():
        after_actions = policy.logits(tensor_obs).argmax(dim=-1)
        after_defensive_rate = float(
            torch.isin(
                after_actions.cpu(),
                torch.tensor(sorted(defensive)),
            ).float().mean()
        )
    metadata = {
        **metadata,
        "stage": "alert_finetuned_guardian",
        "alert_finetune": {
            "base_checkpoint": str(checkpoint),
            "rollout_steps": rollout_steps,
            "alert_samples": int(len(alert_actions)),
            "search_alert_samples": int(search_alert_count),
            "lock_alert_samples": int(lock_alert_count),
            "launch_alert_samples": int(launch_alert_count),
            "before_requested_defensive_rate": before_defensive_rate,
            "after_requested_defensive_rate": after_defensive_rate,
            "loss": loss,
        },
    }
    save_option_checkpoint(output_checkpoint, policy, metadata)
    return metadata["alert_finetune"]
