"""BC + PPO trainer and tactical auditor for sensor-only WVR options."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from ..evaluation.matches import MatchSchedule
from ..evaluation.wvr import WvrDuel, WvrOptionPilot
from ..core.wvr_tactics import (
    OPTION_BREAK_LEFT,
    OPTION_BREAK_RIGHT,
    OPTION_LAG,
    OPTION_LEAD,
    OPTION_PURE,
    WVR_N_OPTIONS,
    WVR_OBSERVATION_SCHEMAS,
    WVR_OPTION_NAMES,
    WVR_TACTICS_OBSERVATION_NAMES,
    WvrTacticsEnv,
    wvr_ace_option_for_observation,
)
from ..core.gym_env import OBSERVATION_NAMES
from ..core.wvr_versus import WvrVersusEnv
from .bvr_duel import (
    DuelPPOConfig,
    OptionActorCritic,
    _ManualAdam,
    _compute_gae,
    _ppo_update,
    set_seed,
)
from .policy import ActorCritic, load_policy_checkpoint


@dataclass(frozen=True)
class WvrPPOConfig:
    total_steps: int = 12_288
    num_envs: int = 8
    rollout_steps: int = 64
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 1.2e-4
    entropy_coef: float = 0.004
    value_coef: float = 0.5
    behavior_coef: float = 0.25
    max_grad_norm: float = 0.5
    epochs: int = 3
    minibatch_size: int = 256
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 501
    bc_steps: int = 12_000
    bc_epochs: int = 45
    bc_batch_size: int = 256
    bc_learning_rate: float = 1e-3
    eval_interval: int = 4_096
    eval_episodes: int = 24
    max_time_s: float = 90.0
    observation_mode: str = "sensor"
    observation_schema: str = "v2"


def _wvr_observation_names(schema: str) -> tuple[str, ...]:
    if schema not in WVR_OBSERVATION_SCHEMAS:
        raise ValueError(f"Unknown WVR observation schema {schema!r}")
    return tuple(WVR_OBSERVATION_SCHEMAS[schema])


def _check_v2_dimensions(observation_dim: int, n_options: int) -> None:
    if observation_dim != len(WVR_TACTICS_OBSERVATION_NAMES) or n_options != WVR_N_OPTIONS:
        raise ValueError("WVR v2 checkpoint dimensions do not match the observation and option schema")


def _check_v2_schema(payload: dict[str, Any], label: str) -> None:
    if payload.get("schema_version", 2) != 2:
        raise ValueError(f"{label} schema version mismatch.")
    if tuple(payload.get("observation_names", ())) != WVR_TACTICS_OBSERVATION_NAMES:
        raise ValueError(f"{label} observation schema mismatch.")
    if tuple(payload.get("option_names", ())) != WVR_OPTION_NAMES:
        raise ValueError(f"{label} option schema mismatch.")
    _check_v2_dimensions(payload.get("observation_dim"), payload.get("n_options"))


def save_wvr_tactics_checkpoint(
    path: str | Path,
    policy: OptionActorCritic,
    metadata: dict[str, Any],
) -> None:
    schema = str(metadata.get("observation_schema", "v2"))
    names = _wvr_observation_names(schema)
    if policy.observation_dim != len(names) or policy.n_options != WVR_N_OPTIONS:
        raise ValueError("WVR checkpoint dimensions do not match its observation schema")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": f"skyweave-wvr-tactics-{schema}",
            "schema_version": int(schema[1:]),
            "observation_dim": policy.observation_dim,
            "n_options": policy.n_options,
            "hidden_sizes": list(policy.hidden_sizes),
            "observation_names": list(names),
            "option_names": list(WVR_OPTION_NAMES),
            "exploration_mix": policy.exploration_mix,
            "model_state_dict": policy.state_dict(),
            "metadata": metadata,
        },
        output,
    )


def load_wvr_tactics_checkpoint(
    path: str | Path,
) -> tuple[OptionActorCritic, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    prefix = "skyweave-wvr-tactics-"
    fmt = str(payload.get("format", ""))
    if not fmt.startswith(prefix):
        raise ValueError("Unsupported WVR tactics checkpoint.")
    schema = fmt.removeprefix(prefix)
    names = _wvr_observation_names(schema)
    if (
        payload.get("schema_version") != int(schema[1:])
        or tuple(payload.get("observation_names", ())) != names
        or payload.get("observation_dim") != len(names)
        or payload.get("n_options") != WVR_N_OPTIONS
    ):
        raise ValueError("WVR observation schema mismatch")
    policy = OptionActorCritic(
        observation_dim=int(payload["observation_dim"]),
        n_options=int(payload["n_options"]),
        hidden_sizes=tuple(int(v) for v in payload["hidden_sizes"]),
        exploration_mix=float(payload.get("exploration_mix", 0.04)),
    )
    policy.load_state_dict(payload["model_state_dict"])
    metadata = dict(payload.get("metadata", {}))
    metadata["observation_schema"] = schema
    metadata["observation_names"] = list(names)
    return policy, metadata


class WvrMoEPolicy(nn.Module):
    """Learned tactical gate over a fine BFM expert and discrete maneuvers."""

    def __init__(
        self,
        gate: OptionActorCritic,
        bfm_expert: ActorCritic,
        metadata: dict[str, Any],
    ) -> None:
        super().__init__()
        self.gate = gate
        self.bfm_expert = bfm_expert
        self.metadata = dict(metadata)
        self.observation_dim = gate.observation_dim
        self.n_options = gate.n_options
        self.exploration_mix = 0.0
        self.bfm_expert.eval()

    def act(
        self,
        observations: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.gate.act(
            observations,
            deterministic=deterministic,
        )

    def bfm_action(self, base_observations: torch.Tensor) -> torch.Tensor:
        return self.bfm_expert.act(
            base_observations,
            deterministic=True,
        )[0]

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.gate.value(observations)


def save_wvr_moe_checkpoint(
    path: str | Path,
    gate: OptionActorCritic,
    bfm_expert: ActorCritic,
    metadata: dict[str, Any],
) -> None:
    _check_v2_dimensions(gate.observation_dim, gate.n_options)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "skyweave-wvr-moe-v2",
            "schema_version": 2,
            "observation_dim": gate.observation_dim,
            "n_options": gate.n_options,
            "hidden_sizes": list(gate.hidden_sizes),
            "observation_names": list(WVR_TACTICS_OBSERVATION_NAMES),
            "option_names": list(WVR_OPTION_NAMES),
            "gate_state_dict": gate.state_dict(),
            "bfm_observation_dim": bfm_expert.observation_dim,
            "bfm_action_dim": bfm_expert.action_dim,
            "bfm_hidden_sizes": list(bfm_expert.hidden_sizes),
            "bfm_state_dict": bfm_expert.state_dict(),
            "metadata": metadata,
        },
        output,
    )


def load_wvr_moe_checkpoint(
    path: str | Path,
) -> tuple[WvrMoEPolicy, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "skyweave-wvr-moe-v2":
        raise ValueError("Unsupported WVR MoE checkpoint.")
    _check_v2_schema(payload, "WVR MoE")
    gate = OptionActorCritic(
        observation_dim=int(payload["observation_dim"]),
        n_options=int(payload["n_options"]),
        hidden_sizes=tuple(int(v) for v in payload["hidden_sizes"]),
        exploration_mix=0.0,
    )
    gate.load_state_dict(payload["gate_state_dict"])
    bfm = ActorCritic(
        observation_dim=int(payload["bfm_observation_dim"]),
        action_dim=int(payload["bfm_action_dim"]),
        hidden_sizes=tuple(int(v) for v in payload["bfm_hidden_sizes"]),
    )
    bfm.load_state_dict(payload["bfm_state_dict"])
    metadata = dict(payload.get("metadata", {}))
    return WvrMoEPolicy(gate, bfm, metadata), metadata


def _collect_wvr_bc(
    steps: int,
    *,
    seed: int,
    max_time_s: float,
    observation_mode: str,
    observation_schema: str = "v2",
) -> tuple[np.ndarray, np.ndarray]:
    env = WvrTacticsEnv(
        seed=seed,
        randomize=True,
        max_time_s=max_time_s,
        observation_mode=observation_mode,
        observation_schema=observation_schema,
        curriculum_mix=True,
    )
    observations: list[np.ndarray] = []
    actions: list[int] = []
    observation, _ = env.reset(seed=seed)
    for step in range(steps):
        action = wvr_ace_option_for_observation(env)
        observations.append(np.asarray(observation, dtype=np.float32))
        actions.append(action)
        observation, _r, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset(seed=seed + step + 1)
    # Defensive episodes are intentionally short (the attacker starts with a
    # gun solution), so uniform time sampling under-represents the BREAK
    # decision by two orders of magnitude. Append explicit defensive drill
    # states instead of hoping a few terminal transitions survive averaging.
    defensive_steps = max(1000, steps // 8)
    env.start_kind = "defensive"
    observation, _ = env.reset(
        seed=seed + 50_000,
        options={"start_kind": "defensive"},
    )
    for step in range(defensive_steps):
        action = wvr_ace_option_for_observation(env)
        observations.append(np.asarray(observation, dtype=np.float32))
        actions.append(action)
        observation, _r, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset(
                seed=seed + 50_001 + step,
                options={"start_kind": "defensive"},
            )
    env.close()
    return np.asarray(observations), np.asarray(actions, dtype=np.int64)


def _train_weighted_bc(
    policy: OptionActorCritic,
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> float:
    optimizer = _ManualAdam(list(policy.parameters()), lr=learning_rate)
    obs = torch.as_tensor(observations, dtype=torch.float32)
    actions_t = torch.as_tensor(actions, dtype=torch.int64)
    size = obs.shape[0]
    counts = torch.bincount(actions_t, minlength=WVR_N_OPTIONS).float()
    weights = (
        size / (WVR_N_OPTIONS * counts.clamp_min(1.0))
    ).clamp_(0.25, 80.0)
    generator = torch.Generator().manual_seed(733)
    last_loss = 0.0
    for _epoch in range(epochs):
        order = torch.randperm(size, generator=generator)
        losses: list[float] = []
        for start in range(0, size, batch_size):
            indices = order[start : start + batch_size]
            logits = policy.logits(obs[indices])
            per_sample = nn.functional.cross_entropy(
                logits,
                actions_t[indices],
                label_smoothing=0.01,
                reduction="none",
            )
            loss = (
                per_sample * weights[actions_t[indices]]
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.item()))
        last_loss = float(np.mean(losses))
    return last_loss


def evaluate_wvr_tactics(
    policy: OptionActorCritic | WvrMoEPolicy | None,
    *,
    episodes: int = 24,
    seed: int = 600_000,
    max_time_s: float = 90.0,
    observation_mode: str = "sensor",
    observation_schema: str = "v2",
    start_kind: str | None = None,
) -> dict[str, Any]:
    device = (
        next(policy.parameters()).device
        if policy is not None
        else torch.device("cpu")
    )
    env = WvrTacticsEnv(
        seed=seed,
        randomize=True,
        max_time_s=max_time_s,
        observation_mode=observation_mode,
        observation_schema=observation_schema,
        start_kind=start_kind,
    )
    outcomes: list[dict[str, Any]] = []
    total_option_counts = np.zeros(WVR_N_OPTIONS, dtype=np.int64)
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        option_counts = np.zeros(WVR_N_OPTIONS, dtype=np.int64)
        previous = -1
        switches = 0
        break_flips = 0
        previous_break = -1
        engagements = 0
        solution_steps = 0
        threat_steps = 0
        threat_breaks = 0
        overshoot_steps = 0
        speed_values: list[float] = []
        energy_values: list[float] = []
        angle_values: list[float] = []
        lead_values: list[float] = []
        shots = 0
        hits = 0
        total_reward = 0.0
        first_solution_time: float | None = None
        first_fire_time: float | None = None
        previous_contact = bool(env.contact)
        lost_contact_at_s: float | None = None
        post_engagement_loss = False
        reacquisitions = 0
        reacquisition_latencies: list[float] = []
        ever_engaged = False
        while not env._done:
            pre_concepts, _pre_target = env._perceived()
            under_threat_at_decision = bool(
                pre_concepts is not None
                and pre_concepts.engagement_active
                and pre_concepts.enemy_gun_threat
            )
            if policy is None:
                option = wvr_ace_option_for_observation(env)
            else:
                with torch.no_grad():
                    option = int(
                        policy.act(
                            torch.as_tensor(
                                observation,
                                dtype=torch.float32,
                                device=device,
                            ),
                            deterministic=True,
                        )[0].item()
                    )
            effective_option = env._canonical_option(option)
            override_action = None
            if isinstance(policy, WvrMoEPolicy) and effective_option in {
                OPTION_LEAD,
                OPTION_PURE,
            }:
                with torch.no_grad():
                    bfm_action = (
                        policy.bfm_action(
                            torch.as_tensor(
                                observation[: len(OBSERVATION_NAMES)],
                                dtype=torch.float32,
                                device=device,
                            ).unsqueeze(0)
                        )[0]
                        .cpu()
                        .numpy()
                    )
                tactic_action = env._option_to_action(effective_option)
                override_action = np.asarray(bfm_action, dtype=np.float32)
                speed_blend = float(policy.metadata.get("speed_blend", 0.5))
                override_action[2] = (
                    (1.0 - speed_blend) * override_action[2]
                    + speed_blend * tactic_action[2]
                )
            observation, reward, terminated, truncated, info = env.step(
                option,
                override_action=override_action,
            )
            total_reward += float(reward)
            actual_option = int(info.get("wvr_option", option))
            if under_threat_at_decision:
                threat_steps += 1
                if actual_option in {
                    OPTION_BREAK_LEFT,
                    OPTION_BREAK_RIGHT,
                }:
                    threat_breaks += 1
            option_counts[actual_option] += 1
            if previous >= 0 and actual_option != previous:
                switches += 1
            previous = actual_option
            if actual_option in {OPTION_BREAK_LEFT, OPTION_BREAK_RIGHT}:
                if (
                    previous_break in {
                        OPTION_BREAK_LEFT,
                        OPTION_BREAK_RIGHT,
                    }
                    and previous_break != actual_option
                ):
                    break_flips += 1
                previous_break = actual_option
            else:
                previous_break = -1
            concepts = info.get("concepts") or {}
            step_time_s = float(info.get("time_s", env.base.world.time_s))
            if concepts.get("engagement_active"):
                ever_engaged = True
                engagements += 1
                solution_ready = bool(
                    concepts.get("gun_solution_ready")
                )
                solution_steps += int(solution_ready)
                if solution_ready and first_solution_time is None:
                    first_solution_time = step_time_s
                speed_values.append(float(concepts.get("speed_mps", 0.0)))
                energy_values.append(
                    float(concepts.get("energy_advantage_m", 0.0))
                )
                angle_values.append(
                    float(concepts.get("angle_off_deg", 180.0))
                )
                lead_values.append(
                    float(concepts.get("gun_lead_error_deg", 180.0))
                )
                if (
                    concepts.get("range_km", 99.0) < 0.75
                    and concepts.get("closure_mps", 0.0) > 70.0
                    and not concepts.get("gun_solution_ready")
                ):
                    overshoot_steps += 1
            gun_event = info.get("gun_event") or {}
            if gun_event.get("blue_fired"):
                shots += 1
                hits += int(bool(gun_event.get("blue_hit")))
                if first_fire_time is None:
                    first_fire_time = step_time_s
            contact_now = bool(env.contact)
            if ever_engaged:
                if previous_contact and not contact_now:
                    post_engagement_loss = True
                    if lost_contact_at_s is None:
                        lost_contact_at_s = step_time_s
                elif not previous_contact and contact_now:
                    if lost_contact_at_s is not None:
                        reacquisitions += 1
                        reacquisition_latencies.append(
                            max(0.0, step_time_s - lost_contact_at_s)
                        )
                        lost_contact_at_s = None
            previous_contact = contact_now
            if terminated or truncated:
                break
        reason = str(info.get("termination_reason"))
        total_option_counts += option_counts
        outcomes.append(
            {
                "win": float(reason == "gun_hit"),
                "death": float(reason == "blue_shot_down"),
                "mutual": float(reason in {"mutual_gun_hit", "mutual_gun_solution"}),
                "timeout": float(reason == "timeout"),
                "time": float(info.get("time_s", 0.0)),
                "return": total_reward,
                "engagements": engagements,
                "solution_steps": solution_steps,
                "threat_steps": threat_steps,
                "threat_breaks": threat_breaks,
                "overshoot_steps": overshoot_steps,
                "shots": shots,
                "hits": hits,
                "switches": switches,
                "break_flips": break_flips,
                "first_solution_time": first_solution_time,
                "first_fire_time": first_fire_time,
                "post_engagement_loss": post_engagement_loss,
                "reacquisitions": reacquisitions,
                "reacquisition_latencies": reacquisition_latencies,
                "death_before_first_shot": bool(
                    reason == "blue_shot_down" and shots == 0
                ),
                "speed": float(np.mean(speed_values)) if speed_values else 0.0,
                "energy": float(np.mean(energy_values)) if energy_values else 0.0,
                "angle": float(np.mean(angle_values)) if angle_values else 180.0,
                "lead": float(np.mean(lead_values)) if lead_values else 180.0,
            }
        )
    decision_interval_s = float(env.base.scenario.decision_interval_s)
    env.close()

    def mean(key: str) -> float:
        return float(np.mean([float(item[key]) for item in outcomes]))

    engagement_steps = sum(item["engagements"] for item in outcomes)
    threat_steps = sum(item["threat_steps"] for item in outcomes)
    shots = sum(item["shots"] for item in outcomes)
    hits = sum(item["hits"] for item in outcomes)
    option_total = max(int(total_option_counts.sum()), 1)
    steps = sum(int(count) for count in total_option_counts)
    first_solution_times = [
        float(item["first_solution_time"])
        for item in outcomes
        if item["first_solution_time"] is not None
    ]
    reacquisition_latencies = [
        float(latency)
        for item in outcomes
        for latency in item["reacquisition_latencies"]
    ]
    loss_episodes = sum(
        1 for item in outcomes if item["post_engagement_loss"]
    )
    reacquisition_episodes = sum(
        1 for item in outcomes if item["reacquisitions"] > 0
    )
    return {
        "episodes": episodes,
        "win_rate": mean("win"),
        "death_rate": mean("death"),
        "mutual_rate": mean("mutual"),
        "timeout_rate": mean("timeout"),
        "mean_return": mean("return"),
        "mean_time_s": mean("time"),
        "gun_solution_step_rate": sum(
            item["solution_steps"] for item in outcomes
        )
        / max(engagement_steps, 1),
        "shots_fired": shots,
        "shots_hit": hits,
        "shot_hit_rate": hits / shots if shots else 0.0,
        "overshoot_step_rate": sum(
            item["overshoot_steps"] for item in outcomes
        )
        / max(engagement_steps, 1),
        "threat_break_response_rate": sum(
            item["threat_breaks"] for item in outcomes
        )
        / max(threat_steps, 1),
        "option_switches_per_100_steps": 100.0
        * sum(item["switches"] for item in outcomes)
        / max(steps, 1),
        "break_side_flips_per_episode": mean("break_flips"),
        "mean_engagement_speed_mps": mean("speed"),
        "mean_energy_advantage_m": mean("energy"),
        "mean_angle_off_deg": mean("angle"),
        "mean_gun_lead_error_deg": mean("lead"),
        "median_time_to_first_gun_solution_s": (
            float(np.median(first_solution_times))
            if first_solution_times
            else None
        ),
        "episodes_with_gun_solution": len(first_solution_times),
        "mean_time_in_gun_envelope_s": float(
            np.mean(
                [
                    item["solution_steps"] * decision_interval_s
                    for item in outcomes
                ]
            )
        ),
        "post_engagement_loss_episodes": loss_episodes,
        "reacquisition_episodes": reacquisition_episodes,
        "reacquisition_rate": (
            reacquisition_episodes / loss_episodes
            if loss_episodes
            else 0.0
        ),
        "mean_reacquisition_latency_s": (
            float(np.mean(reacquisition_latencies))
            if reacquisition_latencies
            else 0.0
        ),
        "deaths_before_first_shot": int(
            sum(item["death_before_first_shot"] for item in outcomes)
        ),
        "option_distribution": {
            name: float(total_option_counts[index] / option_total)
            for index, name in enumerate(WVR_OPTION_NAMES)
        },
    }


def _evaluate_with_defensive_probe(
    policy: OptionActorCritic | None,
    *,
    episodes: int,
    seed: int,
    max_time_s: float,
    observation_mode: str,
    observation_schema: str = "v2",
) -> dict[str, Any]:
    evaluation = evaluate_wvr_tactics(
        policy,
        episodes=episodes,
        seed=seed,
        max_time_s=max_time_s,
        observation_mode=observation_mode,
        observation_schema=observation_schema,
    )
    evaluation["defensive_probe"] = evaluate_wvr_tactics(
        policy,
        episodes=max(16, min(32, episodes // 2)),
        seed=seed + 500,
        max_time_s=max_time_s,
        observation_mode=observation_mode,
        observation_schema=observation_schema,
        start_kind="defensive",
    )
    return evaluation


def _versus_action(
    policy: OptionActorCritic | WvrMoEPolicy | ActorCritic,
    env: WvrVersusEnv,
    side: int,
    previous_option: int,
) -> tuple[int, np.ndarray]:
    device = next(policy.parameters()).device
    base_observation = env.base_observation(side)
    if (
        isinstance(policy, ActorCritic)
        and policy.observation_dim == len(OBSERVATION_NAMES)
    ):
        with torch.no_grad():
            action = (
                policy.act(
                    torch.as_tensor(
                        base_observation,
                        dtype=torch.float32,
                        device=device,
                    ),
                    deterministic=True,
                )[0]
                .cpu()
                .numpy()
            )
        return -1, np.asarray(action, dtype=np.float32)
    tactic_observation = env.tactic_observation(side, previous_option)
    if isinstance(policy, ActorCritic):
        with torch.no_grad():
            action = (
                policy.act(
                    torch.as_tensor(
                        tactic_observation,
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(0),
                    deterministic=True,
                )[0]
                [0]
                .cpu()
                .numpy()
            )
        return -1, np.asarray(action, dtype=np.float32)
    with torch.no_grad():
        option = int(
            policy.act(
                torch.as_tensor(
                    tactic_observation,
                    dtype=torch.float32,
                    device=device,
                ),
                deterministic=True,
            )[0].item()
        )
    tactic_action = env.tactic_action(side, option)
    if isinstance(policy, WvrMoEPolicy) and option in {
        OPTION_LEAD,
        OPTION_PURE,
    }:
        with torch.no_grad():
            bfm_action = (
                policy.bfm_action(
                    torch.as_tensor(
                        base_observation,
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(0)
                )[0]
                .cpu()
                .numpy()
            )
        blend = float(policy.metadata.get("speed_blend", 0.55))
        action = np.asarray(bfm_action, dtype=np.float32)
        action[2] = (
            (1.0 - blend) * action[2] + blend * tactic_action[2]
        )
        return option, action
    return option, tactic_action


def evaluate_wvr_match(
    policy_a: OptionActorCritic | WvrMoEPolicy | ActorCritic,
    policy_b: OptionActorCritic | WvrMoEPolicy | ActorCritic,
    *,
    episodes: int = 64,
    seed: int = 950_000,
    max_time_s: float = 90.0,
    start_kind: str | None = None,
) -> dict[str, Any]:
    """Direct sensor-vs-sensor match with red/blue assignments alternated."""
    env = WvrVersusEnv(
        seed=seed,
        max_time_s=max_time_s,
        observation_mode="sensor",
        start_kind=start_kind,
    )
    a_wins = 0
    b_wins = 0
    timeouts = 0
    mutual = 0
    a_shots = b_shots = 0
    a_hits = b_hits = 0
    a_options = np.zeros(WVR_N_OPTIONS, dtype=np.int64)
    b_options = np.zeros(WVR_N_OPTIONS, dtype=np.int64)
    for episode in range(episodes):
        swap = episode % 2 == 1
        blue_policy, red_policy = (
            (policy_b, policy_a) if swap else (policy_a, policy_b)
        )
        env.reset(seed=seed + episode)
        previous_blue = OPTION_LEAD
        previous_red = OPTION_LEAD
        while not env.done:
            option_blue, blue_action = _versus_action(
                blue_policy,
                env,
                0,
                previous_blue,
            )
            option_red, red_action = _versus_action(
                red_policy,
                env,
                1,
                previous_red,
            )
            if option_blue >= 0:
                previous_blue = option_blue
                if swap:
                    b_options[option_blue] += 1
                else:
                    a_options[option_blue] += 1
            if option_red >= 0:
                previous_red = option_red
                if swap:
                    a_options[option_red] += 1
                else:
                    b_options[option_red] += 1
            _obs_blue, _obs_red, done, info = env.step(
                blue_action,
                red_action,
            )
            gun_event = info.get("gun_event") or {}
            blue_fired = bool(gun_event.get("blue_fired"))
            red_fired = bool(gun_event.get("red_fired"))
            blue_hit = bool(gun_event.get("blue_hit"))
            red_hit = bool(gun_event.get("red_hit"))
            if blue_fired:
                if swap:
                    b_shots += 1
                    b_hits += int(blue_hit)
                else:
                    a_shots += 1
                    a_hits += int(blue_hit)
            if red_fired:
                if swap:
                    a_shots += 1
                    a_hits += int(red_hit)
                else:
                    b_shots += 1
                    b_hits += int(red_hit)
            if done:
                reason = str(info.get("termination_reason"))
                if reason == "gun_hit":
                    if swap:
                        b_wins += 1
                    else:
                        a_wins += 1
                elif reason == "blue_shot_down":
                    if swap:
                        a_wins += 1
                    else:
                        b_wins += 1
                elif reason in {"mutual_gun_hit", "mutual_gun_solution"}:
                    mutual += 1
                elif reason == "timeout":
                    timeouts += 1
                break
    a_total = max(int(a_options.sum()), 1)
    b_total = max(int(b_options.sum()), 1)
    return {
        "episodes": episodes,
        "candidate_a_win_rate": a_wins / max(episodes, 1),
        "candidate_b_win_rate": b_wins / max(episodes, 1),
        "candidate_a_wins": a_wins,
        "candidate_b_wins": b_wins,
        "mutual_rate": mutual / max(episodes, 1),
        "timeout_rate": timeouts / max(episodes, 1),
        "candidate_a_shot_hit_rate": a_hits / a_shots if a_shots else 0.0,
        "candidate_b_shot_hit_rate": b_hits / b_shots if b_shots else 0.0,
        "candidate_a_options": {
            name: float(a_options[i] / a_total)
            for i, name in enumerate(WVR_OPTION_NAMES)
        },
        "candidate_b_options": {
            name: float(b_options[i] / b_total)
            for i, name in enumerate(WVR_OPTION_NAMES)
        },
    }


def evaluate_wvr_option_match(
    policy_a: OptionActorCritic | WvrMoEPolicy,
    policy_b: OptionActorCritic | WvrMoEPolicy,
    *,
    episodes: int = 64,
    paired: bool = False,
    rotate_180: bool = False,
    seed: int = 950_000,
    max_time_s: float = 90.0,
    start_kind: str | None = None,
    curriculum_mix: bool = False,
    observation_schema: str = "v2",
) -> dict[str, Any]:
    """Model-vs-model option duel; both sides use canonical dwell/search rules."""
    schedule = MatchSchedule(episodes, seed, paired)
    env = WvrVersusEnv(
        seed=seed,
        max_time_s=max_time_s,
        observation_mode="sensor",
        observation_schema=observation_schema,
        curriculum_mix=curriculum_mix,
        start_kind=start_kind,
    )
    pilot_a = WvrOptionPilot(policy_a, observation_schema=observation_schema)
    pilot_b = WvrOptionPilot(policy_b, observation_schema=observation_schema)
    a_wins = b_wins = timeouts = mutual = 0
    a_shots = b_shots = a_hits = b_hits = 0
    a_reward = b_reward = 0.0
    a_options = np.zeros(WVR_N_OPTIONS, dtype=np.int64)
    b_options = np.zeros(WVR_N_OPTIONS, dtype=np.int64)
    for episode_seed, swap in schedule:
        blue, red = (pilot_b, pilot_a) if swap else (pilot_a, pilot_b)
        duel = WvrDuel(env, blue, red)
        duel.reset(seed=episode_seed, rotate_180=rotate_180)
        while not env.done:
            _ob, _or, blue_r, red_r, done, info = duel.step()
            chosen_blue = int(info["blue_option"])
            chosen_red = int(info["red_option"])
            if swap:
                b_options[chosen_blue] += 1
                a_options[chosen_red] += 1
                b_reward += float(blue_r)
                a_reward += float(red_r)
            else:
                a_options[chosen_blue] += 1
                b_options[chosen_red] += 1
                a_reward += float(blue_r)
                b_reward += float(red_r)
            gun_event = info.get("gun_event") or {}
            if gun_event.get("blue_fired"):
                blue_hit = int(bool(gun_event.get("blue_hit")))
                if swap:
                    b_shots += 1
                    b_hits += blue_hit
                else:
                    a_shots += 1
                    a_hits += blue_hit
            if gun_event.get("red_fired"):
                red_hit = int(bool(gun_event.get("red_hit")))
                if swap:
                    a_shots += 1
                    a_hits += red_hit
                else:
                    b_shots += 1
                    b_hits += red_hit
            if done:
                reason = str(info.get("termination_reason"))
                winner = None
                if reason in {"gun_hit", "target_altitude_loss"}:
                    winner = "blue"
                    if swap:
                        b_wins += 1
                    else:
                        a_wins += 1
                elif reason in {"blue_shot_down", "own_altitude_loss"}:
                    winner = "red"
                    if swap:
                        a_wins += 1
                    else:
                        b_wins += 1
                elif reason in {"mutual_gun_hit", "mutual_gun_solution"}:
                    mutual += 1
                elif reason == "timeout":
                    timeouts += 1
                schedule.record(episode_seed, swap, reason, winner)
                break
    a_total = max(int(a_options.sum()), 1)
    b_total = max(int(b_options.sum()), 1)
    return {
        **schedule.report(),
        **({"rotation_deg": 180} if rotate_180 else {}),
        "episodes": episodes,
        "candidate_a_direct_wins": a_wins,
        "candidate_b_direct_wins": b_wins,
        "candidate_a_win_rate": a_wins / max(episodes, 1),
        "candidate_b_win_rate": b_wins / max(episodes, 1),
        "mutual_rate": mutual / max(episodes, 1),
        "timeout_rate": timeouts / max(episodes, 1),
        "candidate_a_mean_return": a_reward / max(episodes, 1),
        "candidate_b_mean_return": b_reward / max(episodes, 1),
        "candidate_a_shot_hit_rate": a_hits / a_shots if a_shots else 0.0,
        "candidate_b_shot_hit_rate": b_hits / b_shots if b_shots else 0.0,
        "candidate_a_options": {
            name: float(a_options[i] / a_total)
            for i, name in enumerate(WVR_OPTION_NAMES)
        },
        "candidate_b_options": {
            name: float(b_options[i] / b_total)
            for i, name in enumerate(WVR_OPTION_NAMES)
        },
    }


def _wvr_score(evaluation: dict[str, Any]) -> float:
    score = (
        evaluation["win_rate"]
        - 0.90 * evaluation["death_rate"]
        - 0.60 * evaluation["timeout_rate"]
        + 0.12 * evaluation["shot_hit_rate"]
        + 0.10 * evaluation["gun_solution_step_rate"]
        + 0.10 * evaluation.get("reacquisition_rate", 0.0)
        + 0.06 * evaluation["threat_break_response_rate"]
        + 0.04 * math.tanh(
            evaluation["mean_energy_advantage_m"] / 1000.0
        )
        - 0.08 * evaluation["overshoot_step_rate"]
        - 0.01
        * evaluation["option_switches_per_100_steps"]
    )
    probe = evaluation.get("defensive_probe")
    if probe is not None:
        score += 0.12 * probe["threat_break_response_rate"]
    return float(score)


def train_wvr_tactics(
    config: WvrPPOConfig,
    output_dir: str | Path,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    set_seed(config.seed)
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    policy = OptionActorCritic(
        observation_dim=len(_wvr_observation_names(config.observation_schema)),
        n_options=WVR_N_OPTIONS,
        hidden_sizes=config.hidden_sizes,
        exploration_mix=0.04,
    )
    metadata = {
        "stage": "wvr_tactics_bc",
        "observation_names": list(_wvr_observation_names(config.observation_schema)),
        "observation_schema": config.observation_schema,
        "option_names": list(WVR_OPTION_NAMES),
        "observation_mode": config.observation_mode,
        "policy_observation_uses_ground_truth_target": bool(
            config.observation_mode == "privileged"
        ),
        "config": asdict(config),
    }
    observations, actions = _collect_wvr_bc(
        config.bc_steps,
        seed=config.seed + 20_000,
        max_time_s=config.max_time_s,
        observation_mode=config.observation_mode,
        observation_schema=config.observation_schema,
    )
    bc_loss = _train_weighted_bc(
        policy,
        observations,
        actions,
        epochs=config.bc_epochs,
        batch_size=config.bc_batch_size,
        learning_rate=config.bc_learning_rate,
    )
    bc_eval = _evaluate_with_defensive_probe(
        policy,
        episodes=config.eval_episodes,
        seed=config.seed + 30_000,
        max_time_s=config.max_time_s,
        observation_mode=config.observation_mode,
        observation_schema=config.observation_schema,
    )
    save_wvr_tactics_checkpoint(
        checkpoint_dir / "post_bc.pt",
        policy,
        {**metadata, "bc_loss": bc_loss, "evaluation": bc_eval},
    )
    best_score = _wvr_score(bc_eval)
    best_eval = bc_eval
    best_path = checkpoint_dir / "best.pt"
    save_wvr_tactics_checkpoint(
        best_path,
        policy,
        {**metadata, "stage": "wvr_best_post_bc", "evaluation": bc_eval},
    )

    envs = [
        WvrTacticsEnv(
            seed=config.seed + index,
            randomize=True,
            observation_mode=config.observation_mode,
            observation_schema=config.observation_schema,
            max_time_s=config.max_time_s,
            curriculum_mix=True,
        )
        for index in range(config.num_envs)
    ]
    observations_now = np.stack(
        [env.reset(seed=config.seed + i)[0] for i, env in enumerate(envs)]
    ).astype(np.float32)
    optimizer = _ManualAdam(
        list(policy.parameters()),
        lr=config.learning_rate,
        eps=1e-5,
    )
    batch_size = config.num_envs * config.rollout_steps
    iterations = max(1, config.total_steps // batch_size)
    ppo_config = DuelPPOConfig(
        total_steps=config.total_steps,
        num_envs=config.num_envs,
        rollout_steps=config.rollout_steps,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_ratio=config.clip_ratio,
        learning_rate=config.learning_rate,
        entropy_coef=config.entropy_coef,
        value_coef=config.value_coef,
        behavior_coef=config.behavior_coef,
        max_grad_norm=config.max_grad_norm,
        epochs=config.epochs,
        minibatch_size=config.minibatch_size,
        hidden_sizes=config.hidden_sizes,
        seed=config.seed,
        max_time_s=config.max_time_s,
    )
    history: list[dict[str, Any]] = []
    metrics_path = output_path / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    eval_every = max(
        1,
        int(round(config.eval_interval / max(batch_size, 1))),
    )
    completed = 0
    policy.eval()
    for iteration in range(iterations):
        obs_buf = np.zeros(
            (config.rollout_steps, config.num_envs, policy.observation_dim),
            dtype=np.float32,
        )
        action_buf = np.zeros(
            (config.rollout_steps, config.num_envs),
            dtype=np.int64,
        )
        teacher_buf = np.zeros_like(action_buf)
        log_buf = np.zeros((config.rollout_steps, config.num_envs), dtype=np.float32)
        value_buf = np.zeros_like(log_buf)
        reward_buf = np.zeros_like(log_buf)
        done_buf = np.zeros_like(log_buf)
        for step in range(config.rollout_steps):
            obs_buf[step] = observations_now
            for index, env in enumerate(envs):
                teacher_buf[step, index] = wvr_ace_option_for_observation(env)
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
                obs_next, reward, terminated, truncated, _info = env.step(
                    int(actions_np[index])
                )
                done = terminated or truncated
                reward_buf[step, index] = reward
                done_buf[step, index] = float(done)
                if done:
                    obs_next, _ = env.reset(
                        seed=config.seed + 100_000 + iteration * config.num_envs + index
                    )
                next_observations[index] = obs_next
            observations_now = next_observations
        with torch.no_grad():
            last_values = policy.value(
                torch.as_tensor(observations_now, dtype=torch.float32)
            ).numpy()
        advantages, returns = _compute_gae(
            reward_buf,
            value_buf,
            done_buf,
            last_values,
            config.gamma,
            config.gae_lambda,
        )
        stats = _ppo_update(
            policy,
            optimizer,
            observations=obs_buf.reshape(-1, obs_buf.shape[-1]),
            actions=action_buf.reshape(-1),
            old_log_probs=log_buf.reshape(-1),
            advantages=advantages.reshape(-1),
            returns=returns.reshape(-1),
            teacher_actions=teacher_buf.reshape(-1),
            config=ppo_config,
            device=torch.device("cpu"),
        )
        completed += batch_size
        record: dict[str, Any] = {
            "iteration": iteration + 1,
            "env_steps": completed,
            "mean_rollout_reward": float(np.mean(reward_buf)),
            **stats,
        }
        if iteration == 0 or (iteration + 1) % eval_every == 0:
            evaluation = _evaluate_with_defensive_probe(
                policy,
                episodes=config.eval_episodes,
                seed=config.seed + completed,
                max_time_s=config.max_time_s,
                observation_mode=config.observation_mode,
                observation_schema=config.observation_schema,
            )
            score = _wvr_score(evaluation)
            record.update(
                {
                    "eval_win": evaluation["win_rate"],
                    "eval_death": evaluation["death_rate"],
                    "eval_hit_rate": evaluation["shot_hit_rate"],
                    "eval_energy": evaluation["mean_energy_advantage_m"],
                    "eval_speed": evaluation["mean_engagement_speed_mps"],
                    "eval_score": score,
                }
            )
            if score > best_score:
                best_score = score
                best_eval = evaluation
                save_wvr_tactics_checkpoint(
                    best_path,
                    policy,
                    {
                        **metadata,
                        "stage": "wvr_best_ppo",
                        "env_steps": completed,
                        "evaluation": evaluation,
                    },
                )
        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if progress_callback is not None:
            progress_callback(record)
    final_eval = _evaluate_with_defensive_probe(
        policy,
        episodes=config.eval_episodes,
        seed=config.seed + 800_000,
        max_time_s=config.max_time_s,
        observation_mode=config.observation_mode,
        observation_schema=config.observation_schema,
    )
    save_wvr_tactics_checkpoint(
        checkpoint_dir / "latest.pt",
        policy,
        {
            **metadata,
            "stage": "wvr_tactics_latest",
            "env_steps": completed,
            "evaluation": final_eval,
        },
    )
    for env in envs:
        env.close()
    summary = {
        "config": asdict(config),
        "bc_loss": bc_loss,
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
