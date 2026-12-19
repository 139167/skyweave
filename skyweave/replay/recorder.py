"""Record real simulation rollouts into an interpolatable replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..core.concepts import TacticalConfig
from ..core.gym_env import AirCombatEnv
from ..core.router import RuleBasedRouter
from ..core.simulation import Scenario
from ..core.skills import SkillLibrary
from ..core.state import AircraftState


@dataclass
class ReplaySegment:
    start_time_s: float
    end_time_s: float
    start_own: AircraftState
    end_own: AircraftState
    start_target: AircraftState
    end_target: AircraftState
    action: np.ndarray
    flight_target: dict[str, float]
    decision: dict[str, Any] | None
    reward: float
    reward_terms: dict[str, float]
    gun_event: dict[str, Any] | None
    end_concepts: dict[str, Any]
    end_termination_reason: str | None


@dataclass
class ReplayEpisode:
    title: str
    policy_name: str
    scenario_name: str
    backend: str
    tactical_config: TacticalConfig
    segments: list[ReplaySegment]
    total_reward: float
    termination_reason: str | None
    final_concepts: dict[str, Any]


def rule_decision(env: AirCombatEnv) -> dict[str, Any]:
    """Return the auditable router/skill decision for the current world state."""
    concepts = env.world.concepts()
    router = RuleBasedRouter(env.scenario.tactical)
    routing = router.route(concepts)
    proposal = SkillLibrary().propose(
        routing.selected_skill,
        concepts,
        env.world.own,
        env.world.target,
        env.scenario.mission,
        env.scenario.tactical,
    )
    return {
        "selected_skill": routing.selected_skill,
        "confidence": routing.confidence,
        "explanation": routing.explanation,
        "rationale": list(proposal.rationale),
        "active_constraints": list(routing.active_constraints),
        "fire_gun": proposal.fire_gun,
        "launch_missile": proposal.launch_missile,
        "deploy_countermeasure": proposal.deploy_countermeasure,
    }


def record_episode(
    *,
    scenario: Scenario,
    policy_name: str,
    action_fn: Callable[[AirCombatEnv, np.ndarray], np.ndarray],
    backend: str = "kinematic",
    randomize: bool = False,
    seed: int = 10_000,
    max_steps: int = 160,
    observation_mode: str = "privileged",
    decision_fn: Callable[[AirCombatEnv], dict[str, Any]] | None = None,
    title: str = "Skyweave Simulation Replay",
) -> ReplayEpisode:
    """Run one episode while recording every physical and decision transition."""
    env = AirCombatEnv(
        scenario,
        backend=backend,
        randomize=randomize,
        observation_mode=observation_mode,
    )
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    segments: list[ReplaySegment] = []
    total_reward = 0.0
    termination_reason: str | None = None
    final_concepts = env.world.concepts().to_dict()

    for _ in range(max_steps):
        decision = decision_fn(env) if decision_fn is not None else None
        start_time = env.world.time_s
        start_own = env.world.own.copy()
        start_target = env.world.target.copy()
        action = np.asarray(action_fn(env, observation), dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        end_concepts = info["concepts"]
        termination_reason = info.get("termination_reason")
        segments.append(
            ReplaySegment(
                start_time_s=start_time,
                end_time_s=env.world.time_s,
                start_own=start_own,
                end_own=env.world.own.copy(),
                start_target=start_target,
                end_target=env.world.target.copy(),
                action=action,
                flight_target=dict(info["action_target"]),
                decision=decision,
                reward=float(reward),
                reward_terms=dict(info["reward_terms"]),
                gun_event=(
                    dict(info["gun_event"]) if info.get("gun_event") else None
                ),
                end_concepts=dict(end_concepts),
                end_termination_reason=termination_reason,
            )
        )
        final_concepts = dict(end_concepts)
        if terminated or truncated:
            break

    scenario_name = env.scenario.name
    backend_name = env.world.own_fidelity
    tactical_config = env.scenario.tactical
    env.close()
    if not segments:
        raise RuntimeError("No replay segments were recorded.")
    return ReplayEpisode(
        title=title,
        policy_name=policy_name,
        scenario_name=scenario_name,
        backend=backend_name,
        tactical_config=tactical_config,
        segments=segments,
        total_reward=total_reward,
        termination_reason=termination_reason,
        final_concepts=final_concepts,
    )

