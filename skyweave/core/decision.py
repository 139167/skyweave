"""Schemas for skills, routing decisions and auditable decision traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .geometry import wrap_angle


@dataclass(frozen=True)
class MissionContext:
    task: str = "intercept"
    cruise_heading_rad: float = 0.0
    cruise_altitude_m: float = 8000.0
    cruise_speed_mps: float = 240.0
    base_heading_rad: float = 0.0


@dataclass(frozen=True)
class FlightTarget:
    """Physically meaningful high-level flight target."""

    heading_rad: float
    altitude_m: float
    speed_mps: float
    flight_path_angle_rad: float | None = None

    def normalized(self) -> "FlightTarget":
        return FlightTarget(
            heading_rad=wrap_angle(self.heading_rad),
            altitude_m=self.altitude_m,
            speed_mps=self.speed_mps,
            flight_path_angle_rad=self.flight_path_angle_rad,
        )


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    preconditions: tuple[str, ...]
    objectives: tuple[str, ...]
    constraints: tuple[str, ...]
    termination: tuple[str, ...]


@dataclass(frozen=True)
class RouterRule:
    rule_id: str
    skill_name: str
    description: str
    priority: int
    referenced_concepts: tuple[str, ...]


@dataclass(frozen=True)
class RuleEvaluation:
    rule_id: str
    skill_name: str
    priority: int
    matched: bool
    confidence: float
    explanation: str
    referenced_concepts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["referenced_concepts"] = list(self.referenced_concepts)
        return data


@dataclass(frozen=True)
class RoutingDecision:
    selected_skill: str
    confidence: float
    explanation: str
    evaluations: tuple[RuleEvaluation, ...]
    active_constraints: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_skill": self.selected_skill,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "active_constraints": list(self.active_constraints),
            "evaluations": [evaluation.to_dict() for evaluation in self.evaluations],
        }


@dataclass(frozen=True)
class SkillProposal:
    skill_name: str
    target: FlightTarget
    fire_gun: bool = False
    launch_missile: bool = False
    deploy_countermeasure: bool = False
    confidence: float = 1.0
    rationale: tuple[str, ...] = field(default_factory=tuple)
    referenced_concepts: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "target": asdict(self.target),
            "fire_gun": self.fire_gun,
            "launch_missile": self.launch_missile,
            "deploy_countermeasure": self.deploy_countermeasure,
            "confidence": self.confidence,
            "rationale": list(self.rationale),
            "referenced_concepts": list(self.referenced_concepts),
        }


@dataclass(frozen=True)
class DecisionTrace:
    time_s: float
    step: int
    entity_id: str
    concepts: dict[str, Any]
    routing: dict[str, Any]
    proposal: dict[str, Any]
    active_constraints: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": self.time_s,
            "step": self.step,
            "entity_id": self.entity_id,
            "concepts": self.concepts,
            "routing": self.routing,
            "proposal": self.proposal,
            "active_constraints": list(self.active_constraints),
        }

