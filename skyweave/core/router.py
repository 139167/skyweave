"""Auditable rule-based router used as the baseline and safety fallback."""

from __future__ import annotations

from .concepts import TacticalConfig, TacticalConcepts
from .decision import RouterRule, RoutingDecision, RuleEvaluation


class RuleBasedRouter:
    """Select a skill using explicit, ordered and inspectable rules."""

    def __init__(self, config: TacticalConfig | None = None) -> None:
        self.config = config or TacticalConfig()
        self.rules: tuple[RouterRule, ...] = (
            RouterRule(
                rule_id="emergency_fuel",
                skill_name="EMERGENCY",
                description="Abort when fuel falls to the reserve threshold.",
                priority=100,
                referenced_concepts=("fuel_fraction", "fuel_reserve_fraction"),
            ),
            RouterRule(
                rule_id="emergency_status",
                skill_name="EMERGENCY",
                description="Abort when mission status is emergency.",
                priority=95,
                referenced_concepts=("mission_status",),
            ),
            RouterRule(
                rule_id="missile_defense",
                skill_name="DEFENSIVE",
                description="Defend when a missile inbound warning is active.",
                priority=90,
                referenced_concepts=("missile_inbound", "rwr_warning"),
            ),
            RouterRule(
                rule_id="wvr_merge",
                skill_name="WVR",
                description="Enter WVR when a detected target is inside visual range.",
                priority=80,
                referenced_concepts=("target_detected", "range_km", "visual_range_km"),
            ),
            RouterRule(
                rule_id="bvr_engage",
                skill_name="BVR",
                description="Engage in BVR when a radar target is outside visual range.",
                priority=60,
                referenced_concepts=("target_detected", "range_km", "radar_range_km"),
            ),
            RouterRule(
                rule_id="cruise",
                skill_name="CRUISE",
                description="Fallback to cruise when no engagement condition is active.",
                priority=10,
                referenced_concepts=("target_detected", "mission_status"),
            ),
        )

    def route(self, concepts: TacticalConcepts) -> RoutingDecision:
        evaluations = tuple(self._evaluate(rule, concepts) for rule in self.rules)
        matched = [evaluation for evaluation in evaluations if evaluation.matched]
        chosen = max(matched, key=lambda item: item.priority)
        active_constraints = self._active_constraints(concepts)
        return RoutingDecision(
            selected_skill=chosen.skill_name,
            confidence=chosen.confidence,
            explanation=chosen.explanation,
            evaluations=evaluations,
            active_constraints=active_constraints,
        )

    def _evaluate(self, rule: RouterRule, concepts: TacticalConcepts) -> RuleEvaluation:
        cfg = self.config
        matched = False
        confidence = 0.0
        explanation = "Condition not met."

        if rule.rule_id == "emergency_fuel":
            matched = concepts.fuel_fraction <= cfg.fuel_reserve_fraction
            if matched:
                confidence = 0.98
                explanation = (
                    f"fuel_fraction={concepts.fuel_fraction:.3f} <= "
                    f"fuel_reserve_fraction={cfg.fuel_reserve_fraction:.3f}"
                )
        elif rule.rule_id == "emergency_status":
            matched = concepts.mission_status == "emergency"
            if matched:
                confidence = 0.99
                explanation = "mission_status=emergency"
        elif rule.rule_id == "missile_defense":
            matched = concepts.missile_inbound
            if matched:
                confidence = 0.97
                explanation = "missile_inbound=True"
        elif rule.rule_id == "wvr_merge":
            matched = bool(concepts.target_detected and concepts.range_km <= cfg.visual_range_km)
            if matched:
                margin = max(0.0, 1.0 - concepts.range_km / max(cfg.visual_range_km, 1e-6))
                confidence = 0.85 + 0.12 * margin
                explanation = (
                    f"target_detected=True and range_km={concepts.range_km:.2f} <= "
                    f"visual_range_km={cfg.visual_range_km:.2f}"
                )
        elif rule.rule_id == "bvr_engage":
            matched = bool(concepts.target_detected and concepts.range_km <= cfg.radar_range_km)
            if matched:
                margin = max(0.0, 1.0 - concepts.range_km / max(cfg.radar_range_km, 1e-6))
                confidence = 0.78 + 0.15 * margin
                explanation = (
                    f"target_detected=True and range_km={concepts.range_km:.2f} <= "
                    f"radar_range_km={cfg.radar_range_km:.2f}"
                )
        elif rule.rule_id == "cruise":
            matched = True
            confidence = 0.7
            explanation = "No higher-priority rule matched; maintain cruise."

        return RuleEvaluation(
            rule_id=rule.rule_id,
            skill_name=rule.skill_name,
            priority=rule.priority,
            matched=matched,
            confidence=confidence,
            explanation=explanation,
            referenced_concepts=rule.referenced_concepts,
        )

    def _active_constraints(self, concepts: TacticalConcepts) -> tuple[str, ...]:
        constraints = ["flight_envelope", "min_altitude", "fuel_reserve"]
        if concepts.altitude_m < self.config.min_safe_altitude_m + 500.0:
            constraints.append("terrain_proximity")
        if concepts.fuel_fraction <= self.config.fuel_reserve_fraction:
            constraints.append("fuel_reserve_active")
        if concepts.missile_inbound:
            constraints.append("missile_defense_active")
        return tuple(constraints)

