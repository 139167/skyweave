from __future__ import annotations

import json
from dataclasses import replace

from skyweave.core.concepts import TacticalConfig, extract_concepts
from skyweave.core.router import RuleBasedRouter
from skyweave.core.simulation import SCENARIOS, AirCombatWorld
from skyweave.core.skills import SkillLibrary


def concepts_for(name: str):
    scenario = SCENARIOS[name]
    world = AirCombatWorld(scenario)
    world.reset()
    return world.concepts()


def test_router_selects_expected_skill_for_each_scenario() -> None:
    router = RuleBasedRouter(TacticalConfig())
    assert router.route(concepts_for("bvr")).selected_skill == "BVR"
    assert router.route(concepts_for("wvr")).selected_skill == "WVR"
    assert router.route(concepts_for("emergency")).selected_skill == "EMERGENCY"
    assert router.route(concepts_for("defensive")).selected_skill == "DEFENSIVE"


def test_missile_warning_counterfactual_switches_to_defensive() -> None:
    router = RuleBasedRouter(TacticalConfig())
    concepts = concepts_for("bvr")
    assert router.route(concepts).selected_skill == "BVR"

    changed = replace(concepts, missile_inbound=True, rwr_warning=True)
    decision = router.route(changed)
    assert decision.selected_skill == "DEFENSIVE"
    assert "missile_inbound=True" in decision.explanation
    assert "missile_defense_active" in decision.active_constraints


def test_fuel_counterfactual_switches_to_emergency() -> None:
    router = RuleBasedRouter(TacticalConfig(fuel_reserve_fraction=0.15))
    concepts = concepts_for("bvr")
    healthy = replace(concepts, fuel_fraction=0.8)
    low = replace(concepts, fuel_fraction=0.1)

    assert router.route(healthy).selected_skill == "BVR"
    emergency = router.route(low)
    assert emergency.selected_skill == "EMERGENCY"
    assert "fuel_fraction=0.100" in emergency.explanation
    assert "fuel_reserve_active" in emergency.active_constraints


def test_decision_is_fully_auditable_and_json_serializable() -> None:
    scenario = SCENARIOS["wvr"]
    concepts = concepts_for("wvr")
    router = RuleBasedRouter(scenario.tactical)
    routing = router.route(concepts)
    proposal = SkillLibrary().propose(
        routing.selected_skill,
        concepts,
        scenario.own,
        scenario.target,
        scenario.mission,
        scenario.tactical,
    )
    payload = {
        "concepts": concepts.to_dict(),
        "routing": routing.to_dict(),
        "proposal": proposal.to_dict(),
    }
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)

    assert decoded["routing"]["selected_skill"] == "WVR"
    assert len(decoded["routing"]["evaluations"]) >= 5
    assert decoded["routing"]["active_constraints"]
    assert decoded["proposal"]["rationale"]
    assert decoded["proposal"]["referenced_concepts"]

