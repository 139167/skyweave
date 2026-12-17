from __future__ import annotations

import numpy as np

from skyweave.core.concepts import TacticalConfig, extract_concepts
from skyweave.core.geometry import forward_vector
from skyweave.core.simulation import SCENARIOS
from skyweave.core.state import AircraftState


def make_state(
    *,
    north_m: float,
    east_m: float,
    altitude_m: float,
    speed_mps: float,
    heading_rad: float,
    entity_id: str = "x",
    team: str = "blue",
) -> AircraftState:
    return AircraftState(
        entity_id=entity_id,
        team=team,
        position_ned_m=np.array([north_m, east_m, -altitude_m], dtype=float),
        velocity_ned_mps=forward_vector(0.0, 0.0, heading_rad) * speed_mps,
        yaw_rad=heading_rad,
    )


def test_head_on_geometry_and_closure() -> None:
    own = make_state(
        north_m=0.0,
        east_m=0.0,
        altitude_m=8000.0,
        speed_mps=250.0,
        heading_rad=0.0,
    )
    target = make_state(
        north_m=60000.0,
        east_m=0.0,
        altitude_m=8000.0,
        speed_mps=240.0,
        heading_rad=np.pi,
        team="red",
    )
    concepts = extract_concepts(own, target, TacticalConfig())
    assert np.isclose(concepts.range_km, 60.0)
    assert np.isclose(concepts.angle_off_deg, 0.0, atol=1e-6)
    assert np.isclose(concepts.target_aspect_deg, 0.0, atol=1e-6)
    assert np.isclose(concepts.closure_mps, 490.0, atol=1e-6)
    assert concepts.target_detected
    assert not concepts.visual_contact
    assert concepts.within_bvr_envelope


def test_energy_advantage_uses_height_and_speed() -> None:
    own = make_state(
        north_m=0.0,
        east_m=0.0,
        altitude_m=5000.0,
        speed_mps=250.0,
        heading_rad=0.0,
    )
    target = make_state(
        north_m=5000.0,
        east_m=0.0,
        altitude_m=5000.0,
        speed_mps=200.0,
        heading_rad=np.pi,
        team="red",
    )
    concepts = extract_concepts(own, target, TacticalConfig())
    expected = (250.0**2 - 200.0**2) / (2.0 * 9.80665)
    assert np.isclose(concepts.energy_advantage_m, expected, atol=1e-6)
    assert concepts.energy_advantage_m > 0.0


def test_wvr_scenario_is_inside_visual_range() -> None:
    scenario = SCENARIOS["wvr"]
    concepts = extract_concepts(
        scenario.own,
        scenario.target,
        scenario.tactical,
    )
    assert concepts.visual_contact
    assert concepts.range_km < scenario.tactical.visual_range_km

