from __future__ import annotations

import numpy as np

from skyweave.core.missiles import MissileConfig, MissileModel, MissileState
from skyweave.core.state import AircraftState


class _FixedProbability:
    def __init__(self, value: float) -> None:
        self.value = value

    def random(self) -> float:
        return self.value


def _aircraft(
    position: list[float],
    velocity: list[float],
    *,
    entity_id: str = "x",
    team: str = "blue",
) -> AircraftState:
    velocity_array = np.asarray(velocity, dtype=float)
    speed = float(np.linalg.norm(velocity_array))
    return AircraftState(
        entity_id=entity_id,
        team=team,
        position_ned_m=np.asarray(position, dtype=float),
        velocity_ned_mps=velocity_array,
        yaw_rad=float(np.arctan2(velocity_array[1], velocity_array[0])),
        pitch_rad=float(np.arcsin(-velocity_array[2] / max(speed, 1e-6))),
    )


def test_head_on_missile_hits_inside_generic_envelope() -> None:
    shooter = _aircraft([0.0, 0.0, -6000.0], [250.0, 0.0, 0.0])
    target = _aircraft([40_000.0, 0.0, -6000.0], [-250.0, 0.0, 0.0])
    model = MissileModel()
    missile = model.launch(
        missile_id=1,
        owner_index=0,
        target_index=1,
        shooter=shooter,
    )
    rng = np.random.default_rng(0)
    min_miss = float("inf")
    for _ in range(700):
        outcome = model.step(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=True,
            dt=0.1,
            rng=rng,
        )
        min_miss = min(min_miss, outcome.miss_distance_m)
        if outcome.hit:
            break
    assert outcome.hit
    assert not missile.alive
    assert min_miss <= model.config.hit_radius_m
    assert 25.0 < missile.age_s < 60.0


def test_missile_guides_in_three_dimensions() -> None:
    shooter = _aircraft([0.0, 0.0, -6000.0], [260.0, 0.0, 0.0])
    target = _aircraft(
        [30_000.0, 1600.0, -6900.0],
        [-210.0, 95.0, 0.0],
    )
    model = MissileModel()
    missile = model.launch(
        missile_id=7,
        owner_index=0,
        target_index=1,
        shooter=shooter,
    )
    rng = np.random.default_rng(3)
    for _ in range(700):
        outcome = model.step(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=True,
            dt=0.1,
            rng=rng,
        )
        if outcome.hit:
            break
    assert outcome.hit
    # The missile must have changed both horizontal and vertical velocity.
    assert abs(float(missile.velocity_ned_mps[1])) > 1.0
    assert abs(float(missile.velocity_ned_mps[2])) > 1.0


def test_missile_stays_ballistic_outside_datalink_and_seeker_envelope() -> None:
    shooter = _aircraft([0.0, 0.0, -6000.0], [260.0, 0.0, 0.0])
    target = _aircraft([60_000.0, 40_000.0, -6000.0], [-250.0, 0.0, 0.0])
    model = MissileModel()
    missile = model.launch(
        missile_id=2,
        owner_index=0,
        target_index=1,
        shooter=shooter,
    )
    status = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=False,
    )
    assert not status.guided
    rng = np.random.default_rng(1)
    min_miss = float("inf")
    for _ in range(950):
        outcome = model.step(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=False,
            dt=0.1,
            rng=rng,
        )
        min_miss = min(min_miss, outcome.miss_distance_m)
        if outcome.expired:
            break
        assert not outcome.hit
    assert outcome.expired
    assert 38_000.0 < min_miss < 42_000.0
    assert abs(float(missile.velocity_ned_mps[1])) < 1e-6


def test_semi_active_missile_never_acquires_without_illumination() -> None:
    shooter = _aircraft([0.0, 0.0, -6000.0], [260.0, 0.0, 0.0])
    target = _aircraft([60_000.0, 800.0, -6000.0], [-250.0, 0.0, 0.0])
    model = MissileModel()
    missile = model.launch(
        missile_id=8,
        owner_index=0,
        target_index=1,
        shooter=shooter,
    )
    initial = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=False,
    )
    assert not initial.guided
    rng = np.random.default_rng(1)
    for _ in range(800):
        outcome = model.step(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=False,
            dt=0.1,
            rng=rng,
        )
        assert not outcome.guided
        assert not outcome.seeker_locked
        if outcome.expired:
            break
    assert outcome.expired
    assert not outcome.hit
    assert not outcome.datalink_locked


def test_semi_active_guidance_requires_continuous_radar_illumination() -> None:
    model = MissileModel()
    missile = MissileState(
        missile_id=3,
        owner_index=0,
        target_index=1,
        position_ned_m=np.array([0.0, 0.0, -6000.0]),
        velocity_ned_mps=np.array([900.0, 0.0, 0.0]),
        age_s=10.0,
    )
    shooter = _aircraft([0.0, 0.0, -6000.0], [250.0, 0.0, 0.0])
    target = _aircraft([12_000.0, 0.0, -6000.0], [0.0, 250.0, 0.0])

    first = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=True,
        dt=0.5,
        update_timers=True,
    )
    assert first.target_beaming
    assert first.datalink_locked
    assert first.guided
    assert not first.seeker_locked
    for _ in range(3):
        status = model.guidance_status(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=True,
            dt=0.5,
            update_timers=True,
        )
    assert status.target_beaming
    assert not status.seeker_locked
    assert status.datalink_locked
    assert status.guided

    without_radar = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=False,
    )
    assert not without_radar.seeker_locked
    assert not without_radar.datalink_locked
    assert not without_radar.guided
    # Continuous illumination is mandatory: after support is lost the round
    # stays ballistic even if radar lock returns later.
    restored = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=True,
    )
    assert missile.radar_support_lost
    assert not restored.datalink_locked
    assert not restored.guided


def test_chaff_can_decoy_guided_missile_for_limited_duration() -> None:
    model = MissileModel()
    missile = MissileState(
        missile_id=4,
        owner_index=0,
        target_index=1,
        position_ned_m=np.array([0.0, 0.0, -6000.0]),
        velocity_ned_mps=np.array([800.0, 0.0, 0.0]),
        age_s=15.0,
    )
    shooter = _aircraft([0.0, 0.0, -6000.0], [250.0, 0.0, 0.0])
    target = _aircraft([10_000.0, 0.0, -6000.0], [0.0, 250.0, 0.0])

    outcome = model.step(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=True,
        dt=0.1,
        rng=_FixedProbability(0.0),  # type: ignore[arg-type]
        deploy_countermeasure=True,
    )
    assert outcome.deceived
    assert not outcome.guided
    assert missile.last_decoyed
    assert missile.decoy_timer_s > 0.0

    held = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=True,
    )
    assert not held.guided

    # The decoy is temporary rather than a permanent immunity flag.
    missile.decoy_timer_s = 0.0
    recovered = model.guidance_status(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=True,
    )
    assert recovered.guided


def test_chaff_attempt_can_fail() -> None:
    model = MissileModel()
    missile = MissileState(
        missile_id=5,
        owner_index=0,
        target_index=1,
        position_ned_m=np.array([0.0, 0.0, -6000.0]),
        velocity_ned_mps=np.array([800.0, 0.0, 0.0]),
        age_s=15.0,
    )
    shooter = _aircraft([0.0, 0.0, -6000.0], [250.0, 0.0, 0.0])
    target = _aircraft([10_000.0, 0.0, -6000.0], [250.0, 0.0, 0.0])
    outcome = model.step(
        missile,
        shooter=shooter,
        target=target,
        shooter_has_radar_lock=True,
        dt=0.1,
        rng=_FixedProbability(0.99),  # type: ignore[arg-type]
        deploy_countermeasure=True,
    )
    assert not outcome.deceived
    assert outcome.guided
    assert missile.decoy_timer_s == 0.0


def test_missile_expires_and_respects_configured_lifetime() -> None:
    config = MissileConfig(
        boost_duration_s=0.0,
        sustain_duration_s=0.0,
        drag_coefficient=0.0,
        lifetime_s=0.5,
    )
    model = MissileModel(config)
    shooter = _aircraft([0.0, 0.0, -6000.0], [300.0, 0.0, 0.0])
    target = _aircraft([50_000.0, 5000.0, -6000.0], [-200.0, 0.0, 0.0])
    missile = model.launch(
        missile_id=6,
        owner_index=0,
        target_index=1,
        shooter=shooter,
    )
    outcome = None
    for _ in range(10):
        outcome = model.step(
            missile,
            shooter=shooter,
            target=target,
            shooter_has_radar_lock=False,
            dt=0.1,
            rng=np.random.default_rng(0),
        )
        if outcome.expired:
            break
    assert outcome is not None and outcome.expired
    assert not missile.alive
    assert missile.age_s >= config.lifetime_s
    # No thrust and no drag: speed stays at launch speed plus the ejection kick.
    assert np.isclose(missile.speed_mps, 325.0)
