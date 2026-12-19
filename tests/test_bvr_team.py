from __future__ import annotations

import math

import numpy as np

from skyweave.core.bvr_duel import (
    DUEL_OBSERVATION_NAMES,
    OPTION_NAMES,
    OPTION_PRESS_DRY,
)
from skyweave.core.bvr_team import TeamBVREnv
from skyweave.core.missiles import MissileState


def test_team_env_builds_shared_eight_aircraft_world() -> None:
    env = TeamBVREnv(
        seed=3,
        n_per_side=4,
        max_time_s=30.0,
        safety_supervisor=True,
    )
    observation, info = env.reset(seed=3)
    assert observation.shape == (8, len(DUEL_OBSERVATION_NAMES))
    assert np.isfinite(observation).all()
    assert len(env.agents) == 8
    assert all(agent.missiles == 2 for agent in env.agents)
    assert sorted(env.targets[:4]) == [4, 5, 6, 7]
    assert sorted(env.targets[4:]) == [0, 1, 2, 3]
    assert info["team_sizes"] == [4, 4]


def test_team_rwr_separates_scan_lock_and_launch_warning() -> None:
    env = TeamBVREnv(seed=4, n_per_side=4, max_time_s=30.0)
    env.reset(seed=4)
    assert any(rwr.emitter_warning for rwr in env.rwr[:4])
    assert any(rwr.lock_warning for rwr in env.rwr[:4])
    assert not any(rwr.launch_warning for rwr in env.rwr[:4])

    state = env.rwr[0]
    state.emitter_warning = True
    state.lock_warning = True
    state.launch_warning = True
    state.launch_age_s = 0.0
    metrics = env._track_metrics(0)
    assert env._safety_option(0, OPTION_PRESS_DRY, metrics) == OPTION_PRESS_DRY
    state.launch_age_s = 1.0
    assert env._safety_option(0, OPTION_PRESS_DRY, metrics) != OPTION_PRESS_DRY

    state.lock_warning = False
    state.launch_warning = False
    state.launch_age_s = math.inf
    assert env._safety_option(0, OPTION_PRESS_DRY, metrics) == OPTION_PRESS_DRY


def test_team_fpole_only_supports_when_own_missile_has_head_start() -> None:
    env = TeamBVREnv(seed=8, n_per_side=4, max_time_s=30.0)
    env.reset(seed=8)
    state = env.rwr[0]
    state.launch_warning = True
    state.launch_age_s = 2.0
    env.tracks[0].lock = True
    metrics = env._track_metrics(0)
    own_missile = MissileState(
        missile_id=50,
        owner_index=0,
        target_index=4,
        position_ned_m=np.zeros(3),
        velocity_ned_mps=np.array([800.0, 0.0, 0.0]),
        age_s=0.5,
    )
    env.missiles = [own_missile]
    env.missile_guidance[50] = (True, False, True)
    # Own round is newer than the incoming round: defend, do not keep
    # cranking merely to preserve illumination.
    defended = env._safety_option(0, OPTION_PRESS_DRY, metrics)
    assert OPTION_NAMES[defended].startswith("NOTCH")

    own_missile.age_s = 3.5
    supported = env._safety_option(0, OPTION_PRESS_DRY, metrics)
    assert OPTION_NAMES[supported].startswith("CRANK_SUPPORT")
