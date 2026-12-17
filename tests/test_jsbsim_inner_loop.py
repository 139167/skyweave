from __future__ import annotations

import numpy as np
import pytest

from skyweave.core.decision import FlightTarget
from skyweave.core.fdm.jsbsim_f16 import JSBSimF16FDM
from skyweave.core.state import AircraftState


def test_jsbsim_f16_inner_loop_banks_and_turns() -> None:
    pytest.importorskip("jsbsim")
    backend = JSBSimF16FDM()
    state = AircraftState(
        entity_id="blue-1",
        team="blue",
        position_ned_m=np.array([0.0, 0.0, -4000.0]),
        velocity_ned_mps=np.array([220.0, 0.0, 0.0]),
        yaw_rad=0.0,
    )
    state = backend.reset(state)
    target = FlightTarget(heading_rad=0.2, altitude_m=4000.0, speed_mps=220.0)
    for _ in range(4):
        state = backend.step(state, target, 0.5)

    # A left/right turn toward 0.2 rad must actually change heading in 2 seconds,
    # not sit at ~14 degrees of bank with near-zero turn rate.
    assert state.yaw_rad > 0.06
    assert state.altitude_m > 3300.0
    assert state.speed_mps > 150.0


def test_jsbsim_backend_preserves_initial_position() -> None:
    pytest.importorskip("jsbsim")
    backend = JSBSimF16FDM()
    state = AircraftState(
        entity_id="red-1",
        team="red",
        position_ned_m=np.array([5500.0, 300.0, -4200.0]),
        velocity_ned_mps=np.array([-225.0, 0.0, 0.0]),
        yaw_rad=np.pi,
    )
    reset_state = backend.reset(state)
    assert reset_state.position_ned_m[0] == pytest.approx(5500.0, abs=5.0)
    assert reset_state.position_ned_m[1] == pytest.approx(300.0, abs=5.0)
    assert reset_state.altitude_m == pytest.approx(4200.0, abs=5.0)

