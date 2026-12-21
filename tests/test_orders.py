"""Single-issuer flight orders must be causal and isolated across flights."""

import math

import numpy as np
import pytest

from skyweave.core.decision import FlightTarget
from skyweave.core.orders import FlightOrder, FlightOrders
from skyweave.core.state import AircraftState


FIRST = FlightTarget(0.4, 4300.0, 215.0)
NEXT = FlightTarget(-0.2, 4000.0, 230.0)


@pytest.fixture
def own():
    return AircraftState("test", "solo", np.array([0., 0., -4000.]), np.array([220., 0., 0.]))


def test_no_early_delivery_and_no_cross_flight_state(own):
    stream = FlightOrders()
    stream.submit(FlightOrder(1, 0.0, 0.51, FIRST))
    stream.submit(FlightOrder(2, 1.1, 3.0, NEXT))
    initial = stream.advance(0.0, own)
    assert initial.version == 0 and initial.holding and initial.receipts == ()
    own.yaw_rad = 0.2
    assert stream.advance(0.5, own).target == initial.target
    accepted = stream.advance(1.0, own)
    assert (accepted.version, accepted.target, accepted.applied_s) == (1, FIRST, 1.0)
    assert not accepted.holding and len(accepted.receipts) == 1
    stream.reset()
    assert stream.advance(0.0, own).target.heading_rad == 0.2
    stream.submit(FlightOrder(1, 0.1, 0.5, NEXT))
    assert stream.advance(0.5, own).target == NEXT
    assert stream.advance(3.0, own).receipts == ()


def test_cancellation_freezes_hold_and_prevents_resurrection(own):
    stream = FlightOrders()
    stream.submit(FlightOrder(1, 0, 0, FIRST))
    assert stream.advance(0, own).target == FIRST
    stream.submit(FlightOrder(3, 0.4, 0.5, None))
    stream.submit(FlightOrder(2, 0.2, 0.75, NEXT))
    stream.submit(FlightOrder(3, 0.4, 1, None))
    own.yaw_rad = 0.1
    cancelled = stream.advance(0.5, own)
    assert cancelled.holding and cancelled.version == 3
    assert cancelled.receipts[0].outcome == "cancelled"
    assert cancelled.target == FlightTarget(0.1, 4000, 220)
    own.yaw_rad = 0.5
    result = stream.advance(1, own)
    assert result.target == cancelled.target and result.applied_s == 0.5
    assert [r.outcome for r in result.receipts] == ["stale", "duplicate"]
    stream.submit(FlightOrder(4, 1.1, 1.5, NEXT))
    assert stream.advance(1.5, own).target == NEXT


def test_same_tick_newest_version_wins_independent_of_submission_order(own):
    deliveries = [
        FlightOrder(2, 0.1, 0.25, NEXT),
        FlightOrder(1, 0, 0.5, FIRST),
        FlightOrder(2, 0.1, 0.5, NEXT),
    ]
    results = []
    for orders in (deliveries, reversed(deliveries)):
        stream = FlightOrders()
        for order in orders:
            stream.submit(order)
        results.append(stream.advance(0.5, own))
    assert results[0] == results[1]
    assert results[0].target == NEXT
    assert [r.outcome for r in results[0].receipts] == ["applied", "superseded", "duplicate"]


def test_invalid_orders_and_clock_regression(own):
    for args in [(1, 1, 0), (1, -1, 0), (1, 0, math.inf), (0, 0, 0), (1.5, 0, 0)]:
        with pytest.raises(ValueError):
            FlightOrder(*args, None)
    with pytest.raises(ValueError):
        FlightOrder(1, 0, 0, FlightTarget(math.nan, 1, 2))
    stream = FlightOrders()
    stream.submit(FlightOrder(1, 0, 0, FIRST))
    with pytest.raises(ValueError, match="Conflicting"):
        stream.submit(FlightOrder(1, 0, 1, None))
    stream.advance(1, own)
    with pytest.raises(ValueError, match="processed"):
        stream.submit(FlightOrder(2, 0, 1, None))
    for t in (1, 0.5, math.nan, math.inf):
        with pytest.raises(ValueError):
            stream.advance(t, own)
