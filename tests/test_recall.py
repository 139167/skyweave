import math

import pytest

from skyweave.core.recall import Sighting, VisualFrame, VisualRecall


def test_order_changes_and_expiry_use_elapsed_time():
    observers = [VisualRecall(0), VisualRecall(2), VisualRecall(2, clear_on_change=True)]

    def sample(time_s, version, heading, bearing):
        frame = VisualFrame(time_s, version, heading, bearing)
        return [observer.observe(frame) for observer in observers]

    assert sample(0, 1, 0, None) == [None] * 3
    seen = Sighting(0.5, -math.pi / 2)
    assert sample(0.5, 1, math.pi, math.pi / 2) == [seen] * 3
    assert sample(1, 1, -0.1, None) == [None, seen, seen]
    assert sample(2.5, 2, 0.1, None) == [None, seen, None]
    assert sample(2.501, 2, 0.1, None) == [None] * 3
    # A fresh measurement even on the cancellation tick replaces old history.
    assert sample(3, 4, 0, 0) == [Sighting(3, 0)] * 3
    for observer in observers:
        observer.reset()
    assert sample(0, 1, 0, None) == [None] * 3


def test_recall_rejects_invalid_input_without_losing_good_sample():
    for window in (math.nan, math.inf, -0.5):
        with pytest.raises(ValueError):
            VisualRecall(window)
    observer = VisualRecall(2)
    first = observer.observe(VisualFrame(1, 1, 0, 0))
    for t, heading, bearing in (
        (1, 0, None), (0, 0, None), (math.inf, 0, 0), (2, math.nan, 0), (2, 0, math.inf)
    ):
        with pytest.raises(ValueError):
            observer.observe(VisualFrame(t, 2, heading, bearing))
    assert observer.observe(VisualFrame(2, 1, 0, None)) == first
