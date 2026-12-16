import numpy as np
import pytest
from training.revision_v226.stability import cross, value


def test_only_pickup_or_only_fixture_and_interaction():
    a = np.array([0.7, 0.1])
    b = np.array([0.1, 0.5])
    p = cross(a, a, b, b)
    q = cross(a, b, a, b)
    assert (p["pickup_changed"], p["response_changed"], p["response_max_abs"]) == (2, 0, 0.0)
    assert (q["pickup_changed"], q["response_changed"], q["pickup_max_abs"]) == (0, 2, 0.0)
    both = cross(a, b, b, a)
    assert both["both_changed"] == 0 and both["response_changed"] == both["pickup_changed"] == 2


def test_conservation_and_unknown_seat():
    hand = [[dict(distribution=[0.75, 0.25], transport=0.5)]]
    assert value(hand, [[[0.6, 0.4], [0.4, 0.5]]]) == pytest.approx([0.115])
    with pytest.raises(ValueError):
        value(hand, [[[0.6, 0.4, 1.0], [0.4, 0.5, 1.0]]])
