from itertools import product

import numpy as np
import pytest

from training.revision_v226.bounds import certificate, weight_control


def test_supported_positive_control_and_no_new_information():
    test = weight_control()
    assert test["base"] == pytest.approx([.32, .5])
    assert test["moved"] == pytest.approx([.68, .5])
    assert test["possible_flip"] and test["sign_reversed"]
    assert test["new_payoff_increment"] == 0


def test_equality_respects_canonical_tie_priority_and_costs():
    args = ([[[.5, .75], [.25, .5]]], np.ones((1, 2, 2), bool), [[1, 1]], [[[0, 1], [1, 0]]])
    c = certificate(*args)
    assert c["gap"] == 0 and c["winner"] == 0 and not c["possible_flip"]
    priority = certificate(*args, order=[1, 0])
    assert priority["gap"] == 0 and priority["winner"] == 0
    assert priority["possible_flip"] and priority["adverse_choice"] == 1
    costs = certificate(*args, costs=[[.1, 0]])
    assert costs["gap"] == pytest.approx(-.1) and costs["possible_flip"]


def test_coarse_mass_fixed_and_extrema_reachable_independently_per_seed():
    q = np.array([[[[.1, .2], [.9, .7]]], [[[1., .9], [.3, .4]]]])
    s = np.array([[.5], [.9]])
    g = np.array([[.4], [.7]])
    costs = np.array([[.1], [.05]])
    c = np.array([[[.25, .75]], [[.2, .8]]])
    b = certificate(q, np.ones_like(q, bool), s, np.full_like(q, .5), coarse=c,
                    multiplier=g, costs=costs)
    attainable = []
    for indices in product(range(2), repeat=4):
        outcome = sum(g[m, 0]*s[m, 0]*sum(c[m, 0, k]*q[m, 0, k, indices[2*m+k]]
                                         for k in range(2))-costs[m, 0] for m in range(2))/2
        attainable.append(outcome)
    assert b["low"][0] == pytest.approx(min(attainable))
    assert b["high"][0] == pytest.approx(max(attainable))


def test_empty_positive_mass_cell_is_unsupported_and_absence_is_not_zero():
    q = np.array([[[[.7, .8], [.9, 1]], [[0, .5], [1, 1]]]])
    mask = np.array([[[[True, False], [False, False]], [[True, False], [False, False]]]])
    b = certificate(q, mask, [[1, 1]], mask.astype(float), coarse=[[[.5, .5], [1, 0]]])
    assert b["supported"] == [False, True] and b["score"] == [None, 0.]
    assert b["winner"] is None and not b["possible_flip"]
    assert b["gap"] is None


def test_abstention_is_a_decision_change():
    b = certificate([[[0, .5]]], [[[True, True]]], [[1]], [[[0, 1]]])
    assert b["possible_abstention"] and b["possible_flip"] and b["adverse_choice"] is None


@pytest.mark.parametrize("options", [
    {"multiplier": [[-1]]}, {"costs": [[float("nan")]]}, {"order": [1]},
    {"coarse": [[[.9]]]}, {"multiplier": [[float("inf")]]}
])
def test_invalid_factors_fail_closed(options):
    with pytest.raises(ValueError):
        certificate([[[1]]], [[[True]]], [[1]], [[[1]]], **options)


@pytest.mark.parametrize("weights", [[.5, .5], [.9, 0], [1.01, -.01]])
def test_invalid_or_off_support_mass(weights):
    with pytest.raises(ValueError):
        certificate([[[1, 1]]], [[[True, False]]], [[1]], [[weights]])
