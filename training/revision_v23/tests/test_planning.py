"""Checks on prospective sample arithmetic and unchanged role boundaries."""

import math
from itertools import product

import numpy as np
import pytest

from training.revision_v23 import budget
from training.revision_v21.admission import exact


@pytest.mark.parametrize("k", [1, 5])
def test_joint_exact_gain_independent_small_count(k):
    n = 18
    g, l, tail = 0.3, 0.1, 0.05 / (6 * k)
    expected = sum(
        math.comb(n, x) * math.comb(n - x, y) * g**x * l**y * (1 - g - l) ** (n - x - y)
        for x, y in product(range(n + 1), repeat=2)
        if x + y <= n and exact(x, n, tail, False) > exact(y, n, tail, True)
    )
    assert expected > 0
    assert budget.gain_probability(n, k, g, l) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("k", [1, 5])
def test_protection_minimum_and_monotonicity(k):
    n = budget.protected_minimum(k)
    assert budget.retained(n - 1, k, 0) == 0
    assert budget.retained(n, k, 0) == 1
    assert budget.retained(n, k, 0.01) == pytest.approx(0.99**n)
    assert budget.retained(n + 125, k, 0.05) < budget.retained(n + 125, k, 0.01)


def test_allocation_with_unequal_lengths_agrees_with_enumeration():
    a = np.array([0.0, 0.32, 0.25, 0.6])
    b = np.array([0.0, 0.6, 0.5])
    curve, split = budget.best(a, b)
    for n, p in enumerate(curve):
        i, j = split(n)
        assert i + j == n and a[i] * b[j] == p
        assert p == max(a[x] * b[y] for x, y in product(range(4), range(3)) if x + y == n)


def test_lattice_is_prospective():
    doc = budget.witness()
    assert doc["lattice"] == 17 * 17 * 9
    assert doc["in_view"] <= doc["spaced"] <= doc["outer_ring"] < doc["lattice"]
    assert "points" not in doc and "jitter" not in doc
    assert doc["minimum_separation"] >= budget.r.budget.DIST
    assert set(doc["projections"]) == {"workspace", "wrist"}
