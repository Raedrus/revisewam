from itertools import product
from math import comb
import json

import numpy as np
import pytest

from training.revision_v21.admission import exact
from training.revision_v226 import role_budget as budget


@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("loss", [.05, .1])
def test_multinomial_against_original_gate(k, loss):
    n = 24
    tail = .05/(6*k)
    lower = [exact(i, n, tail, False) for i in range(n+1)]
    upper = [exact(j, n, tail, True) for j in range(n+1)]
    direct = sum(comb(n, i)*comb(n-i, j)*.25**i*loss**j*(.75-loss)**(n-i-j)
                 for i in range(n+1) for j in range(n-i+1) if lower[i] > upper[j])
    assert budget.gain_probability(n, k, loss=loss) == pytest.approx(direct, abs=1e-12)


def test_budget_preserves_published_case_and_reports_tighter_ceiling():
    report = budget.audit()
    json.dumps(report, allow_nan=False)
    cap = report["capacity"]
    assert (cap["capacity"], cap["occupied"], cap["additional_upper_bound"]) == (648, 83, 565)
    assert cap["nominal"]["maximum_additional"] == 1
    assert cap["geometric"]["additional_upper_bound"] == 495
    assert cap["geometric"]["fully_covered_bins"] == 153
    assert report["power"]["joint_discovery_probability"] is None
    primary, sensitivity = [report["power"][k] for k in ("primary", "sensitivity")]
    marginal = primary["first_marginal_80"]
    assert [marginal[k] for k in ("select_new", "verify_new", "select_protected", "verify_protected",
                                  "parents", "starts")] == [331, 242, 125, 94, 792, 3408]
    assert marginal["joint_gain_only"] == pytest.approx(.64048907)
    assert primary["best_fixed_split"]["joint_gain_only"] == pytest.approx(.18703305)
    for scenario, n80, n85, joint in ((primary, 897, 944, .08264209),
                                      (sensitivity, 536, 557, .66620616)):
        assert scenario["geometric_ceiling"]["joint_gain_only"] == pytest.approx(joint)
        assert scenario["geometric_ceiling"]["parents"] <= 495
        for threshold, minimum in (("0.80", n80), ("0.85", n85)):
            design = scenario["minimum_parents_for_joint_gain"][threshold]
            assert design["parents"] == minimum and design["joint_gain_only"] >= float(threshold)
    assert report["storage"]["D_panels"]["combined"]["starts"] == 352
    assert report["physical_starts"] == 0 and not report["fitting_authorized"]


def _subtract(lo, hi, center):
    """Independent integer box subtraction. Return at most six disjoint pieces."""
    a, b = np.maximum(lo, center-13999), np.minimum(hi, center+13999)
    if (a > b).any():
        yield lo, hi
        return
    lo, hi = lo.copy(), hi.copy()
    for axis in range(3):
        if lo[axis] < a[axis]:
            edge = hi.copy()
            edge[axis] = a[axis]-1
            yield lo.copy(), edge
            lo[axis] = a[axis]
        if hi[axis] > b[axis]:
            edge = lo.copy()
            edge[axis] = b[axis]+1
            yield edge, hi.copy()
            hi[axis] = b[axis]


def _cylinder_union_covers(lo, hi, cylinders):
    """Independent scanline check. Merge closed integer y intervals for each x."""
    relevant = cylinders[(np.maximum(lo-cylinders, cylinders-hi) < [9000, 9000, 10500]).all(1)]
    if not len(relevant):
        return False
    x = np.arange(lo[0], hi[0]+1)
    for z in {lo[2], *(v+10500 for v in relevant[:, 2] if lo[2] < v+10500 <= hi[2])}:
        # Only a cylinder ending can open a gap in the current z slice.
        active = sorted((v[1], v[0]) for v in relevant if abs(z-v[2]) < 10500)
        covered = np.full(len(x), lo[1]-1)
        for cy, cx in active:
            rem = 9000**2-1-(x-cx)**2
            radius = np.sqrt(np.maximum(rem, 0)).astype(int)
            mask = (rem >= 0) & (cy-radius <= covered+1)
            covered[mask] = np.maximum(covered[mask], cy+radius[mask])
        if (covered < hi[1]).any():
            return False
    return True


def test_independent_box_subtraction_and_disk_scanlines():
    rosters = list(budget.source.assignments().values())
    old, new = budget._points(rosters[:11]), budget._points(rosters[11:])
    blocked = boxes = 0
    for start in product(*(range(-m, m+1, 14000) for m in budget.WIDE)):
        lo = np.array(start)
        hi = np.minimum(lo+13999, budget.WIDE)
        pieces = [(lo, hi)]
        for q in new:
            pieces = [p for a, b in pieces for p in _subtract(a, b, q)]
        boxes += not pieces
        blocked += all(_cylinder_union_covers(a, b, old) for a, b in pieces)
    assert (boxes, blocked) == (145, 153)


@pytest.mark.parametrize("x,z,valid", [(8999, 0, False), (9000, 0, True), (0, 10500, True)])
def test_strict_cylinder_edges(x, z, valid):
    pos = np.array([x, 0, z])
    old = np.zeros((1, 3), dtype=int)
    assert bool(list(budget._free_cells(old, old[:0], pos, pos))) == valid
