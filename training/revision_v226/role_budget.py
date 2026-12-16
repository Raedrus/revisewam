"""Assignment-only packing bounds and exact, illustrative C1 gate power. No sampler."""

import json
import math
from collections import Counter

import numpy as np
from scipy.special import betaincinv
from scipy.stats import binom

from training.revision_v21.admission import exact
from training.revision_v22.contracts import ROOT, check
from . import provenance as source

SCALE, DIST = 10_000, 14_000
WIDE = np.array([50000, 60000, 59000])
NOMINAL = np.array([20000, 30000, 40000])
BYTES_PER_START = 5_319_000_064 // 32
RESERVE = 15_000_000_000


def _points(groups):
    jitter = {tuple(r["jitter"]) for rows in groups for r in rows}
    values = np.array(sorted(jitter))
    ticks = np.rint(values*SCALE).astype(np.int64)
    check(ticks.shape == (len(jitter), 3) and np.array_equal(ticks/SCALE, values), "Off-grid roster")
    return ticks


def _uncovered(lo, hi, centers):
    """Decide non-emptiness exactly by bisecting boxes straddling open disk edges."""
    if len(centers) == 0:
        return True
    nearest = np.maximum(np.maximum(lo-centers, centers-hi), 0)
    centers = centers[(nearest**2).sum(1) < 9000**2]
    if not len(centers):
        return True
    farthest = np.maximum(abs(lo-centers), abs(hi-centers))
    if ((farthest**2).sum(1) < 9000**2).any():
        return False
    axis = int((hi-lo).argmax())
    middle = (lo[axis]+hi[axis])//2
    left, right = hi.copy(), lo.copy()
    left[axis], right[axis] = middle, middle+1
    return _uncovered(lo, left, centers) or _uncovered(right, hi, centers)


def _free_cells(early, later, lower, upper):
    """Partition at each integer exclusion boundary. No candidate positions are returned."""
    def edges(v, axis, radius):
        low, high = lower[axis], upper[axis]+1
        return np.unique(np.r_[low, high, v-radius+1, v+radius].clip(low, high))

    x, y, z = [edges(v, i, DIST) for i, v in enumerate(later.T)]
    z = np.union1d(z, edges(early[:, 2], 2, 10500))
    lo = np.stack(np.meshgrid(x[:-1], y[:-1]), -1).reshape(-1, 2)
    hi = np.stack(np.meshgrid(x[1:]-1, y[1:]-1), -1).reshape(-1, 2)
    for start, end in zip(z[:-1], z[1:], strict=True):
        current = later[abs(later[:, 2]-start) < DIST, :2]
        allowed = (np.max(abs(lo[:, None]-current[None]), 2) >= DIST).all(1)
        centers = early[abs(early[:, 2]-start) < 10500, :2]
        for a, b in zip(lo[allowed], hi[allowed], strict=True):
            if _uncovered(a, b, centers):
                yield np.r_[a, start], np.r_[b, end-1]


def nominal(early, later):
    spans = list(_free_cells(early, later, -NOMINAL, NOMINAL))
    if not spans:
        return dict(nonempty_cells=0, maximum_additional=0)
    lower, upper = map(np.array, zip(*spans, strict=True))
    extent = upper.max(0)-lower.min(0)
    check(max(extent) < DIST, "Nominal domain requires a new packing bound")
    return dict(nonempty_cells=len(spans), extent_ticks=extent.tolist(), maximum_additional=1)


def geometric_bound(early, later):
    """Exclude entire bins covered by unions of old cylinders and recent boxes.

    Every bin is a clique of mutually incompatible integer positions. Surviving
    bins need not be jointly occupiable. Never return witnesses or assignments.
    """
    axes = [np.arange(-lim, lim+1, DIST) for lim in WIDE]
    starts = np.stack(np.meshgrid(*axes), -1).reshape(-1, 3)
    blocked = single = 0
    for lo in starts:
        hi = np.minimum(lo + DIST-1, WIDE)
        near = later[(np.maximum(lo-later, later-hi) < DIST).all(1)]
        if (np.maximum(abs(lo-near), abs(hi-near)) < DIST).all(1).any():
            single += 1
            blocked += 1
            continue
        old = early[(np.maximum(lo-early, early-hi) < [9000, 9000, 10500]).all(1)]
        if next(_free_cells(old, near, lo, hi), None) is None:
            blocked += 1
    return dict(single_box_exclusions=single, fully_covered_bins=blocked,
                additional_upper_bound=len(starts)-blocked, jointly_attainable="UNKNOWN")


def capacity(rows):
    cohorts = list(rows.values())
    early, later = _points(cohorts[:11]), _points(cohorts[11:])
    check(len(early) == 46 and len(later) == 83 and (abs(later) <= WIDE).all(), "Census drift")
    counts = 1 + (2*WIDE)//DIST
    # Any two points in one bin differ by < DIST on all coordinates.
    used = np.unique((later+WIDE)//DIST, axis=0)
    count = int(counts.prod())
    return dict(through="v225-continuous", assignment_root=source.ROSTERS_SHA,
                cohorts=len(rows), early_cylinders=len(early), later_boxes=len(later),
                nominal=nominal(early, later), geometric=geometric_bound(early, later),
                wide_axis_ticks=(2*WIDE+1).tolist(),
                bins=counts.tolist(), capacity=count, occupied=len(used),
                additional_upper_bound=count-len(used), independence_established=False,
                scope="Upper bound only. Older cylinders and exact-reuse exclusions can only reduce it.")


def _contour(n, k):
    # Same lower(G) > upper(adverse) as admission.assess. Reject equality.
    tail = .05/(6*k)
    wins = np.arange(n+1)
    lower = np.r_[0., betaincinv(wins[1:], n-wins[1:]+1, tail)]
    upper = 1.-lower[::-1]
    return wins, np.searchsorted(upper, lower, side="left")-1


def gain_probability(n, k, gain=.25, loss=.10):
    """Exact multinomial sum on complete i.i.d. binary pairs for one fixed useful arm."""
    check(type(n) is int and n > 0 and type(k) is int and k > 0
          and 0 <= gain < 1 and 0 <= loss <= 1-gain, "Invalid planning scenario")
    x, cap = _contour(n, k)
    return float(binom.pmf(x, n, gain) @ binom.cdf(cap, n-x, loss/(1-gain)))


def protected_minimum(k):
    tail = .05/(6*k)
    n = math.ceil(math.log(tail)/math.log(.95))
    check(exact(0, n, tail, True) <= .05 < exact(0, n-1, tail, True), "Protected boundary drift")
    return n


def storage(n):
    size = n*BYTES_PER_START
    return dict(starts=n, estimated_bytes=size, estimated_GiB=size/2**30,
                estimated_bytes_plus_disk_floor=size+RESERVE)


def _allocation(i, j, select, verify):
    a, b = protected_minimum(5), protected_minimum(1)
    return dict(select_new=i, verify_new=j, select_protected=a, verify_protected=b,
                parents=i+j+a+b, select_power=float(select[i]), verify_power=float(verify[j]),
                joint_gain_only=float(select[i]*verify[j]), **storage(6*(a+i)+2*(b+j)))


def _scenario(limit, loss, geometric_limit):
    # Enumerate every positive fixed split, including nonmonotone discrete effects.
    maximum = 600
    select, verify = [np.array([0.] + [gain_probability(n, k, loss=loss)
                                       for n in range(1, maximum+1)]) for k in (5, 1)]
    budget = limit - protected_minimum(5) - protected_minimum(1)
    check(2 <= budget <= maximum, "Recompute feasible fixed-split grid")
    joint = select[:, None]*verify[None, :]
    i, j = np.indices(joint.shape)

    def best(mask):
        x, y = np.unravel_index(np.where(mask, joint, -1.).argmax(), joint.shape)
        return _allocation(int(x), int(y), select, verify)

    marginal = _allocation(int(np.flatnonzero(select >= .8)[0]),
                           int(np.flatnonzero(verify >= .8)[0]), select, verify)
    targets = {}
    for threshold in (.80, .85):
        total = int((i+j)[joint >= threshold].min())
        # Any smaller total would also require both marginals >= threshold.
        # Prove that no split outside the evaluated square could lower it.
        check(total-min(np.flatnonzero(select >= threshold)[0],
                        np.flatnonzero(verify >= threshold)[0]) <= maximum, "Incomplete joint search")
        targets[f"{threshold:.2f}"] = best(i+j == total)
    return dict(rescue=.25, lost_win=loss, tie=.75-loss,
                pass_at_160=dict(SELECT=float(select[160]), VERIFY=float(verify[160])),
                first_marginal_80=marginal, minimum_parents_for_joint_gain=targets,
                changed_budget=budget, best_fixed_split=best(i+j == budget),
                best_within_upper_bound=best(i+j <= budget),
                geometric_ceiling=best(i+j <= budget-(limit-geometric_limit)))


def audit():
    """Deterministic preflight only. No current resource measurement or lease."""
    source.plan()
    for name, sha in {
        "revision_v21/admission.py": "e32ca5d06ac43f3eb1678c3f42b7edd2b6227c465071c0b22ae87c1d925c3f79",
        "revision_v22/parent_space.py": "05a5b2827ceaff046f5fc5a775ed9395c54f1c1317fb354e1eeea27810c59113",
        "revision_v225/practice.py": "ee9cd1cb6085edd2c84d39d9aaee6133fe9f33ea9d6fa22c0da59579ce18f0db",
    }.items():
        source._verify(ROOT/"training"/name, sha)
    rows = source.assignments()
    packing = capacity(rows)
    panels = {k: storage(n) for k, n in (("D1", 224), ("D2", 128), ("combined", 352))}
    roster = rows["v225-practice"]
    roles = {role: dict(assigned=count, parents=len({r["group"] for r in roster if r["role"] == role}),
                        historical_use=source.RIGHTS.get(role, "calibration only" if role == "route_cal"
                                                         else "validation only"))
             for role, count in sorted(Counter(r["role"] for r in roster).items())}
    limit = packing["additional_upper_bound"]
    stronger = packing["geometric"]["additional_upper_bound"]
    return dict(scope="historical assignment metadata and prospective sensitivity only",
                status="BLOCKED", physical_starts=0, fitting_authorized=False, capacity=packing,
                practice=roles, historical_A_fit=dict(records=42, parents=3, use="staged free A_fit only"),
                excluded={"incompatible_B_old_fit": 96, "diagnostic_assignments": 208,
                          "opportunity_or_assessment": "never fit", "confirmation": "sealed"},
                blockers=["No signed qualification for both no-stop families or blind reviewer",
                          "No measured counterfactual route alternatives or qualified seating supervision",
                          "No new old-task practice authority, independent roster or resource clearance",
                          "No powered M4 round within the optimistic geometric budget"],
                storage=dict(historical_bytes_per_start=BYTES_PER_START, D_panels=panels,
                             optical_parents_per_family=24, optical_live_two_families=storage(48),
                             disk_floor_bytes=RESERVE, host_floor_MiB=14000,
                             launch_disk_floor_bytes=20_000_000_000, launch_gpu_floor_MiB=12000,
                             resource_lease="NOT RUN",
                             exclusions="peak overhead, isolated references, copies, reports, margin"),
                power=dict(error=.05, min_coverage=.90, max_protected_loss=.05,
                           select_tail=.05/30, verify_tail=.05/6,
                           assumption="One useful fixed challenger, no competing winner, independent complete "
                                      "pairs and stages, every protected parent a KEEP win with zero losses",
                           joint_discovery_probability=None,
                           unmodeled=["monitor and search", "selection competition", "retention uncertainty",
                                      "missingness", "ordinary same-controller variability", "stream dependence"],
                           primary=_scenario(limit, .10, stronger),
                           sensitivity=_scenario(limit, .05, stronger)))


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
