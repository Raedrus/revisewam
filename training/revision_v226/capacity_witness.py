"""Planning-only geometric witness. Never emit positions, groups or a roster."""

from bisect import bisect_right
from collections import defaultdict
import json
import math

import numpy as np
from scipy.special import betainc
from scipy.stats import binom

from training.revision_v22.contracts import ROOT, check, digest, load, serial
from . import provenance, role_budget as budget

# Closed assignment inventory. Never open a new manifest by wildcard.
PAST_MANIFESTS = (
    "fixture-a-adjustable-qualification-v1/manifest.json",
    "fixture-b-zeroshot-v1/manifest.json",
    "fixture-c-milestone2-v1/manifest.json",
    "mini-pilot-v1/manifest.json",
    "mini-pilot-v2/manifest.json",
    "pool-a-stop-startup-check-v1/manifest.json",
    "pool-a-v1/manifest.json",
    "pool-a-v1-startup-fault/manifest.json",
    "pool-b-fixture-a-v1/manifest.json",
    "pool-b-fixture-a-v1-startup-fault/manifest.json",
    "revision-alignment-dev-20261212-v1/manifest.json",
    "revision-attribution-20261213-v1/manifest.json",
    "revision-attribution-20261213-v1-preflight-14336/manifest.json",
    "revision-attribution-20261213-v1-preflight-16184/manifest.json",
    "revision-blueprint-20261213-v1/manifest.json",
    "revision-clearance-design-20261212-v1/manifest.json",
    "revision-clearance-replication-20261212-v1/manifest.json",
    "revision-confirmation-20261213-v1/manifest.json",
    "revision-forecast-20261212-v1/manifest.json",
    "revision-grip-20261212-v1/manifest.json",
    "revision-io-repeat-20261212-v1/manifest.json",
    "revision-io-step90-20261213-v1/manifest.json",
    "revision-isolation-20261213-v1/manifest.json",
    "revision-panel-20261213-v1/manifest.json",
    "revision-placement-20261212-v1/manifest.json",
    "revision-placement-slide-20261212-v1/manifest.json",
    "revision-pool-a2-20261213-v1/manifest.json",
    "revision-replication-20261213-v1/manifest.json",
    "revision-routing-fresh-20261212-v1/manifest.json",
    "revision-routing-transfer-20261212-v1/manifest.json",
    "revision-shared-rgb-20261213-v1/manifest.json",
    "revision-study-coverage-dev-20261212-v1/manifest.json",
    "revision-study-guide-dev-20261212-v1/manifest.json",
    "revision-study-nuisance-dev-20261212-v1/manifest.json",
    "revision-study-stage2-dev-20261212-v1/manifest.json",
    "fixture-a-adjustable-qualification-v1/audit/jobs.json",
    "pool-a-stop-startup-check-v1/audit/jobs.json",
    "pool-a-v1/audit/jobs.json",
    "pool-a-v1-startup-fault/audit/jobs.json",
    "pool-b-fixture-a-v1/audit/jobs.json",
    "pool-b-fixture-a-v1-startup-fault/audit/jobs.json",
)
WIRING_PRIOR = "6478de83662fc9025526bcb9a53c4d75e2d1eed69c7cccfc77818c9764c877eb"
EXCLUSIONS_SHA = "b02db8ea43b5d6fa18c0220e6dca01738866e7c1028ac7f38d9cb270e0eaaeb5"
DIST, LIMITS = budget.DIST, tuple(map(int, budget.WIDE))


def _past():
    """Rebuild the pre-wiring exclusion projection. Do not call the broad legacy glob."""
    outputs = ROOT / "outputs"
    old = outputs / "revision-v2-20261214"
    previous = ROOT / "reports/revision-v21-20261214"
    repair = ROOT / "reports/revision-v21-repair-20261214"
    selective = outputs / "revision-selective-20261213-v1"
    seen = {(0., 0., 0.), (.5, 0., 0.)}

    def visit(data):
        if isinstance(data, list):
            for item in data:
                visit(item)
        elif isinstance(data, dict):
            for key, item in data.items():
                if key in ("reset_jitter", "jitter", "draws") and isinstance(item, list):
                    for candidate in (item if key == "draws" else [item]):
                        if (isinstance(candidate, list) and len(candidate) == 3 and
                                all(type(x) in (float, int) for x in candidate)):
                            seen.add(tuple(round(x, 4) for x in candidate))
                else:
                    visit(item)

    # Both selective files are allocation manifests written by protocol.register()
    # before the first exposure. Only reset_jitter fields enter this projection.
    for path in [*(outputs/name for name in PAST_MANIFESTS),
                 outputs/"revision-panel-20261213-v1/roles.json",
                 selective/"calibration.json", selective/"evaluation.json"]:
        visit(load(path))
    manifest = load(old/"manifests/acquisition.json")
    check(len(seen) == manifest["past"], "Incomplete historical assignment projection")
    seen.update(tuple(r["jitter"]) for r in manifest["rows"])
    for path in [previous/"place-schedule.json", *sorted((old/"cohorts").glob("*/schedule.json")),
                 *sorted(previous.glob("*-assignments.json")),
                 ROOT/"reports/revision-v21-closure-20261214/A2-assignments.json",
                 *sorted(repair.glob("*-assignments.json"))]:
        seen.update(tuple(r["jitter"]) for r in load(path)["rows"])
    return seen


def _exclusions(rows):
    seen = _past()
    base = provenance.report("22")
    schedule = load(base/"wiring-authority.json")["schedule"]
    check(len(seen) == schedule["prior_count"] == 1080 and
          digest(serial(sorted(seen))) == schedule["prior_hash"] == WIRING_PRIOR,
          "Prior reset history mismatch")
    seen.add(tuple(schedule["jitter"]))
    for path in [base/(name+"-assignments.json") for name in
                 ("carry-response", "handoff-cal", "entry", "supported-motor", "teacher-support")] + [
                     provenance.report("22-release")/"clearance-demo-assignments.json"]:
        seen.update(tuple(r["jitter"]) for r in load(path)["rows"])
    seen.update(tuple(r["jitter"]) for cohort in rows.values() for r in cohort)
    return seen


def _levels(axis):
    # Fixed coarse search grid. Exact separation is inclusive of the boundary.
    return list(range(-LIMITS[axis], LIMITS[axis]+1, 500))


def _combine(levels, strips):
    """Maximum-weight separated subsequence on the finite set of strip centers."""
    best = [()]
    for i, (level, options) in enumerate(zip(levels, strips, strict=True)):
        left = bisect_right(levels, level-DIST, 0, i)
        include = best[left] + options
        best.append(include if len(include) > len(best[-1]) else best[-1])
    return best[-1]


def _lines(order, early, later, exact):
    """Pack one-dimensional intervals exactly in independently spaced strips and planes."""
    outer, middle, inner = order
    reverse = tuple(order.index(i) for i in range(3))
    used = defaultdict(list)
    for p in exact:
        used[p[outer], p[middle]].append((p[inner], p[inner]))
    layers, strips = _levels(outer), _levels(middle)
    planes = []
    for a in layers:
        active = [p for p in later if abs(p[outer]-a) < DIST]
        old = [p for p in early if abs(p[outer]-a) < (10500 if outer == 2 else 9000)]
        line_packs = []
        for b in strips:
            blocks = [(p[inner]-DIST+1, p[inner]+DIST-1) for p in active
                      if abs(p[middle]-b) < DIST]
            blocks.extend(used.get((a, b), ()))
            for p in old:
                if inner == 2:
                    if (p[outer]-a)**2 + (p[middle]-b)**2 >= 9000**2:
                        continue
                    radius = 10499
                else:
                    yaw, horizontal = ((a, b) if outer == 2 else (b, a))
                    remainder = 9000**2-1-(horizontal-p[1-inner])**2
                    if abs(yaw-p[2]) >= 10500 or remainder < 0:
                        continue
                    radius = math.isqrt(remainder)
                blocks.append((p[inner]-radius, p[inner]+radius))
            points = []
            x = -LIMITS[inner]
            for start, end in sorted(blocks) + [(LIMITS[inner]+1, LIMITS[inner]+1)]:
                while x < start and x <= LIMITS[inner]:
                    local = (a, b, x)
                    points.append((local[reverse[0]], local[reverse[1]], local[reverse[2]]))
                    x += DIST
                x = max(x, end+1)
            line_packs.append(tuple(points))
        planes.append(_combine(strips, line_packs))
    return planes


def _verify(points, early, later, seen):
    """Recheck each inequality directly, independently of construction."""
    check(points and all(len(p) == 3 and all(type(x) is int for x in p) for p in points),
          "Invalid integer witness")
    q = np.asarray(points, dtype=np.int64)
    check(((q >= -budget.WIDE) & (q <= budget.WIDE)).all(), "Outside envelope")
    check(all(tuple(x/budget.SCALE for x in p) not in seen for p in points), "Reused reset")
    delta = abs(q[:, None]-np.asarray(early)[None])
    check(((np.square(delta[:, :, :2]).sum(-1) >= 9000**2) |
           (delta[:, :, 2] >= 10500)).all(), "Old cylindrical exclusion")
    check((abs(q[:, None]-np.asarray(later)[None]).max(-1) >= DIST).all(), "Recent box exclusion")
    distance = abs(q[:, None]-q[None]).max(-1)
    check((distance[np.triu_indices(len(points), 1)] >= DIST).all(), "Pairwise spacing")
    return digest(serial(sorted(points)))


def witness(rows):
    seen = _exclusions(rows)
    check(digest(serial(sorted(seen))) == EXCLUSIONS_SHA, "Missing historical exclusion")
    cohorts = list(rows.values())
    early = budget._points(cohorts[:11]).tolist()
    later = budget._points(cohorts[11:]).tolist()
    exact = {tuple(round(x*budget.SCALE) for x in p) for p in seen}
    best = []
    for plane in range(3):
        x, y = sorted({0, 1, 2}-{plane})
        horizontal = _lines((plane, x, y), early, later, exact)
        vertical = _lines((plane, y, x), early, later, exact)
        options = [max(a, b, key=len) for a, b in zip(horizontal, vertical, strict=True)]
        best.append(_combine(_levels(plane), options))
    points = max(best, key=len)
    identity = _verify(points, early, later, seen)
    return dict(count=len(points), sha256=identity, pairwise_checks=math.comb(len(points), 2),
                exclusions=len(seen), exclusions_sha256=EXCLUSIONS_SHA, checked=True)


def _curve(maximum, k):
    """Compile the fixed CP contour once. Only the conditional loss probability varies."""
    groups, pmf, a, b = [], [], [], []
    accepted = np.zeros(maximum+1)
    for n in range(1, maximum+1):
        gains, cap = budget._contour(n, k)
        mass = binom.pmf(gains, n, .25)
        rest = n-gains
        accepted[n] = mass[cap >= rest].sum()
        partial = (cap >= 0) & (cap < rest)
        groups.extend([n]*int(partial.sum()))
        pmf.extend(mass[partial])
        a.extend((rest-cap)[partial])
        b.extend((cap+1)[partial])
    groups, pmf, a, b = map(np.array, (groups, pmf, a, b))

    def curve(loss):
        # Binomial CDF at cap, conditional on gains, via the regularized beta.
        success = betainc(a, b, 1-loss/.75)
        return accepted + np.bincount(groups, pmf*success, minlength=maximum+1)
    return curve


def _best(select, verify, available):
    """Maximize over all allocations up to the ceiling, allowing unused parents."""
    # Prefix argmax preserves the discrete, potentially nonmonotone gate.
    best = (0., 0, 0)
    j = 1
    for i in range(available-1, 0, -1):
        if verify[available-i] > verify[j]:
            j = available-i
        power = float(select[i]*verify[j])
        if power > best[0]:
            best = power, i, j
    return dict(joint_gain_only=best[0], select_new=best[1], verify_new=best[2])


def _sensitivity(parents, select, verify):
    available = parents - budget.protected_minimum(5) - budget.protected_minimum(1)
    check(available >= 2, "Too few parents for one comparison at each stage")

    def best(loss):
        return _best(select(loss), verify(loss), available)

    result = dict(parents=parents, changed_budget=available, at_10_percent_loss=best(.10),
                  at_5_percent_loss=best(.05), at_zero_loss=best(0.))
    if result["at_zero_loss"]["joint_gain_only"] < .85:
        return dict(result, feasible_at_zero_loss=False, maximum_loss_for_85=None)
    lo, hi = 0., .10
    check(result["at_10_percent_loss"]["joint_gain_only"] < .85, "Root needs a new bracket")
    # For each fixed split the event is decreasing in adverse losses. Its
    # maximum over fixed splits is also decreasing, so bisection is valid.
    for _ in range(28):
        mid = (lo+hi)/2
        if best(mid)["joint_gain_only"] >= .85:
            lo = mid
        else:
            hi = mid
    return dict(result, feasible_at_zero_loss=True, maximum_loss_for_85=lo,
                first_excluded_loss=hi, minimum_reduction_from_10_pp=100*(.10-lo),
                minimum_reduction_from_5_pp=100*(.05-lo), at_boundary=best(lo))


def audit():
    """Count a legal geometric packing and bound power. No reservation or execution."""
    rows = provenance.assignments()
    packing = witness(rows)
    upper = budget.capacity(rows)["geometric"]["additional_upper_bound"]
    lower = packing["count"]
    check(lower <= upper == 495, "Geometry inconsistent")
    prerequisite = 2*24+4+4
    k5, k1 = budget.protected_minimum(5), budget.protected_minimum(1)
    select, verify = (_curve(upper-k5-k1, k) for k in (5, 1))
    return dict(scope="offline assignment geometry and hypothetical power only",
                witness=packing, upper_bound=upper, positions_reserved=0, independence_established=False,
                hypothetical_prerequisites=dict(optical=48, D1=4, D2=4, total=prerequisite),
                after_prerequisites=dict(lower=lower-prerequisite, upper=upper-prerequisite),
                assumptions="One useful fixed challenger, no competing winner, complete independent paired "
                            "draws, all protected parents are KEEP wins with zero adverse losses. "
                            "No other costs. Geometry gives no evidence of independence.",
                protected_KEEP_wins=dict(SELECT=k5, VERIFY=k1), rescue=.25, joint_gain_target=.85,
                admission_changed=False, discovery_probability=None,
                unrestricted_ceiling=_sensitivity(upper, select, verify),
                ceiling_after_prerequisites=_sensitivity(upper-prerequisite, select, verify),
                witnessed_count=_sensitivity(lower, select, verify),
                witnessed_after_prerequisites=_sensitivity(lower-prerequisite, select, verify))


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
