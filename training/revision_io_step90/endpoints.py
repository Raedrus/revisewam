"""One predeclared measurement and an exact conditional rank test."""
from collections import Counter
from math import comb
import numpy as np

STEP = 90
HZ = 30
LIMIT = .35
N = 24


def target_xy(nest, axis, correction):
    axis = np.asarray(axis, dtype=np.float64)
    return np.asarray(nest, dtype=np.float64) + correction / 1000.0 * (axis / np.linalg.norm(axis))


def signal(q, nest, axis, correction):
    from training.rack_skills import tip_pose
    xy = tip_pose(q)[0][:2]
    error = float(np.linalg.norm(1000 * (xy - target_xy(nest, axis, correction))))
    if not np.isfinite(error):
        raise ValueError("Invalid measurement")
    return dict(step=STEP, xy_mm=error, warning=error >= LIMIT)


def rank_test(values, missed):
    x, y = np.asarray(values, float), np.asarray(missed, bool)
    if x.ndim != 1 or y.shape != x.shape or not np.isfinite(x).all():
        raise ValueError("Invalid endpoint inputs")
    n, m = len(y), int(y.sum())
    if not 0 < m < n:
        return dict(auc=None, p=None, perfect=None)
    # Twice the midrank of each independent reset preserves ties exactly.
    ranks = [int(1 + (x < v).sum() + (x <= v).sum()) for v in x]
    observed = sum(r for r, miss in zip(ranks, y) if miss)
    sums = [Counter() for _ in range(m + 1)]
    sums[0][0] = 1
    for r in ranks:
        for k in range(m, 0, -1):
            sums[k].update({s + r: c for s, c in sums[k - 1].items()})
    tail = sum(c for s, c in sums[m].items() if s >= observed)
    total = comb(n, m)
    return dict(auc=(observed - m*(m+1)) / (2*m*(n-m)), p=tail/total,
                tail=tail, assignments=total, perfect=bool(x[y].min() > x[~y].max()))


def decide(rows):
    if len(rows) != N or sorted(r["reset"] for r in rows) != list(range(N)):
        raise ValueError("Incomplete cohort")
    eligible = [r for r in rows if r["available"] and r["released"]]
    missed = [r["grade"] != "seated" for r in eligible]
    test = rank_test([r["xy_mm"] for r in eligible], missed)
    m, s = sum(missed), len(eligible) - sum(missed)
    tp = sum(r["warning"] and y for r, y in zip(eligible, missed))
    fp = sum(r["warning"] and not y for r, y in zip(eligible, missed))
    enough = len(eligible) >= 20 and min(m, s) >= 6
    result = "inconclusive" if not enough else (
        "replicated" if test["auc"] >= .80 and test["p"] <= .05 else "did not replicate")
    return dict(**test, result=result, eligible=len(eligible), misses=m, seats=s,
                unavailable=sum(not r["available"] for r in rows),
                withheld=sum(not r["released"] for r in rows),
                min_lead_commands=min((r["decision"] - STEP for r in eligible), default=None),
                tp=tp, fp=fp, fn=m-tp, tn=s-fp, sensitivity=tp/m if m else None,
                specificity=(s-fp)/s if s else None, precision=tp/(tp+fp) if tp+fp else None)
