"""Prespecified frozen-representation comparisons. Permute starts, never pairs."""
from itertools import combinations
import numpy as np
from scipy.stats import rankdata

VIEWS = ("workspace", "wrist", "both", "joints", "endpoints", "dino", "base", "v3_code", "revised_code")
GEOMETRY = ("x_mm", "y_mm", "z_mm", "yaw_deg")
MODELS = ("v3", "revised")


def assignments(y):
    y = np.asarray(y, bool)
    if y.ndim != 1 or min(y.sum(), (~y).sum()) < 2:
        raise ValueError("Need at least two starts per class")
    rows = [y]
    for combo in combinations(range(len(y)), int(y.sum())):
        z = np.zeros_like(y)
        z[list(combo)] = True
        if not np.array_equal(z, y):
            rows.append(z)
    return np.stack(rows)


def auc(x, positive):
    """Mann-Whitney statistic on each row, with a fixed number of positives."""
    x = np.asarray(x, float)
    positive = np.asarray(positive, bool)
    n = len(x)
    m = int(positive[0].sum())
    if not 0 < m < n or not np.isfinite(x).all() or not np.all(positive.sum(1) == m):
        raise ValueError("Invalid rank comparison")
    return (positive @ rankdata(x) - m*(m+1)/2) / (m*(n-m))


def closest(distance, exclude_self=False):
    d = np.array(distance, dtype=float, copy=True)
    if d.ndim != 2 or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid distances")
    if exclude_self:
        if len(d) < 2 or d.shape[0] != d.shape[1]:
            raise ValueError("Invalid self comparison")
        np.fill_diagonal(d, np.inf)
    tied = d == d.min(1, keepdims=True)
    return tied / tied.sum(1, keepdims=True)


def agreement(y, shares):
    """Equal weight for each winner, even when their counts differ."""
    return .5 * ((y @ shares)/y.sum(1) + ((~y) @ (1-shares))/(~y).sum(1))


def correction(columns):
    # Include the observed assignment itself. Higher values favor the hypothesis.
    x = np.round(np.column_stack(columns), 12)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite comparison")
    p = rankdata(-x, axis=0, method="max") / len(x)
    adjusted = (p.min(1)[:, None] <= p[0]).mean(0)
    return p[0], adjusted


def compare(distances, scalars, labels, prior=None):
    a = assignments(labels)
    y = a[0]
    i, j = np.triu_indices(len(y), 1)
    between = a[:, i] != a[:, j]
    records, tests = [], []

    def add(name, metric, stats, **details):
        records.append(dict(feature=name, metric=metric, value=float(stats[0]), **details))
        tests.append(stats)

    for k in VIEWS:
        d = distances[k]
        nn = closest(d, True) @ y
        add(k, "distance_auc", auc(d[i, j], between),
            within_balanced=float(agreement(a[:1], nn)[0]),
            within_12=float(nn[y].mean()), within_32=float(1-nn[~y].mean()))
        if prior is not None:
            cross, old = prior
            shares = closest(cross[k]) @ old
            add(k, "earlier_agreement", agreement(a, shares),
                recall12=float(shares[y].mean()), recall32=float(1-shares[~y].mean()))
    for k in GEOMETRY + MODELS:
        raw = auc(scalars[k], a)
        if k in GEOMETRY:
            add(k, "absolute_auc_shift", abs(raw-.5), signed_auc=float(raw[0]))
        else:
            add(k, "margin_auc", raw)
    raw, adjusted = correction(tests)
    for row, p, adj in zip(records, raw, adjusted, strict=True):
        row.update(p=float(p), adjusted=float(adj), assignments=len(a))
    return records
