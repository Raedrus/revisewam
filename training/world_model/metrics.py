"""Pure NumPy/SciPy evaluation metrics and statistical tests (zero sklearn dependency)."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, rankdata


def balanced_accuracy(y_true: Sequence[float], y_prob: Sequence[float], thresh: float = 0.5) -> float:
    """Compute balanced accuracy across binary labels {0, 1}."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = (np.asarray(y_prob, dtype=np.float64) >= thresh).astype(np.int64)
    pos = yt == 1
    neg = yt == 0
    recalls = []
    if pos.any():
        recalls.append(float((yp[pos] == 1).mean()))
    if neg.any():
        recalls.append(float((yp[neg] == 0).mean()))
    return float(np.mean(recalls)) if recalls else 0.5


def auroc(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    """Compute binary AUROC via Mann-Whitney rank statistic; returns 0.5 if single-class."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(ys)
    pos_rank_sum = float(ranks[yt == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier_score(y_true: Sequence[float], y_prob: Sequence[float]) -> float:
    """Mean squared probability error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    return float(np.mean((yp - yt) ** 2))


def spearman_rank_corr(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation between two 1D arrays; returns 0.0 if constant."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
        return 0.0
    ra = rankdata(xa)
    rb = rankdata(xb)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def unknown_bounds(outcomes: Iterable[str]) -> dict:
    """Compute confirmed rate and [lower, upper] sensitivity bounds over seated/missed/unknown."""
    vals = list(outcomes)
    total = len(vals)
    n_seated = sum(v == "seated" for v in vals)
    n_missed = sum(v == "missed" for v in vals)
    n_unknown = sum(v not in ("seated", "missed") for v in vals)
    if total == 0:
        return dict(total=0, seated=0, missed=0, unknown=0, confirmed_rate=0.0, lower_bound=0.0, upper_bound=0.0)
    resolved = n_seated + n_missed
    return dict(
        total=total,
        seated=n_seated,
        missed=n_missed,
        unknown=n_unknown,
        confirmed_rate=float(n_seated / resolved) if resolved > 0 else 0.0,
        lower_bound=float(n_seated / total),
        upper_bound=float((n_seated + n_unknown) / total),
    )


def paired_bootstrap_diff(
    a_ok: Sequence[float],
    b_ok: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Paired bootstrap mean difference (a - b) and 95% percentile CI."""
    a = np.asarray(a_ok, dtype=np.float64)
    b = np.asarray(b_ok, dtype=np.float64)
    if a.size == 0:
        return 0.0, 0.0, 0.0
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def mcnemar_exact_p(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> float:
    """Two-sided exact McNemar p-value over matched binary success indicators."""
    a = np.asarray(a_ok, dtype=bool)
    b = np.asarray(b_ok, dtype=bool)
    n10 = int(np.logical_and(a, ~b).sum())
    n01 = int(np.logical_and(~a, b).sum())
    n = n10 + n01
    if n == 0:
        return 1.0
    return float(binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue)
