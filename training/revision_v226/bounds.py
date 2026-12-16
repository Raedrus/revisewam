"""Fixed-factor range for changes to a conditional forecast, for offline analysis."""

import numpy as np


def _array(value, shape, name, *, probability=False):
    data = np.asarray(value, dtype=np.float64)
    if (data.shape != shape or not np.isfinite(data).all() or (data < 0).any()
            or (probability and (data > 1).any())):
        raise ValueError(f"Invalid {name}")
    return data


def _winner(scores, legal, order):
    # The historical selector takes the first positive maximizer, else abstains.
    return max((i for i in order if legal[i] and scores[i] > 0),
               key=scores.__getitem__, default=None)


def certificate(payoff, support, survival, weights, *, multiplier=None, costs=None,
                coarse=None, order=None):
    """Bound all normalized reweightings of the admitted holds.

    payoff, support and weights use [seed, action, cell, hold]. weights are
    conditional *inside* each cell. A single cell can omit the cell dimension.
    Coarse probabilities, survival, multiplier and additive costs stay fixed.
    order is the canonical priority by action index, independent of presentation.
    An empty positive-mass cell in any member excludes that action altogether.
    """
    mask = np.asarray(support)
    if mask.dtype != np.bool_ or mask.ndim not in (3, 4) or not all(mask.shape):
        raise ValueError("Expected a nonempty boolean support tensor")
    q = _array(payoff, mask.shape, "payoff")
    p = _array(weights, mask.shape, "weights", probability=True)
    if mask.ndim == 3:
        mask, q, p = (x[:, :, None, :] for x in (mask, q, p))
    m, a, cells, _ = mask.shape
    if coarse is None and cells != 1:
        raise ValueError("The coarse distribution must be fixed before refinement")
    c = _array(np.ones((m, a, 1)) if coarse is None else coarse,
               (m, a, cells), "coarse", probability=True)
    s = _array(survival, (m, a), "survival", probability=True)
    g = _array(np.ones_like(s) if multiplier is None else multiplier, s.shape, "multiplier")
    cost = _array(np.zeros_like(s) if costs is None else costs, s.shape, "costs")
    priority = list(range(a)) if order is None else list(order)
    if any(type(i) is not int for i in priority) or sorted(priority) != list(range(a)):
        raise ValueError("Incomplete canonical priority")
    active = c > 0
    full = mask.any(-1)
    if (np.any(p[~mask] != 0) or not np.allclose(c.sum(-1), 1, rtol=0, atol=1e-6)
            or not np.allclose(p.sum(-1)[active & full], 1, rtol=0, atol=1e-6)):
        raise ValueError("Unnormalized or off-support mixture")
    legal = (full | ~active).all(axis=(0, 2))
    # Remove only floating-point normalization error from sealed float32 mixtures.
    c = c / c.sum(-1, keepdims=True)
    mass = p.sum(-1, keepdims=True)
    p = np.divide(p, mass, out=np.zeros_like(p), where=mass > 0)

    def reduce(values):
        return g * s * (c * np.where(full, values, 0)).sum(-1) - cost

    low = reduce(np.where(mask, q, np.inf).min(-1))
    high = reduce(np.where(mask, q, -np.inf).max(-1))
    base = reduce((p * q).sum(-1))
    if not np.isfinite([low, high, base]).all():
        raise ValueError("Nonfinite score")

    def result(lo, hi, score):
        def vector(x):
            return [float(v) if ok else None for v, ok in zip(x, legal, strict=True)]

        w = _winner(score, legal, priority)
        rival = max((i for i in priority if legal[i] and i != w),
                    key=hi.__getitem__, default=None)
        gap = float(lo[w] - hi[rival]) if w is not None and rival is not None else None
        adverse = hi.copy()
        if w is not None:
            adverse[w] = lo[w]
        pick = _winner(adverse, legal, priority)
        # Abstention is also a change, including when all upper endpoints are zero.
        abstain = w is not None and not np.any(lo[legal] > 0)
        return dict(low=vector(lo), high=vector(hi), score=vector(score), winner=w,
                    strongest_rival=rival, gap=gap, adverse_choice=pick,
                    possible_flip=pick != w, possible_abstention=bool(abstain))

    ensemble = result(low.mean(0), high.mean(0), base.mean(0))
    return dict(**ensemble, supported=legal.tolist(), priority=priority,
                members=[result(*row) for row in zip(low, high, base, strict=True)])


def weight_control():
    """Positive for reweighting. The response and all information remain unchanged."""
    q = [[[.2, .8], [.5, .5]]]
    mask = np.ones((1, 2, 2), dtype=bool)
    base, moved = [certificate(q, mask, [[1, 1]], [[pair, [.5, .5]]])
                   for pair in ([.8, .2], [.2, .8])]
    return dict(base=base["score"], moved=moved["score"], possible_flip=base["possible_flip"],
                sign_reversed=(base["winner"], moved["winner"]) == (1, 0),
                new_payoff_increment=0., fixed_payoff=q[0])
