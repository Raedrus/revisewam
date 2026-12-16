"""Necessary decision leverage under prospective changes of a restricted model.

No goals, layouts, outcome labels, candidate IDs or new payoff cells enter these bounds.
They neither select an update nor add an action-dependent term to inference.
"""

import numpy as np
from training.revision_v22.contracts import check, load, digest, publish
from training.revision_v226.bounds import certificate
from .metrics import ARMS, winner, score
from .protocol import REPORT
from .readout import RESULT, signed
from .cross import PLAN

STATS = REPORT / "reach.json"


def conditional_bound(p, q, rho):
    """Exact per-row bounds over p_i z_i / sum(p z) for 1 <= z_i <= rho.

    For an optimum of value t, moving z_i upward helps iff q_i>t.
    Thus just evaluate the prefixes of sorted q, including the empty prefix.
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    check(
        p.shape == q.shape
        and p.ndim >= 1
        and all(p.shape)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(-1), 1.0, atol=1e-6, rtol=0)
        and ((0 <= q) & (q <= 1)).all()
        and np.isfinite(rho)
        and 1 <= rho <= 1e8,
        "Invalid tilt",
    )
    p = p / p.sum(-1, keepdims=True)

    def upper(z):
        order = np.argsort(-z, axis=-1)
        u = np.take_along_axis(p, order, -1)
        y = np.take_along_axis(p * z, order, -1)
        value = (y.sum(-1, keepdims=True) + (rho - 1) * y.cumsum(-1)) / (
            1 + (rho - 1) * u.cumsum(-1)
        )
        return np.maximum(value.max(-1), (p * z).sum(-1))

    return -upper(-q), upper(q)


def shared_response(p, s, w):
    """Max rival-minus-winner score with a common replacement response per hold.

    A single model member cannot assign different responses to the same hold at
    two actions. Optimize the shared box, independently per member, instead.
    """
    check(
        p.ndim == 3
        and p.shape[:2] == s.shape
        and 0 <= w < p.shape[1]
        and ((0 <= s) & (s <= 1)).all()
        and (p >= 0).all()
        and np.allclose(p.sum(-1), 1.0, rtol=0, atol=1e-6),
        "Wrong response support",
    )
    coeff = p / p.sum(-1, keepdims=True) * s[..., None]
    return np.maximum(coeff - coeff[:, w : w + 1], 0).sum(-1).mean(0)


def envelope(members, arm, caps):
    p = np.array([m["p"] for m in members])
    s = np.array([m["s"] for m in members])
    q = np.array([m["q"][arm] for m in members]).prod(-1)
    u = np.broadcast_to(q[:, None, :], p.shape)
    orig = score(members, arm)
    w = winner(orig)
    check(w is not None, "Unsupported start")
    bound = certificate(u, p > 0, s, p)
    check(
        bound["winner"] == w and np.allclose(orig, bound["score"], rtol=0, atol=1e-14),
        "Baseline drift",
    )
    odds = {}

    def option(lo, hi):
        other = np.array(hi, copy=True)
        other[w] = lo[w]
        return dict(
            possible=winner(other) != w, upper=float(max(hi)), gain_bound=float(max(hi) - orig[w])
        )

    for cap in caps:
        if cap == 1:
            odds[str(cap)] = option(orig, orig)
        else:
            lo, hi = conditional_bound(p, u, cap)
            odds[str(cap)] = option((lo * s).mean(0), (hi * s).mean(0))
    odds["free"] = option(bound["low"], bound["high"])
    check(
        odds["free"]["possible"] == bound["possible_flip"]
        and (np.diff([e["upper"] for e in odds.values()]) >= -1e-13).all(),
        "Inconsistent envelope",
    )
    margin = shared_response(p, s, w)
    return dict(
        winner=w,
        baseline=float(orig[w]),
        odds=odds,
        response_only_max_advantage=margin.tolist(),
        rival=int(np.argsort(-orig, kind="stable")[1]),
    )


def summarize(rows):
    keys = list(rows[0]["odds"])
    check(all(list(x["odds"]) == keys for x in rows), "Inconsistent odds")

    def aggregate(key):
        values = [r["odds"][key] for r in rows]
        upper = [v["upper"] for v in values]
        return dict(
            possible=sum(v["possible"] for v in values),
            maximum_upper=max(upper),
            median_upper=float(np.median(upper)),
            median_gain_bound=float(np.median([v["gain_bound"] for v in values])),
        )

    return dict(
        exposures=len(rows),
        odds={k: aggregate(k) for k in keys},
        median_response_rival_advantage=float(
            np.median([r["response_only_max_advantage"][r["rival"]] for r in rows])
        ),
        median_response_any_advantage=float(
            np.median([max(r["response_only_max_advantage"]) for r in rows])
        ),
    )


def audit():
    records = signed(RESULT)["records"]
    cfg = load(PLAN)
    check(cfg["predictions"] == digest(RESULT), "Unregistered predictions")
    frames = [x for r in records for x in r["frames"]]
    check(len(frames) == 72 and all(x["reason"] is None for x in frames), "Incomplete exposure")
    return dict(
        predictions=digest(RESULT),
        support="Positive forecast mass only. Relaxed upper bounds, no executed repair.",
        arms={a: summarize([envelope(r["members"], a, cfg["odds"]) for r in frames]) for a in ARMS},
    )


if __name__ == "__main__":
    result = audit()
    publish(STATS, result)
    print(result["arms"]["legacy"])
