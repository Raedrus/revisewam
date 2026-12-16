"""Stable bounded expectation and full arithmetic correction without fuzzy tie rules."""

import numpy as np
from training.revision_v22.contracts import check, digest, load, publish, serial, ROOT
from training.revision_v226_release.model import ARMS
from . import before, bridge, score
from .protocol import REPORT
from .forecast import NAMES

PLAN = ROOT / "plans/revision-v226-transfer-replay.json"
FILE = REPORT / "arithmetic.json"


def expected(p, r):
    check(
        p.shape[-1] == r.shape[-1]
        and np.isfinite(p).all()
        and ((0 <= p) & (p <= 1)).all()
        and ((0 <= r) & (r <= 1)).all(),
        "Invalid expectation",
    )
    mass = p.sum(-1)
    check(np.allclose(mass, 1.0, atol=1e-6, rtol=0), "Lost support")
    # A reference value chosen by positive mass works also for structural zeros.
    p, r = np.broadcast_arrays(p, r)
    origin = np.take_along_axis(r, (p > 0).argmax(-1, keepdims=True), axis=-1)
    out = origin[..., 0] + (p * (r - origin)).sum(-1) / mass
    check(((out >= 0) & (out <= 1)).all(), "Unbounded expectation")
    return out


def scores(data):
    mixed = []
    for k, row in enumerate(data["q"]):
        note, z = bridge.predictions(k)
        q, point = before.scope_arrays(k, row)
        values = expected(z[None, ..., :4], q.prod(-1)[:, :, None, :, None, :])
        mixed.append(np.stack([values, point.prod(-1)]))
    return np.mean(mixed, axis=(0, 3)) * data["menu"]["survival"]


def audit():
    check(load(PLAN)["parent"] == digest(score.FILE), "Wrong arithmetic basis")
    data = before.verify_decisions()
    previous = np.array(data["menu"]["scores"])
    fixed = scores(data)
    discrepancy = abs(previous - fixed)
    old = previous.argmax(-1)
    new = fixed.argmax(-1)
    check(
        discrepancy.max() < 1e-14 and np.array_equal(old, data["menu"]["actions"]),
        "Non-rounding change",
    )
    changes = []
    for l, law in enumerate(data["menu"]["laws"]):
        for a, arm in enumerate(ARMS):
            if arm in ("constant", "station"):
                check(
                    np.all(np.ptp(fixed[l, a], axis=-1) == 0) and not new[l, a].any(),
                    "Tie became action",
                )
            for m, mode in enumerate(NAMES):
                diff = np.flatnonzero(old[l, a, m] != new[l, a, m])
                if len(diff):
                    changes.append(
                        dict(
                            law=law,
                            arm=arm,
                            mode=mode,
                            rows=diff.tolist(),
                            original=old[l, a, m, diff].tolist(),
                            corrected=new[l, a, m, diff].tolist(),
                        )
                    )
    return dict(
        plan=digest(PLAN),
        previous=digest(before.DECISIONS),
        max_abs=float(discrepancy.max()),
        menus=int(new.size),
        changes=changes,
        changed=int((old != new).sum()),
        primary_changed=int(
            (old[0, ARMS.index("bilinear"), -1] != new[0, ARMS.index("bilinear"), -1]).sum()
        ),
        by_head={a: int((old[:, i] != new[:, i]).sum()) for i, a in enumerate(ARMS)},
        corrected_sha=digest(fixed.tobytes()),
        corrected_choices=new.tolist(),
    )


if __name__ == "__main__":
    d = audit()
    publish(FILE, d)
    print({k: v for k, v in d.items() if k not in ("changes", "corrected_choices")})
