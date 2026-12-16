"""Prospective arithmetic only. Zero model inputs, trial outcomes, or sampling authority."""

from functools import lru_cache
from itertools import product
import ast
import math
import numpy as np
from scipy.stats import binom
from scipy.spatial import cKDTree
from training.revision_v21.admission import exact
from training.revision_v22.contracts import ROOT, check, digest, serial, load
from training.revision_v226.role_budget import gain_probability, protected_minimum
from training.revision_v226 import boundary
from training.revision_v226_camera.readout import signed, sign
from training.revision_v2.sensors import workspace_camera, wrist_camera
from . import registration as r
from . import lineage

OUTPUT = r.REPORT / "planning.json"

limit = 760
target = 0.85


def retained(n, k, q):
    if n < protected_minimum(k):
        return 0.0
    # Find every admissible loss count with the actual one-sided exact upper bound.
    threshold = 0.05 / (6 * k)
    m = int(binom.ppf(threshold, n, 0.05))
    while m >= 0 and exact(m, n, threshold, True) > 0.05:
        m -= 1
    while m < n and exact(m + 1, n, threshold, True) <= 0.05:
        m += 1
    return float(binom.cdf(m, n, q))


@lru_cache(None)
def protection(k, q):
    return np.array([retained(n, k, q) for n in range(limit + 1)])


@lru_cache(None)
def gain(k, g, l):
    return np.array([0.0] + [gain_probability(i, k, gain=g, loss=l) for i in range(1, limit + 1)])


def best(a, b):
    outcomes = a[:, None] * b
    total = np.indices(outcomes.shape).sum(0)
    curve = np.zeros(len(a) + len(b) - 1)
    np.maximum.at(curve, total, outcomes)

    def split(n):
        i = np.arange(max(0, n - len(b) + 1), min(n + 1, len(a)))
        x = int(i[np.argmax(a[i] * b[n - i])])
        return x, n - x

    return curve, split


def solve(g, l, q, cap):
    s, v, p, r = gain(5, g, l), gain(1, g, l), protection(5, q), protection(1, q)
    x, changed = best(s, v)
    y, protected = best(p, r)
    curve, divide = best(x, y)
    first = int(np.flatnonzero(curve >= target)[0])
    # No smaller qualifying design can have an unsearched component. Each factor
    # of a product of probabilities at least .85 is itself at least .85.
    lower = [int(np.flatnonzero(z >= target)[0]) for z in (s, v, p, r)]
    check(first - (sum(lower) - max(lower)) <= limit, "Incomplete search")

    def allocation(n):
        a, b = divide(n)
        i, j = changed(a)
        u, w = protected(b)
        check(
            abs(curve[n] - s[i] * v[j] * p[u] * r[w]) < 1e-12 and i + j + u + w == n,
            "Budget inconsistency",
        )
        return dict(
            n=n,
            changed_select=i,
            changed_verify=j,
            protected_select=u,
            protected_verify=w,
            executions=6 * (u + i) + 2 * (w + j),
            power=float(curve[n]),
        )

    return dict(current=allocation(int(np.argmax(curve[: cap + 1]))), required=allocation(first))


def public_constants():
    syntax = ast.parse((ROOT / "sim/rack_scene.py").read_text())
    names = {"PREVIEW_ARM", "TAB_START", "TAB_SIZE"}
    out = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in syntax.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in names
    }
    check(
        set(out) == names and out["TAB_SIZE"] == (0.090, 0.024, 0.012), "Design geometry mismatch"
    )
    return out


def field_of_view(pts):
    """Project the enclosing tab and both possible stop footprints at reset."""
    public = public_constants()
    q = np.array([*public["PREVIEW_ARM"], 0.04, 0.04])
    cm = workspace_camera(1280, 960)
    wr = wrist_camera(cm, q)
    # Tab bounding prism and the two feeding stops, in local millimetres.
    solids = [((-45.0, 45.0), (-12.0, 12.0), (0.0, 14.0))]
    for gap in (4.0, 16.0):
        solids.append(((-65.0 - gap, -45.0 - gap), (-20.0, 20.0), (0.0, 12.0)))
    corners = np.array([a for solid in solids for a in product(*solid)])
    rad = np.deg2rad(pts[:, 2] / r.budget.SCALE)[:, None]
    positions = np.empty((len(pts), len(corners), 3))
    x, y, z = corners.T
    positions[:, :, 0] = public["TAB_START"][0] + 0.001 * (
        x * np.cos(rad) - y * np.sin(rad) + pts[:, 0:1] / r.budget.SCALE
    )
    positions[:, :, 1] = public["TAB_START"][1] + 0.001 * (
        x * np.sin(rad) + y * np.cos(rad) + pts[:, 1:2] / r.budget.SCALE
    )
    positions[:, :, 2] = 0.001 * z
    ok = np.ones(len(pts), dtype=bool)
    detail = {}
    for name, c, bounds in (("workspace", cm, boundary.WORKSPACE), ("wrist", wr, boundary.WRIST)):
        left, top, right, bottom = bounds
        camera = (positions - c.eye) @ c.R
        raw = camera @ c.K.T
        check((raw[:, :, 2] > 0).all(), "Nonpositive nominal depth")
        uv = raw[:, :, :2] / raw[:, :, 2:]
        margin = np.minimum(uv - [left, top], [right - 1, bottom - 1] - uv).min((1, 2))
        ok &= margin >= 4
        detail[name] = dict(minimum_edge_px=float(margin.min()), pass_4_px=int(sum(margin >= 4)))
    # Also check the actual native pickup mask. Vertices and all edges must survive.
    import cv2
    from types import SimpleNamespace

    pic = np.full((960, 1280, 3), 255, np.uint8)
    _, mask = boundary._mask_views(SimpleNamespace(workspace=pic, wrist=pic, history=[q]))
    safe = cv2.erode(mask[:, :, 0], np.ones((9, 9), np.uint8))
    scratch = np.zeros_like(safe)
    for i in np.where(ok)[0]:
        minx, miny = np.rint(uv[i].min(0)).astype(int)
        maxx, maxy = np.rint(uv[i].max(0)).astype(int)
        region = safe[miny : maxy + 1, minx : maxx + 1]
        if np.all(region):
            continue
        hull = cv2.convexHull(np.rint(uv[i]).astype(np.int32))
        scratch.fill(0)
        cv2.fillConvexPoly(scratch, hull, 255)
        ok[i] = not np.any((scratch > 0) & (safe == 0))
    return pts[ok], detail


def witness():
    """Unallocated, prospective ring outside the current pickup envelope."""
    cfg = r.prov.assignments()
    seen = r.cap._exclusions(cfg)
    check(digest(serial(sorted(seen))) == r.cap.EXCLUSIONS_SHA, "Inconsistent historical set")
    extra = [
        load(p)["rows"] for p in (r.camera.REG, r.old.old.old.REG, r.old.old.REG, r.old.REG, r.REG)
    ]
    seen.update(tuple(t["jitter"]) for a in extra for t in a)
    draws = list(cfg.values())
    early = r.budget._points(draws[:11])
    late = r.budget._points([*draws[11:], *extra])
    check(len(early) == 46 and len(late) == 103, "Incomplete assignment history")
    xy = range(-120000, 120001, 15000)
    yaw = range(-56000, 56001, 14000)
    q = np.array(list(product(xy, xy, yaw)), dtype=np.int64)
    ring = q[(np.abs(q) > r.budget.WIDE).any(1)]
    pts = ring
    for a in early:
        delta = abs(pts - a)
        pts = pts[(np.sum(delta[:, :2] ** 2, axis=1) >= 9000**2) | (delta[:, 2] >= 10500)]
    for a in late:
        pts = pts[np.max(abs(pts - a), axis=1) >= r.budget.DIST]
    pts = np.array([p for p in pts if tuple(p / r.budget.SCALE) not in seen], dtype=np.int64)
    visible, projection = field_of_view(pts)
    distances, _ = cKDTree(visible).query(visible, k=2, p=np.inf)
    check(distances[:, 1].min() >= r.budget.DIST, "Inadequate pair separation")
    check(not any(tuple(p / r.budget.SCALE) in seen for p in visible), "Reused origin")
    check(cKDTree(late).query(visible, p=np.inf)[0].min() >= r.budget.DIST, "Recent overlap")
    for p in visible:
        d = abs(early - p)
        check(all((a * a + b * b >= 9000**2 or z >= 10500) for a, b, z in d), "Old overlap")
    return dict(
        candidate_extent_mm_deg=[12.0, 12.0, 5.6],
        step_mm_deg=[1.5, 1.5, 1.4],
        lattice=len(q),
        outer_ring=len(ring),
        spaced=len(pts),
        in_view=len(visible),
        projections=projection,
        minimum_separation=int(distances[:, 1].min()),
        points_digest=digest(serial(visible.tolist())),
        status="Unallocated design lattice. No visibility, occlusion, repeatability, skill, independence or eligibility guarantee.",
    )


def build():
    l = signed(lineage.LINE)
    cap = l["remaining"]["additional_upper_bound"]
    return dict(
        ceiling=cap,
        source=digest(lineage.LINE),
        new_population=witness(),
        current_ceiling_is_upper_bound=True,
        assumptions="Illustrative complete independent pairs, no competing winner, all protected starts won by KEEP, no other gates. One useful candidate of five. Neither I-10 nor C0 supplies these rates.",
        goal=0.85,
        scenarios=[
            dict(rescue=g, lost=l, protected_loss=q, **solve(g, l, q, cap))
            for g, l, q in product((0.25, 0.30), (0.10, 0.05, 0.025), (0.0, 0.01))
        ],
        enrolled=0,
        training=False,
        confirmation=False,
        qualification=False,
        publication_probability=None,
    )


if __name__ == "__main__":
    report = build()
    if not OUTPUT.exists():
        sign(OUTPUT, report)
    check(signed(OUTPUT) == report, "Budget mismatch")
    print("Capacity only", report["ceiling"], report["new_population"], flush=True)
