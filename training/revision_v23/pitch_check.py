"""Descriptive pinhole check after C0. No model fitting, rendered pixels or policy outputs."""

from itertools import product
import numpy as np
from training.revision_v2.sensors import tip_pose, workspace_camera, wrist_camera
from training.revision_v2.replay import unpack
from training.revision_v22.contracts import check, load, digest, verify
from training.revision_v226_camera.readout import signed, sign
from . import observe, registration as r, handoff_audit, optics

FILE = r.REPORT / "pitch-check.json"


def apparent(q, center, axis):
    """Apply the old horizontal-span equation to a projected nominal box."""
    tip, rot, _ = tip_pose(q)
    camera = wrist_camera(workspace_camera(1280, 960), q)
    hand = rot @ np.diag([1.0, -1.0, -1.0])
    yaw = np.array([-axis[1], axis[0], 0.0])
    side = yaw / np.linalg.norm(yaw)
    axes = np.column_stack([axis, side, np.cross(axis, side)])
    corners = np.asarray(list(product((-45, 45), (-12, 12), (-6, 6))), dtype=float)
    points = (corners @ axes.T + center) @ hand.T * 0.001 + tip
    uv = np.array([camera.project(v) for v in points])
    x = (uv[:, 0].min() + uv[:, 0].max()) / 2
    y0, y1 = uv[:, 1].min(), uv[:, 1].max()

    def span(h):
        a = camera.on_plane([x, y0], tip[2] + h + 0.006)
        b = camera.on_plane([x, y1], tip[2] + h - 0.006)
        return float((b - a) @ rot[:, 0])

    lo, hi = span(0.0), span(0.010)
    check(abs(hi - lo) >= 1e-8, "Degenerate")
    return 10.0 * (0.090 - lo) / (hi - lo)


def examine(t, h):
    check(t["slot"] == h["slot"], "Wrong row")
    key = t["slot"]
    data = dict(slot=key, accepted=t["accepted"])
    a = t["hand"]["optical"] if t["hand"] else None
    if not a or "inferred_vertical_mm" not in h["details"]:
        return dict(**data, measurement=None)
    folder = r.STORE / key
    check(digest(folder / "seal.json") == t["source"], "Broken history")
    files = load(folder / "seal.json")
    verify(folder, {k: files[k] for k in ("motion.npz", "outcome.json")})
    tick = load(folder / "outcome.json")["boundaries"]["arrival"]
    q = unpack(folder / "motion.npz")["q"][tick]
    axis = np.array(a["axis"])
    check(abs(np.linalg.norm(axis) - 1) < 1e-7, "Non-unit axis")
    flat = axis.copy()
    flat[2] = 0.0
    flat /= np.linalg.norm(flat)
    opposite = axis.copy()
    opposite[2] *= -1
    measures = {
        k: apparent(q, np.array(a["centre_mm"]), v)
        for k, v in (("measured_pitch", axis), ("flat", flat), ("opposite", opposite))
    }
    return dict(
        **data, measurement=dict(actual_span=h["details"]["inferred_vertical_mm"], **measures)
    )


def summary(items):
    records = [t["measurement"] for t in items if t["measurement"]]
    out = {}
    for k in ("measured_pitch", "flat", "opposite"):
        residual = np.array([t[k] - t["actual_span"] for t in records])
        out[k] = dict(
            mae_mm=float(np.mean(abs(residual))),
            median_absolute_mm=float(np.median(abs(residual))),
            below=sum(t[k] < -20 for t in records),
            above=sum(t[k] > 10 for t in records),
        )
    return dict(n=len(records), assigned=len(items), **out)


def build():
    a = signed(optics.FILE)
    check(a["handoff"] == digest(handoff_audit.FILE), "Different reference")
    h = signed(handoff_audit.FILE)
    check(h["source"] == digest(observe.FILE), "Observation drift")
    rows = [
        examine(t, v) for t, v in zip(signed(observe.FILE)["records"], h["records"], strict=True)
    ]
    reject = [t for t, v in zip(rows, h["records"], strict=True) if v["status"] == "sensor_fault"]
    return dict(
        source=digest(optics.FILE),
        cases=rows,
        accepted=summary([t for t in rows if t["accepted"]]),
        unresolved=summary(reject),
        scope="Post hoc geometric sensitivity. Compare inferred height from the actual wrist extent to the same span formula on projected corners at observed, zero and reversed pitch. Use the optical center and yaw in all three. Nominal rectangular tab, no bevels, roll, clipping or occlusion. Jointly observed optical inputs share the wrist view. No admission, deployment, training, thresholds or outcomes change.",
    )


if __name__ == "__main__":
    blob = build()
    if not FILE.exists():
        sign(FILE, blob)
    check(signed(FILE) == blob, "Changed projection")
    print(blob["accepted"], blob["unresolved"])
