"""Camera-only corroboration after C0 disposition. The extra audit camera has no control path."""

from collections import Counter
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from training.revision_v21.handoff import location, gate
from training.revision_v22.contracts import check, digest, load, verify
from training.revision_v226_camera.readout import signed, sign
from . import registration as r, handoff_audit as failure, observe, analysis

FILE = r.REPORT / "optical-alignment.json"


def row(t, h):
    check(t["slot"] == h["slot"], "Changed optical source")
    fields = dict(
        slot=t["slot"],
        group=(
            "unresolved"
            if t["status"] == "sensor_fault"
            else "accepted" if t["accepted"] else "rejected" if t["hand"] else "no_arrival"
        ),
    )
    ref = t["hand"]["optical"] if t["hand"] is not None else None
    if ref is None:
        return dict(**fields, estimate=None)
    d = r.STORE / t["slot"]
    check(digest(d / "seal.json") == t["source"], "Sensor seal drift")
    seal = load(d / "seal.json")
    verify(d, {name: seal[name] for name in ("motion.npz", "outcome.json")})
    tick = load(d / "outcome.json")["boundaries"]["arrival"]
    q = unpack(d / "motion.npz")["q"][tick]
    x = location(q, ref["centre_mm"])
    radius = float(np.linalg.norm(ref["sensitivity_mm"]))
    inside = gate(q, x)
    test = (
        "outside"
        if not gate(q, max(0, x - radius))
        else "inside" if gate(q, x + radius) else "ambiguous"
    )
    span = h["details"].get("inferred_vertical_mm")
    return dict(
        **fields,
        estimate=dict(
            distance_mm=x,
            radius_mm=radius,
            nominal=inside,
            sensitive=test,
            abs_pitch_deg=abs(t["hand"]["pitch"]),
            z_mm=ref["centre_mm"][2],
            tip_height_mm=1000 * float(tip_pose(q)[0][2]),
            span_minus_optical_mm=None if span is None else span - ref["centre_mm"][2],
        )
    )


def describe(items):
    values = [t["estimate"] for t in items if t["estimate"]]

    def summary(key):
        a = [t[key] for t in values if t[key] is not None]
        return np.percentile(a, [0, 50, 100]).tolist() if a else None

    return dict(
        n=len(items),
        resolved=len(values),
        inside=sum(t["nominal"] for t in values),
        sensitive=dict(Counter(t["sensitive"] for t in values)),
        **{k: summary(k) for k in ["distance_mm", "abs_pitch_deg", "z_mm", "span_minus_optical_mm"]}
    )


def build():
    sensor = signed(analysis.FILE)
    h = signed(failure.FILE)
    check(
        h["decision"] == digest(analysis.FILE)
        and sensor["disposition"] == "KEEP"
        and h["source"] == digest(observe.FILE),
        "Readout missing",
    )
    obs = signed(observe.FILE)["records"]
    rows = load(r.REG)["rows"]
    items = [row(t, a) for t, a in zip(obs, h["records"], strict=True)]
    return dict(
        handoff=digest(failure.FILE),
        algorithm=digest(r.ROOT / "training/revision_v21/handoff.py"),
        purpose="Post hoc camera geometry only. No possession labels or handoff qualification. Sensitivity radii are local perturbations, not confidence bounds. No changes to decisions, outcomes or eligibility.",
        records=items,
        by={
            g: {
                f: describe(
                    [
                        t
                        for t, x in zip(items, rows, strict=True)
                        if t["group"] == g and (f == "all" or f == x["mode"])
                    ]
                )
                for f in ("all", "open", "g16", "g4")
            }
            for g in sorted({t["group"] for t in items})
        },
    )


if __name__ == "__main__":
    doc = build()
    if not FILE.exists():
        sign(FILE, doc)
    check(doc == signed(FILE), "Reconstruction drift")
    for g, v in doc["by"].items():
        print(g, v["all"], flush=True)
