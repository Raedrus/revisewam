"""Post hoc failure localization using only recorded cameras and joints.

The unmodified arrival predicate remains authoritative. This module has no control,
model, acquisition, eligibility, reclassification or simulator-state interface.
"""

from collections import Counter
import cv2
import numpy as np

from training.revision_v2.handoff import centre, arrival
from training.revision_v2.replay import camera, unpack
from training.revision_v2.sensors import wrist_camera, workspace_camera, tip_pose, finger_gap_m
from training.revision_v22.contracts import check, digest, load, verify
from training.revision_v226_camera.readout import signed, sign
from . import observe, registration as r, analysis

FILE = r.REPORT / "handoff-audit.json"


def fit(rgb, q):
    """Expose the first unsatisfied check in the original endpoint-span calculation."""
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (12, 60, 85), (20, 255, 255))
    segments, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    data = dict(components=len(segments), mask_pixels=int(np.count_nonzero(mask)))
    if not segments:
        return "no_contour", data
    c = max(segments, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    data.update(area=cv2.contourArea(c), box=[x, y, w, h])
    if data["area"] < 300:
        return "small_area", data
    if min(x, y) <= 0 or x + w >= 1280 or y + h >= 960:
        return "touches_frame", data
    tip, rotation, _ = tip_pose(q)
    lens = wrist_camera(workspace_camera(1280, 960), q)

    def span(depth):
        a = lens.on_plane([x + w / 2, y], tip[2] + depth + 0.006)
        b = lens.on_plane([x + w / 2, y + h - 1], tip[2] + depth - 0.006)
        return float((b - a) @ rotation[:, 0])

    a = span(0.0)
    diff = span(0.01) - a
    if abs(diff) < 1e-8:
        return "degenerate_span", data
    dz = (0.09 - a) * 0.01 / diff
    data["inferred_vertical_mm"] = 1000 * dz
    return ("below_fit_range" if dz < -0.020 else "above_fit_range" if dz > 0.010 else "fit"), data


def audit(row, obs):
    check(obs["slot"] == row["slot"], "Wrong slot")
    if not obs["hand"]:
        return dict(slot=row["slot"], status=obs["status"], fit="not_attempted")
    f = r.STORE / row["slot"]
    check(digest(f / "seal.json") == obs["source"], "Unknown source")
    seal = load(f / "seal.json")
    verify(f, {k: seal[k] for k in ("arrival-wrist.png", "motion.npz", "outcome.json")})
    m = unpack(f / "motion.npz")
    b = load(f / "outcome.json")["boundaries"]
    q = m["q"][b["arrival"]]
    rgb = camera(f / "arrival-wrist.png")
    reason, stats = fit(rgb, q)
    ok = arrival(rgb, q)
    check(
        (centre(rgb, q) is not None) == (reason == "fit")
        and ok is obs["hand"]["gate"]
        and (ok is None) == (obs["status"] == "sensor_fault")
        and (ok is True) == obs["accepted"],
        "Disagreement with original arrival gate",
    )
    optical = obs["hand"]["optical"]
    return dict(
        slot=row["slot"],
        status=obs["status"],
        fit=reason,
        details=stats,
        gate=ok,
        lift_gap_mm=1000 * float(finger_gap_m(m["q"][b["lift"]])),
        arrival_gap_mm=1000 * float(finger_gap_m(q)),
        optical=optical is not None,
        reference_reason=obs["hand"]["reason"],
        pitch_deg=obs["hand"]["pitch"],
        longitudinal_mm=optical["centre_mm"][0] if optical is not None else None,
    )


def summarize(entries):
    group = [t for t in entries if t["status"] == "sensor_fault"]

    def extent(values):
        return [float(q) for q in np.percentile(values, [0, 50, 100])] if values else None

    return dict(
        n=len(entries),
        fit=dict(Counter(t["fit"] for t in entries)),
        faults=len(group),
        lift_gap_mm=extent([t["lift_gap_mm"] for t in group]),
        arrival_gap_mm=extent([t["arrival_gap_mm"] for t in group]),
        inside_gap=sum(18 <= t["arrival_gap_mm"] <= 30 for t in group),
        reference_count=sum(t["optical"] for t in group),
        reference_reasons=dict(Counter(t["reference_reason"] or "resolved" for t in group)),
        inferred_vertical_mm=extent(
            [
                t["details"]["inferred_vertical_mm"]
                for t in group
                if "inferred_vertical_mm" in t["details"]
            ]
        ),
    )


def build():
    decision = signed(analysis.FILE)
    check(
        decision["observations"] == digest(observe.FILE) and decision["disposition"] == "KEEP",
        "After lock only",
    )
    obs = signed(observe.FILE)["records"]
    rows = load(r.REG)["rows"]
    records = [audit(q, o) for q, o in zip(rows, obs, strict=True)]
    return dict(
        source=digest(observe.FILE),
        decision=digest(analysis.FILE),
        records=records,
        status="Post hoc descriptive localization only. No change to the handoff gate or study outcomes. Ranges are minimum, median and maximum for unresolved handoffs.",
        all=summarize(records),
        by={
            k: {
                label: summarize(
                    [v for q, v in zip(rows, records, strict=True) if str(q[k]) == label]
                )
                for label in sorted({str(q[k]) for q in rows})
            }
            for k in ("mode", "layout", "goal", "ordinal")
        },
    )


if __name__ == "__main__":
    out = build()
    if not FILE.exists():
        sign(FILE, out)
    check(out == signed(FILE), "Different reconstruction")
    print(out["all"])
