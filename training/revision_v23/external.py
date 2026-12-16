"""Host-only after scoring locks. Independent reporting and falsification, never eligibility."""

from collections import Counter
import numpy as np
from training.fixture_seat_evaluation.terminal import score_terminal
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose, finger_gap_m
from training.revision_v22.contracts import check, digest, load
from training.revision_v226_camera.readout import signed
from . import (
    registration as reg,
    capture,
    observe,
    motors,
    contrast,
    protocol as host,
    analysis,
    lineage,
)

FILE = reg.REPORT / "external-scores.json"


def grade(row, obs, trace):
    f = lineage.recorded(row)
    target = capture.receipt(f, capture.SINK)
    check(
        row["slot"] == obs["slot"] == trace["slot"] and trace["status"] == obs["status"],
        "Wrong physical assignment",
    )
    if obs["status"] == "interrupted":
        return dict(slot=f.name, scored=False, success=None, reason="interrupted")
    final = signed(capture.receipt(f, capture.FINAL))
    if obs["status"] != "withdrawn":
        check(
            not target.exists() and final["sink"] is None and trace["hold"] == 0, "Unexpected grade"
        )
        return dict(slot=f.name, scored=False, success=False, reason=obs["status"])
    check(
        final["sink"] == digest(target) and trace["hold"] == 45,
        "Missing settlement or changed snapshot",
    )
    dump = load(target)
    check(
        obs["source"] == dump["seal"] == digest(f / "seal.json")
        and final["blind"] == dump["blind"] == obs["blind"]
        and digest(f / "motion.npz") == load(f / "seal.json")["motion.npz"],
        "Snapshot detached",
    )
    q = np.asarray(dump["q"], np.float32)
    with np.load(f / "motion.npz", allow_pickle=False) as m:
        check(np.array_equal(m["q"][-1], q), "Different state")
    answer = score_terminal(
        dump["state"],
        envelope(dump["boxes"]),
        tip_z_m=float(tip_pose(q)[0][2]),
        finger_gap_m=finger_gap_m(q),
    )
    return dict(
        slot=f.name,
        scored=True,
        success=bool(answer["success"]),
        reason=answer["status"],
        checks={k: bool(v) for k, v in answer["checks"].items()},
        source=digest(target),
    )


def run(rows, book, replay=False):
    lock = signed(analysis.FILE)
    check(
        lock["scope"] == digest(host.SCOPE)
        and not lock["authorized"]
        and lock["disposition"] == "KEEP"
        and lock["motions"] == digest(motors.FILE)
        and lock["observations"] == digest(observe.FILE),
        "Refuse access before immutable sensor decision",
    )
    obs = signed(observe.FILE)["records"]
    motor = signed(motors.FILE)["entries"]
    cfg = reg.config()
    contrast.validate(rows, obs, cfg)
    answers = [grade(r, o, m) for r, o, m in zip(rows, obs, motor, strict=True)]

    def census(ids):
        ix = list(ids)
        return dict(
            assigned=len(ix),
            withdrawn=sum(answers[i]["scored"] for i in ix),
            seats=sum(answers[i]["success"] is True for i in ix),
            unknown=sum(answers[i]["success"] is None for i in ix),
            reasons=dict(Counter(answers[i]["reason"] for i in ix)),
            raw_false_seats=[
                i for i in ix if obs[i]["rgb"] == "s" and answers[i]["success"] is False
            ],
            raw_missed_seats=[
                i for i in ix if obs[i]["rgb"] == "m" and answers[i]["success"] is True
            ],
            uncalled_seats=[
                i for i in ix if obs[i]["rgb"] == "u" and answers[i]["success"] is True
            ],
            clear_without_seat=[
                i for i in ix if obs[i]["clear"] is True and answers[i]["success"] is False
            ],
            seat_without_clear=[
                i for i in ix if obs[i]["clear"] is not True and answers[i]["success"] is True
            ],
        )

    breakdown = {
        k: {
            v: census(i for i, r in enumerate(rows) if str(r[k]) == v)
            for v in sorted({str(r[k]) for r in rows})
        }
        for k in ("mode", "layout", "goal", "ordinal")
    }
    vals = [a["success"] for a in answers]
    align = lock["release"]["alignment"]
    body = dict(
        results=digest(analysis.FILE),
        total=census(range(len(rows))),
        records=answers,
        by=breakdown,
        full=contrast.menus(rows, obs, vals, align, cfg["panel_mm"]),
        historical=contrast.menus(rows, obs, vals, align, cfg["historical_mm"]),
        scope="Independent scores and contradiction checks only. No eligibility, training or model comparison.",
    )
    host.write(FILE, body, lock["stamp"], replay)
    print("Independent after-lock scores", body["total"]["seats"], len(rows), flush=True)
