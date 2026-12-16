"""Bind the complete historical exclusion chain to I-08, before reading outcomes."""

from collections import defaultdict
from dataclasses import asdict
import time
import cv2
import numpy as np

from training.revision_v2.replay import camera as rgb
from training.revision_v21.journal import consumed
from training.revision_v22.contracts import check, digest, serial, publish, load, Observation22
from training.revision_v22.registry import Source, envelope
from training.revision_v2.sensors import pickup_frame
from training.revision_v226_camera import sources as previous
from training.revision_v226_camera.readout import sign, signed
from . import registration as reg

LINE = reg.REPORT / "lineage.json"


def initial(folder):
    # Request only the pre-motion fields from the lossless robot stream.
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        return Observation22(
            rgb(folder / "start-workspace.png"),
            rgb(folder / "start-wrist.png"),
            z["initial"],
            z["rest"],
            0,
            0,
        )


def source(row):
    folder = reg.STORE / row["slot"]
    check(consumed(folder, row, digest(reg.SIGN)), "Missing or unsealed assigned start")
    seal = load(folder / "seal.json")
    check(set(seal) | {"seal.json"} == {p.name for p in folder.iterdir()}, "Changed trace roster")
    check(
        {
            "start-workspace.png",
            "start-wrist.png",
            "motion.npz",
            "outcome.json",
            "motor.bin",
            "readback.bin",
            "issued.bin",
            "timing.json",
            "images.npz",
            "command.json",
        }
        <= set(seal),
        "Missing trace",
    )
    obs = initial(folder)
    center, axis = pickup_frame(obs.workspace, obs.wrist, obs.history[-1])
    location = [
        1000 * float(center[0]),
        1000 * float(center[1]),
        float(np.rad2deg(np.arctan2(axis[1], axis[0]))),
    ]
    gray = cv2.resize(
        cv2.cvtColor(obs.workspace[260:620, 260:620], cv2.COLOR_RGB2GRAY),
        (9, 8),
        interpolation=cv2.INTER_AREA,
    )
    sketch = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "little")
    # The source state means a complete sensor recording. Actor exits are read only at scoring.
    stamp = load(folder / "started.json")["started_ns"]
    finished = load(folder / "outcome.json")["finished"]
    return (
        Source(
            row["slot"],
            "complete",
            stamp,
            finished,
            digest(folder / "seal.json"),
            (seal["start-workspace.png"],),
            (sketch,),
        ),
        location,
    )


def population(rows, book):
    check(set(book.slots) == {p.name for p in reg.STORE.iterdir()}, "Changed population")
    readings = defaultdict(list)
    records = []
    previous_time = book.stamp
    deadline = book.stamp + load(reg.PLAN)["resources"]["deadline_s"] * 10**9
    for r in rows:
        item, xyz = source(r)
        check(previous_time < item.begun < item.finished < deadline, "Changed start sequence")
        records.append(item)
        readings[r["group"]].append(xyz)
        previous_time = item.finished
    return records, {k: np.median(v, axis=0).tolist() for k, v in readings.items()}


def distinct(pairs, centres):
    # Sensor-only adjudication including all I-03 sources, never the commanded jitter.
    previous.distinct(pairs, {**load(reg.camera.LOCK)["centres"], **centres})


def close():
    rows, b = reg.registered()
    actual, centres = population(rows, b)
    key = reg.camera.signer()
    records = []
    for src in actual:
        stamp = time.time_ns()
        sig = key.sign(envelope("source", b.plan, b.head, stamp, (src,)))
        b.ingest(src, stamp, sig)
        records.append(dict(source=asdict(src), stamp=stamp, signature=sig.hex()))
    pairs = sorted(b.review)
    resolution = None
    if pairs:
        distinct(pairs, centres)
        stamp = time.time_ns()
        sig = key.sign(
            serial(
                dict(
                    schema="rw22-v1",
                    kind="distinct",
                    plan=b.plan,
                    parent=b.head,
                    issued=stamp,
                    pairs=pairs,
                )
            )
        )
        b.clear_distinct(stamp, sig)
        resolution = dict(stamp=stamp, signature=sig.hex())
    b.freeze(b.head)
    body = dict(
        allocation=digest(reg.SIGN),
        head=b.head,
        records=records,
        centres=centres,
        pairs=pairs,
        distinct=resolution,
    )
    publish(reg.LOCK, dict(body, signature=key.sign(serial(body)).hex()))
    sign(
        LINE,
        dict(
            head=b.head,
            previous=b.previous,
            authority=digest(reg.SIGN),
            slots=len(rows),
            retired=len(b.parents),
            duplicate_review=len(pairs),
            source=digest(reg.LOCK),
            use="screen",
            role=reg.ROLE,
            code=digest(reg.DIR / "sources.py"),
            stamp=time.time_ns(),
        ),
    )
    print("Source commitment", len(records), len(pairs), b.head, flush=True)


def authorized(deep=False):
    rows, _ = reg.registered()
    b = reg.prov._book(reg.NAME, rows, reg.history(), reg.REPORT)
    pin = signed(LINE)
    check(
        pin["head"] == b.head
        and pin["previous"] == b.previous
        and pin["retired"] == len(b.parents) == 2
        and pin["slots"] == len(rows) == 112
        and pin["authority"] == digest(reg.SIGN)
        and pin["source"] == digest(reg.LOCK)
        and pin["code"] == digest(reg.DIR / "sources.py"),
        "Changed source binding",
    )
    approved = b.authorize(
        reg.ROLE, "screen", "route", [r["slot"] for r in rows], cycle=reg.NAME, expected=b.head
    )
    if deep:
        items, centres = population(rows, b)
        check(items == list(approved) and centres == load(reg.LOCK)["centres"], "Sensor drift")
        distinct(load(reg.LOCK)["pairs"], centres)
    return rows, b


if __name__ == "__main__":
    close()
