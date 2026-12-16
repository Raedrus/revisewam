"""Signed evaluation-only ledger. No learner reads control-stage or terminal metadata."""

from collections import defaultdict
from dataclasses import asdict
import time
import cv2
import numpy as np
from training.revision_v2.sensors import pickup_frame
from training.revision_v22.contracts import check, digest, load, publish, serial
from training.revision_v22.registry import Source, envelope
from training.revision_v226_support import sources as legacy
from training.revision_v226_camera.readout import sign, signed
from . import registration as reg, capture

LINE = reg.REPORT / "lineage.json"
TEST = reg.ROLE
COUNTS = {TEST: 168}


def recorded(row):
    return reg.STORE / row["slot"]


def source(i, row):
    f = recorded(row)
    h = capture.inspect(i, row)
    begin = load(f / "started.json")["started_ns"]
    if capture.incident(i).exists():
        d = signed(capture.incident(i))
        return Source(row["slot"], "interrupted", begin, d["stamp"], h, (), ()), None
    seal = load(f / "seal.json")
    check(
        set(seal) | {"seal.json"} == {p.name for p in f.iterdir()}
        and {
            "start-workspace.png",
            "start-wrist.png",
            "motion.npz",
            "command.json",
            "images.npz",
            "motor.bin",
            "outcome.json",
            "readback.bin",
            "issued.bin",
        }
        <= set(seal),
        "Unexpected trial files",
    )
    review = signed(capture.receipt(f, capture.BLIND))
    complete = signed(capture.receipt(f, capture.FINAL))
    check(
        begin < load(f / "outcome.json")["finished"] < review["stamp"] < complete["stamp"],
        "Invalid sensor timing",
    )
    # Only RGB and pre-motion robot fields for duplicate checks. Completion means the log was closed.
    obs = legacy.initial(f)
    xyz, axis = pickup_frame(obs.workspace, obs.wrist, obs.history[-1])
    center = [1000 * float(z) for z in xyz[:2]] + [float(np.rad2deg(np.arctan2(axis[1], axis[0])))]
    pixels = cv2.resize(
        cv2.cvtColor(obs.workspace[260:620, 260:620], cv2.COLOR_RGB2GRAY),
        (9, 8),
        interpolation=cv2.INTER_AREA,
    )
    sketch = int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "little")
    return (
        Source(
            row["slot"],
            "complete",
            begin,
            complete["stamp"],
            h,
            (seal["start-workspace.png"],),
            (sketch,),
        ),
        center,
    )


def census(rows, book):
    check({p.name for p in reg.STORE.iterdir()} == set(book.slots), "Wrong charged population")
    end = book.stamp + load(reg.PLAN)["resources"]["deadline_s"] * 10**9
    last = book.stamp
    readings = defaultdict(list)
    records = []
    for i, r in enumerate(rows):
        src, loc = source(i, r)
        check(last < src.begun < src.finished < end, "Out-of-order acquisition or expired lease")
        last = src.finished
        records.append(src)
        if loc is not None:
            readings[r["group"]].append(loc)
    check(len(readings) == 2, "Missing entire parent")
    return records, {k: np.median(v, axis=0).tolist() for k, v in readings.items()}


def distinct(pairs, centres):
    legacy.distinct(
        pairs,
        {
            **load(reg.old.old.old.LOCK)["centres"],
            **load(reg.old.old.LOCK)["centres"],
            **load(reg.old.LOCK)["centres"],
            **centres,
        },
    )


def close():
    from .protocol import bound

    bound()
    rows, b = reg.registered()
    actual, centres = census(rows, b)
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
    old = list(reg.prov.assignments().values())
    early = reg.budget._points(old[:11])
    recent = reg.budget._points(
        [
            *old[11:],
            load(reg.camera.REG)["rows"],
            load(reg.old.old.old.REG)["rows"],
            load(reg.old.old.REG)["rows"],
            load(reg.old.REG)["rows"],
            rows,
        ]
    )
    check(len(early) == 46 and len(recent) == 103, "Missing historical assignment")
    sign(
        LINE,
        dict(
            head=b.head,
            receipts={
                r["slot"]: digest(capture.receipt(recorded(r), capture.FINAL))
                for i, r in enumerate(rows)
                if actual[i].state == "complete"
            },
            previous=b.previous,
            authority=digest(reg.SIGN),
            source=digest(reg.LOCK),
            slots=len(rows),
            retired=len(b.parents),
            remaining=reg.budget.geometric_bound(early, recent),
            duplicate_review=len(pairs),
            interrupted=[i for i, x in enumerate(actual) if x.state == "interrupted"],
            code=digest(reg.DIR / "lineage.py"),
            stamp=time.time_ns(),
        ),
    )
    print("Bound draws", len(b.parents), len(b.sources), len(pairs), b.head, flush=True)


def authorize(book, rows, role):
    check(role in COUNTS, "Unregistered use")
    wanted = [r for r in rows if r["role"] == role]
    use, lane = ("screen", "route")
    ok = book.authorize(
        role, use, lane, [r["slot"] for r in wanted], cycle=reg.NAME, expected=book.head
    )
    check(len(ok) == COUNTS[role], "Incomplete role")
    return wanted


def opened(role, deep=False):
    rows, _ = reg.registered()
    b = reg.prov._book(reg.NAME, rows, reg.history(), reg.REPORT)
    record = signed(LINE)
    check(
        record["head"] == b.head
        and record["previous"] == b.previous
        and record["retired"] == 2
        and record["source"] == digest(reg.LOCK)
        and record["authority"] == digest(reg.SIGN)
        and record["slots"] == 168
        and record["code"] == digest(reg.DIR / "lineage.py"),
        "Unbound book",
    )
    if deep:
        items, centres = census(rows, b)
        check(
            items == [b.sources[r["slot"]] for r in rows] and centres == load(reg.LOCK)["centres"],
            "Sensor drift",
        )
        distinct(load(reg.LOCK)["pairs"], centres)
    allowed = authorize(b, rows, role)
    for r in allowed:
        f = recorded(r)
        src = b.sources[r["slot"]]
        if src.state == "complete":
            check(
                digest(f / "seal.json") == src.payload
                and record["receipts"][r["slot"]] == digest(capture.receipt(f, capture.FINAL)),
                "Receipt drift",
            )
    return allowed, b


if __name__ == "__main__":
    close()
