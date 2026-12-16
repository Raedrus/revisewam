"""I-08 interrupted census. Data from an unsealed start cannot support a measured effect."""

import time, sys
from dataclasses import asdict
from training.revision_v22.registry import envelope
from training.revision_v22.controller import pack
from training.revision_v226_transfer import protocol as old
from collections import defaultdict
import cv2
import numpy as np
from training.revision_v2.sensors import pickup_frame
from training.revision_v22.registry import Source
from training.revision_v22.contracts import check, digest, load, publish, serial
from training.revision_v226_camera.readout import sign, signed
from . import registration as reg, sources, recover, before

LINE = sources.LINE


def readable(item):
    return {"start-workspace.png", "start-wrist.png", "motion.npz"}.issubset(item["files"])


def incident(i, r, item):
    path = recover.LEDGER / f"{i:03d}.json"
    folder = reg.STORE / r["slot"]
    check(
        signed(path) == item
        and item["files"] == recover.seal_files(folder)
        and item["slot"] == r["slot"]
        and item["retry"] is False
        and item["completed"] is False,
        "Changed interrupted slot",
    )
    start = load(folder / "started.json")
    location = None
    views = sketches = ()
    if readable(item):
        view = sources.initial(folder)
        ctr, axis = pickup_frame(view.workspace, view.wrist, view.history[-1])
        location = [
            1000 * float(ctr[0]),
            1000 * float(ctr[1]),
            float(np.rad2deg(np.arctan2(axis[1], axis[0]))),
        ]
        pix = cv2.resize(
            cv2.cvtColor(view.workspace[260:620, 260:620], cv2.COLOR_RGB2GRAY),
            (9, 8),
            interpolation=cv2.INTER_AREA,
        )
        views = (item["files"]["start-workspace.png"],)
        sketches = (int.from_bytes(np.packbits(pix[:, 1:] > pix[:, :-1]).tobytes(), "little"),)
    return (
        Source(
            r["slot"],
            "interrupted",
            start["started_ns"],
            item["stamp"],
            digest(path),
            views,
            sketches,
        ),
        location,
    )


def population(rows, book):
    check({p.name for p in reg.STORE.iterdir()} == set(book.slots), "Unaccounted slot")
    missing = recover.recorded(rows)
    check(40 in missing, "Missing interruption")
    groups = defaultdict(list)
    earlier = book.stamp
    records = []
    for i, r in enumerate(rows):
        src, xyz = incident(i, r, missing[i]) if i in missing else sources.source(r)
        check(
            earlier
            < src.begun
            < src.finished
            < book.stamp + 10**9 * load(reg.PLAN)["resources"]["deadline_s"],
            "Outside locked time",
        )
        earlier = src.finished
        if xyz is not None:
            groups[r["group"]].append(xyz)
        records.append(src)
    check(len(groups) == 2, "Missing parent")
    return records, {k: np.median(v, axis=0).tolist() for k, v in groups.items()}


def distinct(pairs, centres):
    sources.distinct(pairs, centres)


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
            interrupted=sorted(recover.recorded(rows)),
            verdict="INCOMPLETE",
            source=digest(reg.LOCK),
            use="screen",
            role=reg.ROLE,
            code=digest(reg.DIR / "continuation.py"),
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
        and pin["code"] == digest(reg.DIR / "continuation.py"),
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


def run(again=False):
    cfg = before.verified()
    rows, _ = authorized(deep=True)
    records = []
    missing = recover.recorded(rows)
    with old.process("sense", gpu=True) as sensor, before.worker(tuple(before.payloads())) as read:
        check(sensor.recv_bytes(64).decode() == cfg["scope"]["engine"], "Changed sensor projection")
        for i, r in enumerate(rows):
            if i in missing and not readable(missing[i]):
                records.append(
                    dict(
                        slot=r["slot"],
                        observation=None,
                        prefix=digest(b""),
                        goals=[],
                        forecast=old.cache(before.OUTPUT / r["slot"], b""),
                        known=False,
                    )
                )
                continue
            o = sources.initial(reg.STORE / r["slot"])
            sensor.send_bytes(pack(o))
            answer = sensor.recv_bytes(32 + old.N * 4)
            image = sensor.recv_bytes(old.STATION * 4)
            check(answer[:32].hex() == o.key() and len(image) == old.STATION * 4, "Changed reset")
            # No station image, label, actual goal, parent or layout crosses into the grip readout.
            prefix = answer[32:]
            raw = b""
            if prefix:
                _, goals, _ = old.unpack_prefix(prefix)
                raw = before.get(read, prefix).tobytes()
            records.append(
                dict(
                    slot=r["slot"],
                    observation=o.key(),
                    prefix=digest(prefix),
                    goals=[goal.tobytes().hex() for goal in goals] if prefix else [],
                    forecast=old.cache(before.OUTPUT / r["slot"], raw),
                    known=bool(prefix),
                )
            )
            if (i + 1) % 14 == 0:
                print("Forecasted", i + 1, flush=True)
        sensor.send_bytes(b"")
    if not again:
        sign(
            before.FILE,
            dict(
                precedent=digest(sources.LINE),
                scope=digest(before.SCOPE),
                records=records,
                stamp=time.time_ns(),
            ),
        )
    result, values = before.locked(rows)
    check(result["records"] == records, "Prediction drift")
    available = [y for y in values if y is not None]
    if available:
        check(
            np.ptp(np.stack(available)[:, :, :, 0], axis=0).max() == 0.0,
            "Command forecaster is scene-dependent",
        )
    print("Locked", len(records), "usable", len(available), digest(before.FILE), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["close"]:
        close()
    else:
        run()
