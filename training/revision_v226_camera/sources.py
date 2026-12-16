"""Reconstruct and authenticate the stationary sources without importing the simulator."""

from collections import defaultdict
from dataclasses import asdict
import time

import cv2
import numpy as np

from training.revision_v22.contracts import (
    Observation22,
    check,
    load,
    digest,
    publish,
    serial,
    verify,
)
from training.revision_v22.registry import Source, envelope
from training.revision_v226 import provenance as prov
from training.revision_v226.boundary import localize
from .protocol import NAME, PLAN, REPORT, STORE, REG, SIGN, LOCK, signer, registered, history


def read(slot, i):
    folder = STORE / slot
    record = load(folder / "robot.json")

    def rgb(k):
        image = cv2.imread(str(folder / f"{i}-{k}.png"), cv2.IMREAD_UNCHANGED)
        check(
            image is not None and image.shape == (960, 1280, 3) and image.dtype == np.uint8,
            "Camera shape",
        )
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    obs = Observation22(
        rgb("workspace"),
        rgb("wrist"),
        np.array(record["history"], np.float32),
        np.array(record["previous"], np.float32),
        0,
        0,
    )
    check(obs.key() == record["keys"][str(i)], "Corrupt image or robot history")
    return obs


def inspect(slot):
    folder = STORE / slot
    seal = load(folder / "seal.json")
    start = load(folder / "started.json")
    files = {"started.json", "robot.json"} | {
        f"{i}-{camera}.png" for i in range(3) for camera in ("workspace", "wrist")
    }
    check(
        start["slot"] == slot
        and start["allocation"] == digest(SIGN)
        and set(seal["files"]) == files
        and {p.name for p in folder.iterdir()} == files | {"seal.json"},
        "Changed slot contents",
    )
    verify(folder, seal["files"])
    sketches = []
    locations = []
    for i in range(3):
        obs = read(slot, i)
        crop = obs.workspace[260:620, 260:620]
        gray = cv2.resize(
            cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA
        )
        sketches.append(int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "little"))
        try:
            pickup = localize(obs)
        except ValueError:
            continue
        locations.append(
            [
                1000 * pickup.center[0],
                1000 * pickup.center[1],
                float(np.rad2deg(np.arctan2(pickup.axis[1], pickup.axis[0]))),
            ]
        )
    views = tuple(seal["files"][f"{i}-workspace.png"] for i in range(3))
    return (
        Source(
            slot,
            "complete",
            start["begun"],
            seal["finished"],
            digest(folder / "seal.json"),
            views,
            tuple(sketches),
        ),
        locations,
    )


def population(rows, book):
    check({p.name for p in STORE.iterdir()} == set(book.slots), "Partial or extended population")
    points = defaultdict(list)
    previous = book.stamp
    records = []
    for row in rows:
        src, loc = inspect(row["slot"])
        check(
            previous
            < src.begun
            < src.finished
            < book.stamp + 10**9 * load(PLAN)["deadline_s_after_registration"],
            "Time or reset order changed",
        )
        records.append(src)
        previous = src.finished
        points[row["group"]].extend(loc)
    check(all(points.values()), "No measured parent centre for duplicate review")
    return records, {k: np.median(v, axis=0).tolist() for k, v in points.items()}


def distinct(pairs, centres):
    old = dict(centres)
    for version, _, cycle in prov.COHORTS:
        folder = prov.report(version if version in ("223", "224", "225") else "22-release")
        old.update(load(folder / f"{cycle}-sources.json")["centres"])
    for a, b in pairs:
        diff = np.subtract(old[a], old[b])
        check(
            np.linalg.norm(diff[:2]) >= 0.3 or abs(diff[2]) >= 0.35, "Indistinguishable RGB reset"
        )


def close():
    rows, b = registered()
    sources, centres = population(rows, b)
    key = signer()
    records = []
    for src in sources:
        stamp = time.time_ns()
        signature = key.sign(envelope("source", b.plan, b.head, stamp, (src,)))
        b.ingest(src, stamp, signature)
        records.append(dict(source=asdict(src), stamp=stamp, signature=signature.hex()))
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
        allocation=digest(SIGN),
        head=b.head,
        records=records,
        centres=centres,
        pairs=pairs,
        distinct=resolution,
    )
    publish(LOCK, dict(body, signature=key.sign(serial(body)).hex()))
    print("Source population sealed", len(b.sources), "slots", len(pairs), "reviewed pairs", b.head)


def authorized(*, full=True):
    rows, _ = registered()
    book = prov._book(NAME, rows, history(), REPORT)
    record = load(LOCK)
    sources = book.authorize(
        "intervention_test",
        "screen",
        "route",
        [r["slot"] for r in rows],
        cycle=NAME,
        expected=record["head"],
    )
    if full:
        checked, centres = population(rows, book)
        check(
            list(sources) == checked and centres == record["centres"], "Invalid recovered payload"
        )
        distinct(record["pairs"], centres)
    return rows, book


if __name__ == "__main__":
    cv2.setNumThreads(1)
    close()
