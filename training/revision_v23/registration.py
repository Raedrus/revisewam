"""Fresh, disjoint intervention-test parents. Reserve the entire crossover at once."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import itertools, time, random
import numpy as np

from training.revision_v22.contracts import (
    ROOT,
    PANEL,
    check,
    digest,
    hashes,
    load,
    publish,
    serial,
    verify,
)
from training.revision_v22.registry import Allocation, Registry, envelope
from training.revision_v226 import (
    provenance as prov,
    role_budget as budget,
    capacity_witness as cap,
)
from training.revision_v226_camera import protocol as camera
from training.revision_v221b import screen as base
from handoff import check_v226_contrast as previous
from training.revision_v226_contrast import registration as old
from sim.revisewam_v23 import carrier

NAME = "v23-carrier"
PLAN = ROOT / "plans/revision-v23-carrier.json"
PIN = "292073f1afc267bf093b64928774a45487d1f82062c46b4de95864a9f3e4d9c2"
DIR = Path(__file__).resolve().parent
REPORT = ROOT / "reports/revision-v23-20261216"
OUT = ROOT / "outputs/revision-v23-20261216"
ARCHIVE = Path.home() / ".local/share/revisewam/v23-carrier-20261216"
STORE = ARCHIVE / "slots"
REG = REPORT / "assignments.json"
SIGN = REPORT / f"{NAME}-allocation.json"
LOCK = REPORT / f"{NAME}-sources.json"
ROLE = "intervention_test"


def config():
    cfg = load(PLAN)
    check(
        digest(PLAN) == PIN
        and not any(cfg["forbidden"].values())
        and cfg["id"] == NAME
        and cfg["previous"] == digest(previous.MANIFEST)
        and cfg["history"] == load(old.LOCK)["head"]
        and cfg["panel_mm"] == [[x.x, x.z] for x in PANEL]
        and cfg["bundle"] == base.identity()
        and cfg["stations"] == carrier.TRACKS
        and cfg["feeds"] == carrier.FEEDS
        and bool(carrier.design_checks()),
        "Unregistered design or actor",
    )
    return cfg


@lru_cache(maxsize=1)
def history():
    past = old.history()
    support = prov._book(old.NAME, load(old.REG)["rows"], past, old.REPORT)
    check(len(past) == 29 and support.head == config()["history"], "Missing I-10")
    return (*past, support)


def bindings():
    inherited = old.bindings()
    return {
        **inherited,
        **hashes(
            [
                PLAN,
                previous.MANIFEST,
                old.REG,
                old.SIGN,
                old.LOCK,
                ROOT / "sim/revisewam_v23/carrier.py",
                ROOT / "sim/revisewam_v23/__init__.py",
                ROOT / "sim/assets/panda.usd",
                old.REPORT / "readout.json",
                base.AUTH,
                base.ACTORS,
                base.BASELINE,
                ROOT / "reports/revision-v226-20261216/readiness.json",
                *[DIR / name for name in ("__init__.py", "registration.py", "capture.py")],
                *[
                    ROOT / name
                    for name in (
                        "training/revision_v221b/screen.py",
                        "training/revision_v22/reviewer.py",
                        "training/revision_v22/events.py",
                        "training/revision_v21/events.py",
                        "training/revision_v22/joint_audit.py",
                        "training/revision_v21/instrument.py",
                        "training/revision_v2/evaluate.py",
                        "training/fixture_seat_evaluation/terminal.py",
                        "training/revision_v21/inspector_rgb.py",
                        "training/revision_v22/clearance_replay.py",
                        "training/revision_v2/replay.py",
                    )
                ],
            ]
        ),
    }


def points(cfg):
    cohorts = prov.assignments()
    seen = cap._exclusions(cohorts)
    check(digest(serial(sorted(seen))) == cap.EXCLUSIONS_SHA, "Historical exclusion drift")
    extra = (
        load(camera.REG)["rows"]
        + load(old.old.old.REG)["rows"]
        + load(old.old.REG)["rows"]
        + load(old.REG)["rows"]
    )
    seen.update(tuple(r["jitter"]) for r in extra)
    groups = [*cohorts.values(), extra]
    early, later = budget._points(groups[:11]), budget._points(groups[11:])
    rng = random.Random(cfg["seed"])
    result = []
    for _ in range(100000):
        p = tuple(rng.randint(-v, v) for v in cap.LIMITS)
        delta = abs(early - p)
        if ((np.square(delta[:, :2]).sum(1) < 9000**2) & (delta[:, 2] < 10500)).any():
            continue
        if (abs(later - p).max(1) < budget.DIST).any() or tuple(
            v / budget.SCALE for v in p
        ) in seen:
            continue
        if any(np.max(abs(np.subtract(p, q))) < budget.DIST for q in result):
            continue
        result.append(p)
        if len(result) == cfg["parents"]:
            break
    check(len(result) == cfg["parents"] == 2, "No room for two disjoint groups")
    cap._verify(result, early.tolist(), later.tolist(), seen)
    return [[x / budget.SCALE for x in q] for q in result]


def assign(cfg):
    rng = random.Random(cfg["seed"] + 1)
    coords = points(cfg)
    rows = []
    for batch, layout in enumerate(cfg["batches"]):
        p = batch // 2
        jitter = coords[p]
        parent = digest(serial([NAME, jitter]))
        panel = list(itertools.product(tuple(carrier.FEEDS), range(7), range(2)))
        rng.shuffle(panel)
        for mode, command, repeat in panel:
            goal = cfg["panel_mm"][command]
            slot = digest(serial([NAME, parent, layout, mode, goal, repeat]))
            rows.append(
                dict(
                    slot=slot,
                    group=parent,
                    layout=layout,
                    jitter=jitter,
                    ordinal=p,
                    batch=batch,
                    mode=mode,
                    gap=carrier.FEEDS[mode],
                    arm="P1",
                    role=ROLE,
                    goal=goal,
                    repeat=repeat,
                )
            )
    check(
        len(rows) == len({r["slot"] for r in rows}) == cfg["slots"] == 168
        and cfg["batches"] == ["west", "east", "east", "west"],
        "Incomplete paired design",
    )
    return rows


def items(rows, bundle):
    return tuple(
        Allocation(
            r["slot"],
            r["group"],
            r["role"],
            "route",
            NAME,
            bundle,
            digest(serial(r["jitter"])),
        )
        for r in rows
    )


def register():
    previous.validate()
    cfg = config()
    verify(ROOT, load(base.AUTH)["sources"])
    check(not any(f.exists() for f in (REG, SIGN, LOCK, STORE)), "Single scope only")
    from training.revision_v226_redesign import protocol as predecessor

    predecessor.require_training()
    check(
        load(ROOT / "reports/revision-v226-20261216/readiness.json")["eligibility"] == "BLOCKED",
        "New qualification needs new registration",
    )
    import shutil

    lim = cfg["resources"]
    check(
        shutil.disk_usage(ARCHIVE).free
        > lim["disk_floor_bytes"] + cfg["slots"] * lim["estimated_max_per_attempt_bytes"]
        and shutil.disk_usage(OUT).free > lim["minimum_launch_disk_bytes"],
        "Storage budget unavailable",
    )
    rows = assign(cfg)
    prior = history()
    record = dict(rows=rows, bindings=bindings())
    bundle = digest(serial(record))
    slots = items(rows, bundle)
    stamp = time.time_ns()
    scope = digest(serial([digest(PLAN), digest(serial(rows))]))
    sig = camera.signer().sign(envelope("allocation", scope, cfg["history"], stamp, slots))
    book = Registry(
        bytes.fromhex(prov.PUBLIC), scope, cfg["history"], stamp, slots, sig, prior=prior
    )
    publish(REG, record)
    publish(
        SIGN,
        dict(
            cycle=NAME,
            scope=scope,
            plan=digest(PLAN),
            rows=digest(serial(rows)),
            bundle=bundle,
            public=prov.PUBLIC,
            created=stamp,
            signature=sig.hex(),
            parent=cfg["history"],
            root=book.root,
            allocations=[asdict(s) for s in slots],
        ),
    )
    print("Reserved", len(rows), book.root, flush=True)


def registered():
    cfg = config()
    a = load(SIGN)
    r = load(REG)
    verify(ROOT, load(base.AUTH)["sources"])
    rows = r["rows"]
    slots = items(rows, digest(REG))
    check(
        r["bindings"] == bindings()
        and a["plan"] == digest(PLAN)
        and rows == assign(cfg)
        and a["cycle"] == NAME
        and a["public"] == prov.PUBLIC
        and a["rows"] == digest(serial(rows))
        and a["parent"] == cfg["history"]
        and a["allocations"] == [asdict(s) for s in slots]
        and a["bundle"] == digest(REG)
        and a["scope"] == digest(serial([a["plan"], a["rows"]])),
        "Registration drift",
    )
    book = Registry(
        bytes.fromhex(prov.PUBLIC),
        a["scope"],
        a["parent"],
        a["created"],
        slots,
        bytes.fromhex(a["signature"]),
        prior=history(),
    )
    check(book.root == a["root"], "Allocation drift")
    return rows, book


if __name__ == "__main__":
    register()
