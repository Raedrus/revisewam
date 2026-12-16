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
from handoff import check_v226_support as previous
from training.revision_v226_support import registration as old, capture as tracker

NAME = "v226-redesign"
PLAN = ROOT / "plans/revision-v226-redesign.json"
PIN = "ce99d3091ea79a585cf6fc0e190229a53ba08d650b16e665019520c1b457b5e6"
DIR = Path(__file__).resolve().parent
REPORT = ROOT / "reports/revision-v226-redesign-20261216"
OUT = ROOT / "outputs/revision-v226-redesign-20261216"
STORE = OUT / "slots"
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
        and cfg["bundle"] == base.identity(),
        "Unregistered design or actor",
    )
    return cfg


@lru_cache(maxsize=1)
def history():
    past = old.history()
    support = prov._book(old.NAME, load(old.REG)["rows"], past, old.REPORT)
    check(len(past) == 27 and support.head == config()["history"], "Missing I-08")
    return (*past, support)


def bindings():
    return hashes(
        [
            PLAN,
            previous.MANIFEST,
            camera.LOCK,
            old.LOCK,
            old.REG,
            old.DIR / "capture.py",
            old.DIR / "motors.py",
            old.DIR / "sources.py",
            camera.REG,
            base.AUTH,
            base.ACTORS,
            base.BASELINE,
            ROOT / "REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md",
            ROOT / "REVISEWAM_2_2_6_INTEGRATION_PLAN.md",
            *[DIR / x for x in ("__init__.py", "registration.py", "capture.py")],
            *[
                ROOT / x
                for x in (
                    "sim/revisewam_v2/preparation.py",
                    "sim/revisewam_v2/scene.py",
                    "sim/revisewam_v22/readback.py",
                    "sim/rack_scene.py",
                    "sim/scene.py",
                    "sim/cameras.py",
                    "sim/wrist_mount.py",
                    "training/revision_v2/collect.py",
                    "training/revision_v2/actuator.py",
                    "training/revision_v2/handoff.py",
                    "training/revision_v2/matching.py",
                    "training/revision_v2/sensors.py",
                    "training/revision_v2/feedback.py",
                    "training/revision_v21/executor.py",
                    "training/revision_v21/record.py",
                    "training/revision_v21/journal.py",
                    "training/revision_v21/contrast_collect.py",
                    "training/revision_v21/hold_reference.py",
                    "training/revision_v21/motor_worker.py",
                    "training/revision_v22/registry.py",
                    "training/revision_v22/response.py",
                    "training/revision_v221b/screen.py",
                    "training/revision_v225/practice.py",
                    "training/revision_v226_camera/protocol.py",
                )
            ],
        ]
    )


def points(cfg):
    cohorts = prov.assignments()
    seen = cap._exclusions(cohorts)
    check(digest(serial(sorted(seen))) == cap.EXCLUSIONS_SHA, "Historical exclusion drift")
    extra = load(camera.REG)["rows"] + load(old.REG)["rows"]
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
    check(len(result) == cfg["parents"] == 8, "No room for eight disjoint groups")
    cap._verify(result, early.tolist(), later.tolist(), seen)
    return [[x / budget.SCALE for x in q] for q in result]


def assign(cfg):
    points_mm = points(cfg)
    rng = random.Random(cfg["seed"] + 1)
    rows = []

    def append(i, batch, action, take):
        jitter = points_mm[i]
        group = digest(serial([NAME, jitter]))
        goal = cfg["panel_mm"][action]
        layout = cfg["batches"][batch]
        mode = "flat2" if take == "S" else "free"
        slot = digest(serial([NAME, group, layout, goal, take]))
        rows.append(
            dict(
                slot=slot,
                group=group,
                ordinal=i,
                batch=batch,
                layout=layout,
                mode=mode,
                gap=None,
                jitter=jitter,
                role="A_fit" if not batch else ROLE,
                goal=goal,
                take=take,
                arm="P1",
            )
        )

    fitting = list(itertools.product(range(4), range(7), ("F0", "F1", "S")))
    rng.shuffle(fitting)
    for i, a, take in fitting:
        append(i, 0, a, take)
    for batch in range(1, 5):
        first = 4 if batch <= 2 else 6
        test = list(itertools.product(range(first, first + 2), range(7), ("F0", "S")))
        rng.shuffle(test)
        for i, a, take in test:
            append(i, batch, a, take)
    check(
        len(rows) == len({r["slot"] for r in rows}) == cfg["slots"] == 196
        and [sum(r["batch"] == b for r in rows) for b in range(5)] == cfg["sizes"],
        "Incomplete assignment",
    )
    check(
        {r["group"] for r in rows[:84]}.isdisjoint({r["group"] for r in rows[84:]}),
        "Shared parents",
    )
    return rows


def items(rows, bundle):
    return tuple(
        Allocation(
            r["slot"],
            r["group"],
            r["role"],
            "pickup" if r["role"] == "A_fit" else "route",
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
