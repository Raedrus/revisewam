"""Trusted host. Freeze the study and extend the signed identity chain before exposure."""

from dataclasses import asdict
from pathlib import Path
import time
import random

import numpy as np
from training.revision_v22.contracts import (
    ROOT,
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

NAME = "v226-camera"
PLAN = ROOT / "plans/revision-v226-camera.json"
DIR = Path(__file__).resolve().parent
REPORT = ROOT / "reports/revision-v226-camera-20261216"
OUT = ROOT / "outputs/revision-v226-camera-20261216"
STORE = OUT / "sensors"
REG = REPORT / "assignments.json"
SIGN = REPORT / (NAME + "-allocation.json")
LOCK = REPORT / (NAME + "-sources.json")
PARENT = ROOT / "reports/revision-v226-integration-20261216/manifest.json"


def code():
    return hashes(
        [
            PLAN,
            PARENT,
            DIR / "__init__.py",
            DIR / "protocol.py",
            DIR / "capture.py",
            ROOT / "REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md",
            ROOT / "REVISEWAM_2_2_6_INTEGRATION_PLAN.md",
            *(
                ROOT / "sim" / name
                for name in (
                    "scene.py",
                    "rack_scene.py",
                    "cameras.py",
                    "wrist_mount.py",
                    "revisewam_v2/preparation.py",
                    "revisewam_v2/scene.py",
                )
            ),
            ROOT / "training/revision_v22/registry.py",
            ROOT / "training/revision_v22/contracts.py",
            ROOT / "training/revision_v2/contracts.py",
        ]
    )


def history():
    cohorts = prov.assignments()
    books, _ = prov._chain(cohorts)
    return tuple(books.values())


def sample(cfg, cohorts):
    seen = cap._exclusions(cohorts)
    check(digest(serial(sorted(seen))) == cap.EXCLUSIONS_SHA, "Missing prior reset")
    groups = list(cohorts.values())
    early = budget._points(groups[:11])
    later = budget._points(groups[11:])
    points = []
    rng = random.Random(cfg["seed"])
    for trial in range(100000):
        q = tuple(rng.randint(-lim, lim) for lim in cap.LIMITS)
        delta = abs(early - q)
        if ((np.square(delta[:, :2]).sum(1) < 9000**2) & (delta[:, 2] < 10500)).any():
            continue
        if (abs(later - q).max(1) < budget.DIST).any():
            continue
        if tuple(x / budget.SCALE for x in q) in seen:
            continue
        if any(np.max(abs(np.subtract(q, p))) < budget.DIST for p in points):
            continue
        points.append(q)
        if len(points) == cfg["parents"]:
            break
    check(len(points) == 6, "Invalid parent budget")
    cap._verify(points, early.tolist(), later.tolist(), seen)
    rows = []
    for b, layout in enumerate(cfg["batches"]):
        i = 3 * (b // 2)
        for j in (range(i, i + 3) if b % 2 == 0 else range(i + 2, i - 1, -1)):
            jitter = [x / budget.SCALE for x in points[j]]
            group = digest(serial([NAME, jitter]))
            for mode in cfg["modes"][:: 1 if (j + b) % 2 == 0 else -1]:
                slot = digest(serial([group, layout, mode]))
                rows.append(
                    dict(
                        slot=slot,
                        group=group,
                        role="intervention_test",
                        batch=b,
                        layout=layout,
                        mode=mode,
                        gap=None,
                        jitter=jitter,
                    )
                )
    check(len(set(r["slot"] for r in rows)) == cfg["slots"] == 24, "Missing crossed cell")
    return rows


def signer():
    from training.revision_v22.release_ledger import private

    key = private()
    check(key.public_key().public_bytes_raw().hex() == prov.PUBLIC, "Unknown host signer")
    return key


def register():
    from handoff.check_v226_integration import validate

    validate()
    cfg = load(PLAN)
    check(cfg["id"] == NAME and not any(cfg["scope"].values()), "Scope")
    prior = history()
    rows = sample(cfg, prov.assignments())
    record = dict(rows=rows, bindings=code())
    bundle = digest(serial(record))
    items = tuple(
        Allocation(
            r["slot"], r["group"], r["role"], "route", NAME, bundle, digest(serial(r["jitter"]))
        )
        for r in rows
    )
    now = time.time_ns()
    scope = digest(serial([digest(PLAN), digest(serial(rows))]))
    sig = signer().sign(envelope("allocation", scope, prov.HEAD, now, items))
    book = Registry(bytes.fromhex(prov.PUBLIC), scope, prov.HEAD, now, items, sig, prior=prior)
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
            created=now,
            signature=sig.hex(),
            parent=prov.HEAD,
            root=book.root,
            allocations=[asdict(a) for a in items],
        ),
    )
    print("Registered", len(rows), book.root, flush=True)


def registered():
    z = load(REG)
    cfg = load(SIGN)
    rows = z["rows"]
    check(
        z["bindings"] == code()
        and digest(REG) == cfg["bundle"]
        and cfg["plan"] == digest(PLAN)
        and cfg["rows"] == digest(serial(rows))
        and cfg["cycle"] == NAME
        and cfg["public"] == prov.PUBLIC
        and cfg["scope"] == digest(serial([cfg["plan"], cfg["rows"]]))
        and rows == sample(load(PLAN), prov.assignments()),
        "Registration mismatch",
    )
    book = Registry(
        bytes.fromhex(prov.PUBLIC),
        cfg["scope"],
        prov.HEAD,
        cfg["created"],
        tuple(Allocation(**x) for x in cfg["allocations"]),
        bytes.fromhex(cfg["signature"]),
        prior=history(),
    )
    check(
        book.root == cfg["root"] and all(a.bundle == cfg["bundle"] for a in book.slots.values()),
        "Root mismatch",
    )
    return rows, book


if __name__ == "__main__":
    register()
