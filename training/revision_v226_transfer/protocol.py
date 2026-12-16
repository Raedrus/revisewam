"""I-06 study registration and restricted acquisition host. No launch path to the simulator."""

from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
from training.revision_v2.replay import camera
from training.revision_v22.contracts import (
    ROOT,
    PANEL,
    Observation22,
    check,
    digest,
    hashes,
    load,
    serial,
    publish,
    verify,
)
from training.revision_v22.controller import pack
from training.revision_v226 import provenance as prov
from training.revision_v226_camera.readout import sign, signed
from .sense import N, STATION, unpack_prefix

DIR = Path(__file__).resolve().parent
PLAN = ROOT / "plans/revision-v226-transfer.json"
PIN = "132d6793a87fc02ed85e2dfd66653cdf763ad86230add15b7dc787dc180c524d"
REPORT = ROOT / "reports/revision-v226-transfer-20261216"
OUT = ROOT / "outputs/revision-v226-transfer-20261216"
PARENT = ROOT / "reports/revision-v226-camera-20261216/manifest.json"
OLD = ROOT / "reports/revision-v226-release-20261216"
AUTH = REPORT / "registration.json"
PREFIX = REPORT / "reset.json"
PRACTICE = prov.PRIOR / "practice.json"
GOALS = [[a.x, a.z] for a in PANEL]


def inputs():
    return hashes(
        [
            PLAN,
            PARENT,
            PRACTICE,
            DIR / "__init__.py",
            DIR / "protocol.py",
            DIR / "sense.py",
            ROOT / "REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md",
            ROOT / "REVISEWAM_2_2_6_INTEGRATION_PLAN.md",
            *(
                prov.PRIOR / ("index-" + role + ".json")
                for role in ("A_fit", "B_old_fit", "route_fit")
            ),
            prov.report("223") / "archive-manifest.json",
            prov.PRIOR / "practice-lock.json",
            *(
                ROOT / "training" / p
                for p in (
                    "revision_v224/worker.py",
                    "revision_v224/model.py",
                    "revision_v226/prediction.py",
                    "revision_v226/boundary.py",
                    "revision_v225/sensors.py",
                    "revision_v22/controller.py",
                    "revision_v2/features.py",
                    "revision_v21/views.py",
                )
            ),
        ]
    )


def census():
    from handoff.check_v226_camera import validate

    validate()
    check(
        digest(PLAN) == PIN
        and digest(PARENT) == load(PLAN)["parent"]
        and not any(load(PLAN)["scope"].values()),
        "Scope changed",
    )
    audit = prov.audit()
    cohorts = {}
    groups = set()
    for role, n in (("B_old_fit", 56), ("A_fit", 28), ("route_fit", 42)):
        path = prov.PRIOR / ("index-" + role + ".json")
        check(audit["practice"][role]["manifest"] == digest(path), "Unregistered role")
        records = sorted(load(path)["rows"], key=lambda a: a["slot"])
        parents = {r["parent"] for r in records}
        check(
            len(records) == n and not parents & groups and all(r["role"] == role for r in records),
            "Mixed roles",
        )
        cohorts[role] = records
        groups.update(parents)
    roster = load(prov.report("223") / "archive-manifest.json")["rows"]
    prior = {x["parent"] for x in roster}
    check(
        len(roster) == 42 and len(prior) == 3 and not groups & prior and len(groups) == 11,
        "Overlapping A basis",
    )
    check(
        [r["slot"] for r in cohorts["B_old_fit"]]
        == [r["slot"] for r in signed(OLD / "source.json")["inputs"]],
        "B identity",
    )
    return dict(
        files=inputs(),
        cohorts=cohorts,
        archive=digest(serial(roster)),
        legacy_head=audit["head"],
        budget=load(PLAN)["budget"],
        goals=GOALS,
        old_source=digest(OLD / "source.json"),
    )


def register():
    body = census()
    sign(AUTH, dict(stamp=time.time_ns(), **body))
    print("Bound old role books and I-05 weights", digest(AUTH), flush=True)


def registered(deep=False):
    body = signed(AUTH)
    t = body.pop("stamp")
    check(
        digest(PLAN) == PIN
        and body["files"] == inputs()
        and body["goals"] == GOALS
        and t > signed(OLD / "predictions.json")["stamp"],
        "Detached study",
    )
    if deep:
        check(body == census(), "Changed historical roles")
    return body["cohorts"]


def source(r, files):
    path = prov.OUT / "practice" / r["slot"]
    check(digest(path / "seal.json") == r["source"], "Unsigned execution")
    refs = load(path / "seal.json")
    verify(path, {name: refs[name] for name in files})
    return path


def start(r):
    folder = source(r, ("motion.npz", "start-workspace.png", "start-wrist.png"))
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        return Observation22(
            camera(folder / "start-workspace.png"),
            camera(folder / "start-wrist.png"),
            z["initial"],
            z["rest"],
            0,
            0,
        )


@contextmanager
def process(name, *, gpu=False):
    link, sock = Pipe()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    job = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_transfer." + name,
            str(sock.fileno()),
        ],
        cwd=ROOT,
        env=env,
        pass_fds=(sock.fileno(),),
    )
    sock.close()
    try:
        check(link.poll(180), "Worker unavailable")
        yield link
    finally:
        link.close()
        try:
            rc = job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
            raise
    check(rc == 0, "Worker failed")


def cache(path, raw):
    if not path.exists():
        publish(path, raw)
    check(digest(path) == digest(raw), "Changed replay input")
    return digest(raw)


def run(replay=False):
    if not replay:
        register()
    books = registered()
    records = []
    with process("sense", gpu=True) as link:
        identity = link.recv_bytes(64).decode()
        for r in sorted(books["A_fit"] + books["route_fit"], key=lambda x: x["slot"]):
            o = start(r)
            link.send_bytes(pack(o))
            check(link.poll(120), "Reset timeout")
            msg = link.recv_bytes(32 + 4 * N)
            photo = link.recv_bytes(4 * STATION)
            check(msg[:32].hex() == o.key() and len(photo) == 4 * STATION, "Different reset")
            d = OUT / "reset" / r["slot"]
            if msg[32:]:
                unpack_prefix(msg[32:])
            key = cache(d / "prefix.bin", msg[32:])
            vis = cache(d / "fixture.bin", photo) if r["role"] == "route_fit" else None
            records.append(
                dict(
                    slot=r["slot"],
                    observation=o.key(),
                    prefix=key,
                    station=vis,
                    usable=bool(msg[32:]),
                )
            )
            if len(records) % 10 == 0:
                print("Processed", len(records), "resets", flush=True)
        link.send_bytes(b"")
    proof = dict(registration=digest(AUTH), engine=identity, records=records)
    if not replay:
        sign(PREFIX, dict(stamp=time.time_ns(), **proof))
    check(resets()[0] == proof, "Forecast inputs changed")
    print("Signed reset stage", len(records), sum(r["usable"] for r in records), flush=True)


def resets():
    data = signed(PREFIX)
    stamp = data.pop("stamp")
    check(
        stamp > signed(AUTH)["stamp"] and data["registration"] == digest(AUTH), "Input chronology"
    )
    books = registered()
    rows = sorted(books["A_fit"] + books["route_fit"], key=lambda x: x["slot"])
    check(
        len(rows) == len(data["records"]) == 70
        and [r["slot"] for r in rows] == [r["slot"] for r in data["records"]],
        "Reset scope",
    )
    return data, {r["slot"]: r for r in data["records"]}


if __name__ == "__main__":
    run()
