"""Signed host for the exploratory all-hand by all-station audit."""

import io
from multiprocessing import Pipe
import subprocess
import sys
import time

import numpy as np
import torch
from training.revision_v22.contracts import ROOT, check, load, publish, digest, serial, hashes
from training.revision_v226 import provenance as prov
from training.revision_v226_integration.station_replay import index
from .cross_worker import N, M, KINDS, PARENT, encode
from .protocol import REPORT, DIR, OUT
from .sources import authorized, read
from .readout import RESULT, verified, sign, signed

PLAN = ROOT / "plans/revision-v226-factor-audit.json"
AUTH = REPORT / "cross-lock.json"
PRED = REPORT / "cross-predictions.json"
RAW = OUT / "crossed.f32"
PRIOR = ROOT / "reports/revision-v226-integration-20261216/station.json"
SHAPE = (3, 3, N + 4, N + M, 2)


def bindings():
    return hashes(
        [
            DIR / "cross_worker.py",
            DIR / "cross.py",
            DIR / "predictor.py",
            PLAN,
            PRIOR,
            RESULT,
            prov.PRIOR / "practice.json",
            prov.PRIOR / "index-B_old_fit.json",
            prov.PRIOR / "release-bundle.json",
            ROOT / "training/revision_v225/packets.py",
        ]
    )


def packet(r):
    check(r["role"] == "B_old_fit", "Wrong B role")
    buf = (prov.OUT / "packets/B_old_fit" / (r["slot"] + ".pt")).read_bytes()
    check(digest(buf) == r["sha"], "Stale B archive")
    return torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu")


def agents():
    from handoff.check_v226_integration import validate

    validate()
    check(
        load(PLAN)["predictions"] == digest(RESULT) and not any(load(PLAN)["permissions"].values()),
        "Changed study scope",
    )
    old = index("B_old_fit")
    rows, book = authorized()
    current = verified(rows, book)
    check(
        len(old) == N
        and len(current) * 3 == M
        and len(set(x["parent"] for x in old)) == 4
        and not set(x["parent"] for x in old) & set(x["group"] for x in rows),
        "Crossed population",
    )
    return old, current


def forward(old, current):
    link, socket = Pipe()
    job = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_camera.cross_worker",
            str(socket.fileno()),
        ],
        cwd=ROOT,
        pass_fds=(socket.fileno(),),
    )
    socket.close()
    try:
        check(link.poll(120) and link.recv_bytes(64) == PARENT.encode(), "Wrong scorer worker")
        for row in old:
            link.send_bytes(encode(packet(row)))
        for item in current:
            for i in range(3):
                obs = read(item["slot"], i)
                check(item["frames"][i]["observation"] == obs.key(), "Source mismatch")
                link.send_bytes(obs.workspace.tobytes())
        data = []
        for _ in range(9):
            check(link.poll(120), "Stalled matrix worker")
            blob = link.recv_bytes(int(np.prod(SHAPE[2:])) * 4)
            data.append(blob)
    finally:
        link.close()
        try:
            code = job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
            raise
    check(code == 0, "Worker failed")
    return b"".join(data)


def reshape(blob):
    values = np.frombuffer(blob, "<f4").reshape(*SHAPE)
    check(
        np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
        "Wrong probability grid",
    )
    return values.astype(np.float64)


def parity(v, current):
    old = np.array([r["factors"]["legacy"] for r in load(PRIOR)["rows"]])[:, :, 0]
    new = np.array([[m["q"]["legacy"] for m in r["members"]] for x in current for r in x["frames"]])
    error = abs(np.concatenate((old, new), axis=0).transpose(1, 2, 0, 3) - v[:, 0, N:])
    return dict(max_abs=float(error.max()), mean_abs=float(error.mean()), values=int(error.size))


def run():
    old, current = agents()
    check(not any(f.exists() for f in (AUTH, PRED, RAW)), "Cannot replace previous audit")
    sign(AUTH, dict(files=bindings(), stamp=time.time_ns(), arms=list(KINDS), shape=list(SHAPE)))
    data = forward(old, current)
    check(signed(AUTH)["files"] == bindings(), "Implementation drift")
    publish(RAW, data)
    agreement = parity(reshape(data), current)
    sign(
        PRED,
        dict(authority=digest(AUTH), checksum=digest(RAW), stamp=time.time_ns(), parity=agreement),
    )
    print("Signed blind forward pass", agreement)


def recover(replay=False):
    old, current = agents()
    scope = signed(AUTH)
    pred = signed(PRED)
    check(
        scope["files"] == bindings()
        and scope["stamp"] < pred["stamp"]
        and pred["authority"] == digest(AUTH)
        and scope["arms"] == list(KINDS)
        and scope["shape"] == list(SHAPE),
        "Detached audit",
    )
    blob = RAW.read_bytes()
    check(digest(blob) == pred["checksum"], "Modified tensor")
    if replay:
        check(blob == forward(old, current), "Cross replay failed")
    values = reshape(blob)
    check(
        parity(values, current) == pred["parity"] and pred["parity"]["max_abs"] < 1e-5,
        "Four-hold reference drift",
    )
    return old, current, values


if __name__ == "__main__":
    run()
