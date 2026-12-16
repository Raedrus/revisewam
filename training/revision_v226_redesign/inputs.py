"""Host-only packet extraction. No test hand access before forecast commitment."""

from contextlib import contextmanager
from multiprocessing import Pipe
import sys, os, subprocess, time
import numpy as np
import cv2, torch
from training.revision_v2 import features
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.sensors import resize, pickup_frame
from training.revision_v2.handoff import arrival
from training.revision_v2.feedback import lift_ok
from training.revision_v2.replay import camera as image, unpack
from training.revision_v22.controller import pack
from training.revision_v22.contracts import ROOT, check, digest, serial, load, PANEL, verify
from training.revision_v225.sensors import hand
from training.revision_v226_transfer import protocol as old, bridge, pickup, reader, reissue
from training.revision_v226_support import sources as original
from training.revision_v226_refinement import study as refined
from . import registration as reg, visual as vis, lineage, port


def dictionary():
    return np.stack(
        [
            np.vstack([v["scale"], v["centres"]])
            for v in (refined.get(k)[0]["original"] for k in range(4))
        ]
    ).astype("<f8")


@contextmanager
def sensor():
    a, b = Pipe()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_redesign.camera",
            str(b.fileno()),
        ],
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        pass_fds=(b.fileno(),),
        cwd=ROOT,
    )
    b.close()
    try:
        check(
            a.poll(150) and a.recv_bytes(64).decode() == old.resets()[0]["engine"], "Wrong dynamics"
        )
        yield a
    finally:
        try:
            a.send_bytes(b"")
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        a.close()
        try:
            rc = proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    check(rc == 0, "Camera worker failed")


def projected(obs, pipe):
    pipe.send_bytes(pack(obs))
    check(pipe.poll(120), "Reset worker timeout")
    msg = pipe.recv_bytes(40 + 4 * old.N)
    check(msg[:32].hex() == obs.key(), "Substituted start")
    if len(msg) == 32:
        return b""
    decode(msg[32:])
    return msg[32:]


def decode(data):
    check(len(data) == 8 + 4 * old.N, "Unexpected prefix width")
    z = float(np.frombuffer(data, "<f8", 1)[0])
    fields = old.unpack_prefix(data[8:])
    return vis.packet(fields, z)


def location(role, slot):
    check(role in lineage.COUNTS, "Unknown input role")
    return reg.OUT / "prefix" / role / slot


def projection(row, role, book, link):
    check(row["role"] == role == book.slots[row["slot"]].role, "Wrong role")
    slot = row["slot"]
    f = lineage.recorded(row)
    raw = b""
    key = None
    if book.sources[slot].state == "complete":
        fields = load(f / "seal.json")
        verify(f, {k: fields[k] for k in ("motion.npz", "start-workspace.png", "start-wrist.png")})
        initial = original.initial(f)
        key = initial.key()
        raw = projected(initial, link)
    root = old.cache(location(role, slot), raw)
    return dict(slot=slot, observation=key, prefix=root, usable=bool(raw))


def prefix(row, record):
    check(row["slot"] == record["slot"], "Row mix-up")
    data = location(row["role"], row["slot"]).read_bytes()
    check(
        digest(data) == record["prefix"] and bool(data) == record["usable"], "Changed observation"
    )
    return data


def readers():
    return [
        reader.decode_hand((old.OUT / f"hand-{k}.bin").read_bytes())
        for k in range(len(reissue.verified()))
    ]


def outcome(row, pre, book, net, models):
    """The scored branch has only an observed wrist, finger history and matched target."""
    slot = row["slot"]
    j = old.GOALS.index(row["goal"])
    src = book.sources[slot]
    item = dict(
        slot=slot,
        source=src.payload,
        index=j,
        exact=False,
        lift=False,
        carry=False,
        accepted=False,
        code=None,
        available=False,
        status="interrupted",
    )
    if src.state == "interrupted":
        return item
    folder = lineage.recorded(row)
    check(digest(folder / "seal.json") == src.payload, "Wrong motion")
    verify(folder, load(folder / "seal.json"))
    meta = load(folder / "outcome.json")
    cmd = load(folder / "command.json")
    m = unpack(folder / "motion.npz")
    initial = original.initial(folder)
    check(
        pre["observation"] == initial.key()
        and row["goal"] == cmd["goal"]
        and cmd["source"] == meta["source"] == "actor"
        and meta["bundle"] == load(reg.PLAN)["bundle"]
        and meta["actor"] == digest(reg.base.ACTORS)
        and not (meta["assistance"] or meta["engineered_control"])
        and meta["arm"] == "P1"
        and np.isin(m["stage"], [0, 1]).all(),
        "Different execution",
    )
    xyz, axis = pickup_frame(initial.workspace, initial.wrist, initial.history[-1])
    check(
        np.array_equal(xyz, cmd["local"]["tab_xyz"])
        and np.array_equal(axis, cmd["local"]["tab_axis"]),
        "Wrong localization",
    )
    goal = grasp_goal(cmd["local"], PANEL[j]).tobytes()
    raw = prefix(row, pre)
    exact = bool(raw) and old.unpack_prefix(raw[8:])[1][j].tobytes() == goal
    b = meta["boundaries"]
    lifted = "lift" in b and bool(lift_ok(m["q"][b["lift"]]))
    item.update(
        exact=exact,
        lift=lifted,
        goal=goal.hex(),
        carry="arrival" in b,
        status=meta["status"],
        xyz=xyz.tolist(),
        axis=axis.tolist(),
        initial_joints=m["q"][0].tolist(),
    )
    if "arrival" not in b:
        return item
    t = b["arrival"]
    check(
        t == len(m["targets"]) and lifted and t >= 4 and m["stage"][t - 1] == 1,
        "Invalid CARRY boundary",
    )
    wrist = image(folder / "arrival-wrist.png")
    history = m["q"][t - 4 : t + 1].copy()
    gate = arrival(wrist, history[-1])
    check(
        gate is meta["arrived"] and (gate is True) == (meta["status"] == "pickup_only"),
        "Original gate drift",
    )
    if gate is not True:
        return item
    crop = resize(wrist, (384, 307, 896, 538))
    packet = bridge.hand_blob(hand(crop, history, features.patches(net, crop[None])[0]))
    parts = pickup.hand_arrays(packet, 1)
    codes = np.stack([m(parts)[0] for m in models])
    check(codes.shape == (4, 4) and np.isfinite(codes).all(), "Invalid grip observation")
    item.update(code=codes.tolist(), hand=digest(packet), accepted=True, available=exact)
    return item


def dino():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    return features.dino()
