"""Replay measured placement entries only after all pre-pickup forecasts are immutable."""

import time
import cv2
import numpy as np
import torch
from training.revision_v2 import features
from training.revision_v2.replay import camera
from training.revision_v2.sensors import resize
from training.revision_v22.contracts import ROOT, load, digest, hashes, serial, check
from training.revision_v225.sensors import hand
from training.revision_v226_camera.readout import sign, signed
from training.revision_v226_camera.cross import packet
from training.revision_v226_release.model import ARMS
from training.revision_v226_release.worker import WIDTH
from .protocol import registered, resets, source, DIR, REPORT, OUT, OLD, process, cache
from .bridge import hand_blob
from .before import verify_decisions, DECISIONS, connect, station
from .response import GRID_Q
from .reissue import verified

LOCK = REPORT / "arrival-scope.json"
POST = REPORT / "arrival.json"


def bind():
    return hashes(
        [
            DIR / "after.py",
            DIR / "response.py",
            DIR / "before.py",
            DECISIONS,
            OLD / "predictions.json",
            ROOT / "training/revision_v226_camera/cross.py",
        ]
    )


def measured(r, records, net):
    check(r["role"] == "route_fit", "Unexpected history")
    folder = source(r, ("arrival-wrist.png", "motion.npz"))
    # The accepted handoff is the sensor boundary immediately before the first PLACE target.
    # Only five finger samples ending at that boundary cross to the reader.
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        ticks = np.flatnonzero(z["stage"] == 2)
        check(len(ticks) and ticks[0] >= 4 and z["stage"][ticks[0] - 1] == 1, "No valid handoff")
        t = int(ticks[0])
        history = z["q"][t - 4 : t + 1].copy()
    crop = resize(camera(folder / "arrival-wrist.png"), (384, 307, 896, 538))
    projected = hand_blob(hand(crop, history, features.patches(net, crop[None])[0]))
    return t, projected + station(r, records)


def held(rows, k):
    fold = signed(OLD / "source.json")["folds"][k]
    packets = []
    for i in fold["held"]:
        p = packet(rows[i])
        packets.append(
            hand_blob(p["hand"]) + b"".join(x.contiguous().numpy().tobytes() for x in p["fixture"])
        )
    return packets


def recover(k, record):
    out = []
    for name, shape in (("code", (56, 4)), ("grid", GRID_Q)):
        raw = (OUT / f"post-{k}-{name}.bin").read_bytes()
        check(digest(raw) == record[name], "Changed handoff result")
        x = np.frombuffer(raw, "<f8").reshape(shape)
        check(np.isfinite(x).all(), "Invalid handoff forecast")
        out.append(x)
    ref = signed(OLD / "predictions.json")["folds"][k]["grid"]
    check(((out[1] > 0) & (out[1] < 1)).all(), "Invalid factors")
    # Different batch lengths may change arithmetic rounding only.
    error = max(
        float(abs(out[1][i, :, :14, :14] - np.array(ref[a])).max()) for i, a in enumerate(ARMS)
    )
    check(error < 1e-12, "Held scorer drift")
    check(
        np.ptp(out[1][1], axis=2).max() < 1e-12 and np.ptp(out[1][2], axis=1).max() < 1e-12,
        "Disconnected path changed",
    )
    return out[0], out[1], error


def predict(k, model, packets):
    with process("response") as pipe:
        connect(pipe, model, k, b"A")
        token = bytes(32)
        for buf in packets:
            check(len(buf) == WIDTH, "Unexpected handoff packet")
            token = bytes.fromhex(digest(token + buf))
            pipe.send_bytes(buf)
        check(pipe.recv_bytes(64).decode() == token.hex(), "Different handoff inputs")
        data = [pipe.recv_bytes(8 * 56 * 4), pipe.recv_bytes(int(8 * np.prod(GRID_Q)))]
    row = {
        n: cache(OUT / f"post-{k}-{n}.bin", v) for n, v in zip(("code", "grid"), data, strict=True)
    }
    _, _, err = recover(k, row)
    return dict(row, inputs=token.hex(), max_error=err)


def run(replay=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    early = verify_decisions()
    if not replay:
        sign(LOCK, dict(files=bind(), stamp=time.time_ns()))
    check(
        signed(LOCK)["files"] == bind() and signed(LOCK)["stamp"] > early["stamp"],
        "Premature access to hands",
    )
    models = verified()
    books = registered()
    net = features.dino()
    _, records = resets()
    actual = [measured(r, records, net) for r in books["route_fit"]]
    folded = []
    for k, m in enumerate(models):
        data = held(books["B_old_fit"], k) + [x[1] for x in actual]
        folded.append(predict(k, m, data))
        print("Handoff replay", k, folded[-1]["max_error"], flush=True)
    report = dict(
        scope=digest(LOCK),
        predictions=folded,
        observations=[
            dict(slot=row["slot"], arrival=t, sha=digest(x))
            for row, (t, x) in zip(books["route_fit"], actual, strict=True)
        ],
    )
    if not replay:
        sign(POST, dict(stamp=time.time_ns(), **report))
    saved = signed(POST)
    check(saved.pop("stamp") > signed(LOCK)["stamp"] and saved == report, "Arrival lock broken")
    print("Measured grip forecasts sealed", digest(POST), flush=True)


def locked():
    record = signed(POST)
    scope = signed(LOCK)
    check(
        record["scope"] == digest(LOCK)
        and scope["files"] == bind()
        and record["stamp"] > scope["stamp"] > signed(DECISIONS)["stamp"]
        and len(record["predictions"]) == 4,
        "Unsealed observation",
    )
    return record, [recover(i, data) for i, data in enumerate(record["predictions"])]


if __name__ == "__main__":
    run()
