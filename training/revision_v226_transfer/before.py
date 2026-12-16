"""Build a release-only backup from sealed, pre-pickup sensors. No ledger of executed choices."""

import time
import numpy as np
from training.revision_v22.contracts import check, digest, hashes, serial, load
from training.revision_v226.planner import Prospect
from training.revision_v226_camera.readout import sign, signed
from training.revision_v226_release.model import ARMS
from .protocol import REPORT, DIR, OUT, PREFIX, AUTH, process, registered, resets, cache
from .bridge import PRED, predictions
from .reissue import MODELS, verified
from .response import CELL_Q, POINT_Q
from .forecast import NAMES

LOCK = REPORT / "before-scope.json"
DECISIONS = REPORT / "before.json"


def bind():
    return hashes([DIR / "response.py", DIR / "before.py", PREFIX, AUTH, PRED, MODELS])


def station(row, records):
    d = (OUT / "reset" / row["slot"] / "fixture.bin").read_bytes()
    check(
        row["role"] == "route_fit" and digest(d) == records[row["slot"]]["station"], "Wrong station"
    )
    return d


def connect(pipe, m, k, code):
    check(pipe.recv_bytes(5) == b"READY", "Restricted B worker")
    pipe.send_bytes(code)
    pipe.send_bytes(m["state"].encode())
    for key in ("hand", "response"):
        data = (OUT / f"{key}-{k}.bin").read_bytes()
        check(digest(data) == m[key], "Bad readout")
        pipe.send_bytes(data)


def forecast(k, m, images):
    note, holds = predictions(k)
    check(note["basis"]["eligible"], "Inadequate coarse support")
    centres = np.asarray(note["basis"]["centres"], dtype="<f8").tobytes()
    points = holds[..., 4:].astype("<f8").tobytes()
    check(np.allclose(holds[..., :4].sum(-1), 1.0, rtol=0, atol=1e-6), "Invalid probability")
    with process("response") as pipe:
        connect(pipe, m, k, b"B")
        for v in (images, centres, points):
            pipe.send_bytes(v)
        check(pipe.recv_bytes(64).decode() == digest(images + centres + points), "B inputs changed")
        payload = [pipe.recv_bytes(int(np.prod(shape)) * 8) for shape in (CELL_Q, POINT_Q)]
    return [cache(OUT / f"q-{k}-{i}.bin", v) for i, v in enumerate(payload)]


def scope_arrays(k, row):
    vals = []
    for i, shape in enumerate((CELL_Q, POINT_Q)):
        d = (OUT / f"q-{k}-{i}.bin").read_bytes()
        check(digest(d) == row[i], "Score replacement")
        x = np.frombuffer(d, "<f8").reshape(shape)
        check(((0 < x) & (x < 1)).all(), "Unusable conditional factor")
        vals.append(x)
    return vals


def integrated(law, q):
    # [member, forecast, start, action, hold] and [head, member, start, hold, O/W].
    check(
        law.shape == (3, 7, 42, 7, 4)
        and q.shape == CELL_Q
        and ((law >= 0) & (law <= 1)).all()
        and np.allclose(law.sum(-1), 1.0, rtol=0, atol=1e-6)
        and ((q >= 0) & (q <= 1)).all(),
        "Unbound factors",
    )
    p = law / law.sum(-1, keepdims=True)
    return np.einsum("smnah,bsnh->bsmna", p, q.prod(-1))


def calculate(k, row, verify_backup=False):
    info, hold = predictions(k)
    cell, point = scope_arrays(k, row)
    value = integrated(hold[..., :4], cell)
    if verify_backup:
        # Rebuild every primary candidate using the inherited planner scalar operation.
        q = cell[ARMS.index("bilinear")]
        for s in range(3):
            for n in range(42):
                conditions = tuple(map(tuple, q[s, n].tolist()))
                for i, p in enumerate(hold[s, -1, n, :, :4]):
                    expected = Prospect(tuple(p.tolist()), conditions).value(2)
                    check(
                        abs(expected - value[ARMS.index("bilinear"), s, -1, n, i]) < 1e-14,
                        "Extra scoring factor",
                    )
    return np.stack((value, point.prod(-1))), info["transport"]


def build(rows):
    values = []
    survival = []
    for k, row in enumerate(rows):
        a, b = calculate(k, row, True)
        values.append(a)
        survival.append(b)
    check(len(values) == 4 and len(set(survival)) == 1, "Missing fold or selective transport")
    mean = np.mean(values, axis=(0, 3))
    check(mean.shape == (2, 6, 7, 42, 7) and np.all(mean > 0), "Unsupported decision")
    score = mean * survival[0]
    return dict(
        actions=score.argmax(-1).tolist(),
        scores=score.tolist(),
        survival=survival[0],
        heads=list(ARMS),
        laws=["four", "continuous"],
        modes=list(NAMES),
        decision_sha=digest(score.tobytes()),
    )


def run(replay=False):
    members = verified()
    rows = registered()["route_fit"]
    _, records = resets()
    images = b"".join(station(r, records) for r in rows)
    scope = dict(files=bind(), sensor_sha=digest(images), queries=[r["slot"] for r in rows])
    if not replay:
        sign(LOCK, dict(stamp=time.time_ns(), **scope))
    actual = signed(LOCK)
    check(
        actual.pop("stamp") > signed(PRED)["stamp"] and actual == scope,
        "Decision conditions changed",
    )
    evidence = [forecast(k, m, images) for k, m in enumerate(members)]
    report = dict(scope=digest(LOCK), q=evidence, menu=build(evidence))
    if not replay:
        sign(DECISIONS, dict(stamp=time.time_ns(), **report))
    saved = signed(DECISIONS)
    check(saved.pop("stamp") > signed(LOCK)["stamp"] and saved == report, "Different decisions")
    print("Pre-pickup predictions sealed", digest(DECISIONS), flush=True)


def verify_decisions():
    a = signed(LOCK)
    data = signed(DECISIONS)
    check(
        a["files"] == bind()
        and a["stamp"] > signed(PRED)["stamp"]
        and data["stamp"] > a["stamp"]
        and data["scope"] == digest(LOCK)
        and data["menu"] == build(data["q"]),
        "Incomplete precommit",
    )
    return data


if __name__ == "__main__":
    run()
