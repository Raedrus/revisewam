"""Would two forecast arms rank the same seven grasps differently? No outcome is opened here."""

from contextlib import contextmanager
from multiprocessing import Pipe
import time, sys, os, subprocess
import numpy as np
from training.revision_v2.replay import camera
from training.revision_v22.contracts import ROOT, load, check, hashes, digest, serial
from training.revision_v225.sensors import fixture
from training.revision_v226_transfer import protocol as old, reader, reissue
from training.revision_v226_camera.readout import signed
from . import protocol as host, lineage, inputs, metrics, evaluate, registration as reg

PLAN = ROOT / "plans/revision-v226-redesign-shadow.json"
SCOPE = reg.REPORT / "shadow-scope.json"
FILE = reg.REPORT / "shadow.json"


def payloads():
    for i, model in enumerate(reissue.verified()):
        r = reader.restore(
            (old.OUT / f"hand-{i}.bin").read_bytes(),
            (old.OUT / f"response-{i}.bin").read_bytes(),
            model["state"],
        )
        yield reader.encode((*r.station.means, *r.station.basis, r.weights["bilinear"]))


def definition():
    return dict(
        files=hashes(
            [
                PLAN,
                host.FIT,
                reg.DIR / "response.py",
                reg.DIR / "shadow.py",
                ROOT / "training/revision_v225/sensors.py",
                ROOT / "training/revision_v21/views.py",
            ]
        ),
        coefficients=[digest(p) for p in payloads()],
        arms=list(metrics.NAMES),
    )


def register():
    check(not reg.LOCK.exists() and not host.PACKETS.exists(), "Late registration")
    host.write(SCOPE, definition(), signed(host.FIT)["stamp"], False)


@contextmanager
def service():
    a, b = Pipe()
    task = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-B",
            "-m",
            "training.revision_v226_redesign.response",
            str(b.fileno()),
        ],
        cwd=ROOT,
        pass_fds=(b.fileno(),),
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    b.close()
    try:
        check(a.poll(90) and a.recv_bytes(5) == b"READY", "Scorer unavailable")
        for w in payloads():
            a.send_bytes(w)
            check(a.recv_bytes(32).hex() == digest(w), "Scorer identity")
        yield a
    finally:
        try:
            a.send_bytes(b"")
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        a.close()
        try:
            rc = task.wait(timeout=30)
        except subprocess.TimeoutExpired:
            task.kill()
            task.wait()
            raise
    check(rc == 0, "Scorer failed")


def response(pipe, v, grips):
    g = grips.astype("<f8").tobytes()
    pipe.send_bytes(v)
    pipe.send_bytes(g)
    raw = pipe.recv_bytes(32 + 2 * 7 * 18 * 8)
    check(raw[:32].hex() == digest(v + g), "Score drift")
    return np.frombuffer(raw[32:], "<f8").reshape(2, 7, 18)


def ancillary(data, entries):
    counts = {}
    for d, name in enumerate(host.DIETS):
        counts[name] = {}
        for j, key in enumerate(metrics.NAMES):
            same = [int(x["own"][d][j] != x["own"][d][0]) for x in data]
            current = [int(x["own"][d][j] != x["own"][d][1]) for x in data]
            old = [int(x["own"][d][j] != x["own"][d][-3]) for x in data]
            both = [
                int(x["own"][d][j] != x["alternate"][d][j])
                for x in data
                if x["alternate"] is not None
            ]
            if key in ("C", "mean", "old_command"):
                check(sum(both) == 0, "Command-based path depends on the scene")
            counts[name][key] = dict(
                n=len(same),
                changed_vs_C=sum(same),
                changed_vs_G=sum(current),
                changed_vs_frozen=sum(old),
                held_station=sum(both),
                held_station_n=len(both),
            )
    check(len(data) == sum(x["usable"] for x in entries), "Missing score")
    return counts


def run(again=False):
    cfg = signed(SCOPE)
    t = cfg.pop("stamp")
    check(
        t < signed(lineage.LINE)["stamp"]
        and cfg == definition()
        and (again or not evaluate.POST.exists()),
        "Not a blind shadow",
    )
    rows, _ = host.slots(lineage.TEST)
    pre, p, (codes, _, prior) = evaluate.locked(rows)
    avg = metrics.means()
    maps = {}
    for i, v in enumerate(p["entries"]):
        if not v["usable"]:
            continue
        k = v["position"]
        maps[i] = np.stack(
            [metrics.append_controls(codes[k, :, j], avg[:, j], prior[k, j]) for j in range(7)],
            axis=1,
        )
    pairs = {(r["group"], r["layout"], tuple(r["goal"]), r["mode"]): i for i, r in enumerate(rows)}
    net = inputs.dino()
    data = []
    with service() as pipe:
        for i, g in maps.items():
            r = rows[i]
            j = pairs[
                r["group"],
                r["layout"],
                tuple(r["goal"]),
                "flat2" if r["mode"] == "free" else "free",
            ]
            frame = lineage.recorded(r) / "start-workspace.png"
            check(
                digest(frame) == load(frame.parent / "seal.json")[frame.name],
                "Changed station exposure",
            )
            image = b"".join(x.contiguous().numpy().tobytes() for x in fixture(net, camera(frame)))
            s = response(pipe, image, g)
            other = response(pipe, image, maps[j]) if j in maps else None
            data.append(
                dict(
                    index=i,
                    partner=j,
                    station=digest(image),
                    scores=s.tolist(),
                    own=s.argmax(1).tolist(),
                    replaced=None if other is None else other.tolist(),
                    alternate=None if other is None else other.argmax(1).tolist(),
                )
            )
    result = dict(
        authority=digest(SCOPE),
        forecasts=digest(evaluate.PRED),
        rates=ancillary(data, p["entries"]),
        interpretation="frozen release sensitivity only",
        comparisons=data,
        execution=False,
        seat=False,
    )
    host.write(FILE, result, p["stamp"], again)
    print("Rankings locked", len(data), flush=True)
