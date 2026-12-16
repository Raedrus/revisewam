"""Cross all predicted holds and all reset station contexts before scoring. No factual labels."""

import time
import numpy as np
import torch
from training.revision_v22.contracts import check, digest, hashes
from training.revision_v226_camera.readout import sign, signed
from . import before, after, bridge, reissue
from .response import readout, station_input
from .reader import restore
from .protocol import REPORT, DIR, OUT, registered, resets, cache

CROSSED = REPORT / "before-crossings.json"
SHAPE = (2, 6, 7, 42, 7, 42)


def grid(k, model, images, decision):
    net = restore(
        (OUT / f"hand-{k}.bin").read_bytes(),
        (OUT / f"response-{k}.bin").read_bytes(),
        model["state"],
    )
    v = net.station(station_input(images))
    _, holds = bridge.predictions(k)
    q, point = before.scope_arrays(k, decision["q"][k])
    p = holds[..., :4]
    p = p / p.sum(-1, keepdims=True)
    # Marginalize over the frozen conditional probabilities. Cross the
    # station axis independently of the source reset and goal.
    discrete = np.einsum("smnah,bsjh->bmnaj", p, q.prod(-1), optimize=True) / 3
    points = np.empty_like(discrete)
    for i in range(3):
        hp = holds[i, ..., 4:].reshape(-1, 4)
        a = np.repeat(hp, len(v), axis=0)
        b = np.tile(v, (len(hp), 1))
        value = readout(net, a, b, i).prod(-1).reshape(*points.shape)
        if i == 0:
            points[:] = 0
        points += value / 3
    check(net.fingerprint() == model["state"], "Changed response")
    joined = np.stack([discrete, points])
    factual = np.diagonal(joined, axis1=3, axis2=5).swapaxes(-1, -2)
    expected = before.calculate(k, decision["q"][k])[0].mean(2)
    check(
        joined.shape == SHAPE and np.allclose(factual, expected, rtol=0, atol=1e-12),
        "Precommit drift",
    )
    return joined, float(abs(expected - factual).max())


def bind():
    return hashes([DIR / "controls.py", before.DECISIONS, after.POST])


def run(replay=False):
    torch.set_num_threads(1)
    decision = before.verify_decisions()
    post, _ = after.locked()
    _, records = resets()
    images = b"".join(before.station(r, records) for r in registered()["route_fit"])
    files = []
    for k, m in enumerate(reissue.verified()):
        q, error = grid(k, m, images, decision)
        files.append(
            dict(max_error=error, sha=cache(OUT / f"cross-{k}.bin", q.astype("<f8").tobytes()))
        )
    proof = dict(inputs=bind(), files=files)
    if not replay:
        sign(CROSSED, dict(proof, stamp=time.time_ns()))
    loaded = signed(CROSSED)
    check(loaded.pop("stamp") > post["stamp"] and loaded == proof, "Changed diagnostic crossing")
    print("All station crossings reconciled", max(x["max_error"] for x in files), flush=True)


def recover():
    proof = signed(CROSSED)
    check(
        proof["inputs"] == bind()
        and proof["stamp"] > signed(after.POST)["stamp"]
        and len(proof["files"]) == 4,
        "Detached crossings",
    )
    data = []
    for k, r in enumerate(proof["files"]):
        raw = (OUT / f"cross-{k}.bin").read_bytes()
        check(digest(raw) == r["sha"], "Crossed score changed")
        data.append(np.frombuffer(raw, "<f8").reshape(SHAPE))
    return np.stack(data)


if __name__ == "__main__":
    run()
