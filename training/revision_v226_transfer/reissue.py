"""Trusted host. No change in the original inputs, optimizer steps, supervision or predictions."""

import json
import time
from training.revision_v226_release import study as prior
from training.revision_v226_release.evidence import receipt, rebuild
from training.revision_v226_camera.readout import sign, signed
from training.revision_v22.contracts import check, load, serial, digest, hashes, ROOT
from .protocol import DIR, OLD, AUTH, REPORT, OUT, cache, process, registered
from .reader import restore

LOCK = REPORT / "reader-scope.json"
MODELS = REPORT / "readers.json"


def bind():
    return hashes(
        [
            AUTH,
            DIR / "reader.py",
            DIR / "reissue.py",
            OLD / "predictions.json",
            OLD / "source.json",
            OLD / "fit-scope.json",
            *(OLD / f"fold-{k}.json" for k in range(4)),
            *(
                ROOT / "training/revision_v226_release" / f"{name}.py"
                for name in ("model", "worker", "study", "evidence")
            ),
        ]
    )


def derive(items, fold, k):
    sealed = signed(OLD / f"fold-{k}.json")
    ref = signed(OLD / "predictions.json")["folds"][k]
    with process("reader") as link:
        check(link.recv_bytes(5) == b"READY", "B isolation")
        key = prior.send(link, fold["fit"], items, fit=True)
        meta = json.loads(link.recv_bytes(65536))
        check(
            key == meta["fit"] and all(sealed[k] == meta[k] for k in ("fit", "state", "loss")),
            "B fit drift",
        )
        test = prior.send(link, fold["held"], items, fit=False)
        grid = json.loads(link.recv_bytes(1048576))
        check(
            test == grid["inputs"] and all(grid[j] == ref[j] for j in ("inputs", "state", "grid")),
            "Held replay changed",
        )
        hand = link.recv_bytes(4_000_000)
        station = link.recv_bytes(12_000_000)
    restore(hand, station, meta["state"])
    return dict(
        parent=fold["parent"],
        hand=cache(OUT / f"hand-{k}.bin", hand),
        response=cache(OUT / f"response-{k}.bin", station),
        state=meta["state"],
        prediction=digest(serial(grid)),
        inputs=key,
    )


def run(replay=False):
    rows = registered()["B_old_fit"]
    folds = signed(OLD / "source.json")["folds"]
    if not replay:
        sign(LOCK, dict(files=bind(), stamp=time.time_ns()))
    check(
        signed(LOCK)["files"] == bind()
        and signed(OLD / "fit-scope.json")["files"] == prior.bindings(),
        "Wrong B model",
    )
    data = rebuild(rows)
    check(digest(serial(receipt(rows, folds, data))) == prior.PIN, "Non-factual input")
    models = []
    for k, f in enumerate(folds):
        models.append(derive(data, f, k))
        print("Exact B reader and response", k, models[-1]["state"][:12], flush=True)
    if not replay:
        sign(MODELS, dict(models=models, scope=digest(LOCK), stamp=time.time_ns()))
    check(models == verified(), "Model change")


def verified():
    body = signed(MODELS)
    check(
        body["scope"] == digest(LOCK)
        and signed(LOCK)["files"] == bind()
        and body["stamp"] > signed(LOCK)["stamp"]
        and len(body["models"]) == 4,
        "Uncommitted reader",
    )
    for k, m in enumerate(body["models"]):
        check(
            m["state"] == signed(OLD / f"fold-{k}.json")["state"]
            and digest(OUT / f"hand-{k}.bin") == m["hand"]
            and digest(OUT / f"response-{k}.bin") == m["response"],
            "Bad export",
        )
    return body["models"]


if __name__ == "__main__":
    run()
