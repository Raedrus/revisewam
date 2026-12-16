"""Scope commitment and sealed A-only model fit, followed by blind 42 by 7 conditional predictions."""

from pathlib import Path
import time, json
import numpy as np
from training.revision_v22.contracts import ROOT, load, digest, check, hashes, publish, serial
from training.revision_v226_camera.readout import signed, sign
from training.revision_v226_transfer import protocol as old, bridge, reissue
from .conditional import ARMS, SEEDS

HERE = Path(__file__).resolve().parent
PLAN = ROOT / "plans/revision-v226-refinement.json"
PIN = "6a8111ed2ac5d76debc8b0572786a1ee18d0e9027c5544103ae7a169c6ee0be1"
REPORT = ROOT / "reports/revision-v226-refinement-20261216"
OUT = ROOT / "outputs/revision-v226-refinement-20261216"
from .isolation import learner

SCOPE = REPORT / "fit-scope-02.json"
FIT = REPORT / "conditional.json"
SHAPE = (3, len(ARMS), 42, 7, 4, 2)


def bindings():
    return hashes(
        [
            PLAN,
            old.REPORT / "manifest.json",
            ROOT / "REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md",
            ROOT / "REVISEWAM_2_2_6_INTEGRATION_PLAN.md",
            bridge.LOCK,
            bridge.PRED,
            reissue.MODELS,
            REPORT / "fit-scope.json",
            REPORT / "launch-01.source.txt",
            REPORT / "launch-01.log",
            *(
                HERE / (key + ".py")
                for key in ("__init__", "study", "worker", "conditional", "support", "isolation")
            ),
            *(ROOT / "training/revision_v22" / name for name in ("archive.py", "revision.py")),
        ]
    )


def validate():
    from handoff.check_v226_transfer import validate as previous

    previous()
    cfg = load(PLAN)
    check(
        digest(PLAN) == PIN
        and cfg["parent"] == digest(old.REPORT / "manifest.json")
        and not any(cfg["scope"].values())
        and tuple(cfg["arms"]) == ARMS
        and tuple(cfg["budgets"]["seeds"]) == SEEDS,
        "Unregistered configuration",
    )
    return cfg


def read_scope():
    b = signed(SCOPE)
    check(b["files"] == bindings() and digest(PLAN) == PIN, "Scope drift")
    return b


def commit(path, x, again, earliest):
    if not again:
        sign(path, dict(x, stamp=time.time_ns()))
    body = signed(path)
    stamp = body.pop("stamp")
    check(earliest < stamp and body == x, "Broken commitment " + path.name)
    return stamp


def perform(k, m, packets, menu, again):
    hand = (old.OUT / f"hand-{k}.bin").read_bytes()
    check(digest(hand) == m["hand"], "Reader changed")
    parts = [hand, *packets]
    original, _ = bridge.predictions(k)
    note = REPORT / f"support-{k}.json"
    training = REPORT / f"training-{k}.json"
    with learner() as pipe:
        check(pipe.recv_bytes(5) == b"READY", "Unavailable A learner")
        for x in parts:
            pipe.send_bytes(x)
        rec = json.loads(pipe.recv_bytes(65536))
        info = rec["dictionary"]
        check(
            rec["inputs"] == list(map(digest, parts)) == original["inputs"]
            and info["original"] == original["basis"]
            and [sum(z) for z in info["training_counts"]] == original["cells"],
            "Changed prior observations or coordinates",
        )
        s = commit(note, dict(scope=digest(SCOPE), fold=k, **rec), again, read_scope()["stamp"])
        pipe.send_bytes(b"TRAIN")
        check(pipe.poll(180), "Conditional training timeout")
        trace = json.loads(pipe.recv_bytes(524288))
        check([row["seed"] for row in trace] == list(SEEDS), "Seed coverage")
        stamp = commit(training, dict(support=digest(note), trace=trace), again, s)
        # The first query arrives only after the entire fit is committed.
        pipe.send_bytes(menu)
        output = pipe.recv_bytes(int(np.prod(SHAPE)) * 4 + 32)
        check(output[:32].hex() == digest(menu), "Unbound prefix")
    raw = output[32:]
    law = decode(raw, info)
    print(
        "Fold",
        k,
        "split",
        np.flatnonzero(np.asarray(info["valid"])[:, 1]).tolist(),
        "target counts",
        info["training_counts"],
        flush=True,
    )
    return dict(
        support=digest(note),
        fitted=digest(training),
        queries=digest(menu),
        stamp=stamp,
        weights=old.cache(OUT / f"conditional-{k}.bin", raw),
    )


def decode(raw, info):
    prob = np.frombuffer(raw, "<f4").reshape(SHAPE)
    valid = np.array(info["valid"])
    check(
        valid.dtype == bool
        and valid.shape == (4, 2)
        and (prob >= 0).all()
        and np.array_equal(prob > 0, np.broadcast_to(valid, SHAPE))
        and np.allclose(prob.sum(-1), 1.0, rtol=0, atol=1e-6),
        "Added mass or invalid support",
    )
    return prob.astype(float)


def run(again=False):
    cfg = validate()
    old.registered(deep=True)
    models = reissue.verified()
    parts, menu, manifest = bridge.inputs()
    check(manifest == signed(bridge.LOCK)["partition"], "Substituted pickup cohort")
    provenance = dict(
        files=bindings(),
        budget=cfg["budgets"],
        inputs=manifest["packet_sha"],
        previous=digest(old.REPORT / "manifest.json"),
        query=digest(menu),
        placement_weights=[m["state"] for m in models],
    )
    start = commit(SCOPE, provenance, again, signed(bridge.PRED)["stamp"])
    results = [perform(i, m, parts, menu, again) for i, m in enumerate(models)]
    end = commit(
        FIT, dict(scope=digest(SCOPE), folds=results), again, max(r["stamp"] for r in results)
    )
    check(
        end - start <= int(cfg["budgets"]["minutes_per_fit_and_readout"] * 60e9),
        "Exceeded fit budget",
    )
    print("Verified conditional commitments", digest(FIT), flush=True)


def get(k):
    b = read_scope()
    report = signed(FIT)
    check(
        type(k) is int
        and 0 <= k < 4
        and report["scope"] == digest(SCOPE)
        and len(report["folds"]) == 4,
        "Wrong model",
    )
    row = report["folds"][k]
    path = REPORT / f"support-{k}.json"
    learner = REPORT / f"training-{k}.json"
    info = signed(path)
    trained = signed(learner)
    raw = (OUT / f"conditional-{k}.bin").read_bytes()
    check(
        info["scope"] == digest(SCOPE)
        and info["fold"] == k
        and trained["support"] == row["support"] == digest(path)
        and b["stamp"] < info["stamp"] < trained["stamp"] == row["stamp"] < report["stamp"]
        and digest(learner) == row["fitted"]
        and digest(raw) == row["weights"]
        and row["queries"] == b["query"],
        "Invalid conditional artifact",
    )
    return info["dictionary"], decode(raw, info["dictionary"])


if __name__ == "__main__":
    run()
