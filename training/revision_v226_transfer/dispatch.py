"""Audit the new per-observation forecast through the original precommit and frozen decoder."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

import numpy as np
from training.revision_v22.contracts import (
    ROOT,
    PANEL,
    check,
    digest,
    load,
    hashes,
    publish,
    serial,
)
from training.revision_v22.controller import pack
from training.revision_v226.control_replay import isolated_actor, MockWriter
from training.revision_v226.dispatch import Controller, Estimate
from training.revision_v226.journal import Journal, check_complete
from training.revision_v226_camera.readout import sign, signed
from .protocol import DIR, OUT, REPORT, registered, resets, start, process
from . import before, assemble, reissue, stable, reader
from .forecast import NAMES

LOCK = REPORT / "invocation-scope.json"
RESULT = REPORT / "invocations.json"
PATH = OUT / "journal"


def payloads():
    bundle = signed(assemble.BUNDLE)
    check(bundle["files"] == assemble.inputs(), "Changed export")
    for k, (meta, m) in enumerate(zip(bundle["folds"], reissue.verified(), strict=True)):
        raw = (OUT / f"runtime-{k}.bin").read_bytes()
        check(
            digest(raw) == meta["sha"]
            and meta["state"] == m["state"]
            and meta["basis"]["eligible"],
            "Missing weights",
        )
        s = reader.restore(
            (OUT / f"hand-{k}.bin").read_bytes(),
            (OUT / f"response-{k}.bin").read_bytes(),
            meta["state"],
        )
        station = reader.encode(
            (
                *s.station.means,
                *s.station.basis,
                s.weights["bilinear"],
                meta["basis"]["centres"],
                [meta["survival"]],
            )
        )
        proof = serial({key: meta[key] for key in ("standard", "seeds")})
        yield proof, raw, station


def scope():
    files = hashes(
        [
            assemble.BUNDLE,
            before.DECISIONS,
            stable.FILE,
            stable.PLAN,
            DIR / "runtime.py",
            DIR / "dispatch.py",
            DIR / "sense.py",
            DIR / "reader.py",
            DIR / "export.py",
            DIR / "forecast.py",
            *(
                ROOT / "training/revision_v226" / p
                for p in ("dispatch.py", "control_replay.py", "journal.py", "boundary.py")
            ),
        ]
    )
    identity = [resets()[0]["engine"], *(digest(a + b + c) for a, b, c in payloads())]
    return dict(
        files=files,
        model=digest(serial(identity)),
        arm="bilinear_four_combined",
        positions=42,
        writes="mock only",
        selection=False,
        physical=False,
    )


class Policy:
    def __init__(self, pipe, key):
        self.pipe = pipe
        self.identity = key
        self.observed = None

    def evaluate(self, obs, ledger, options, goals, pickup):
        check(
            obs.tick == obs.exposure == 0
            and not any(ledger.issued)
            and ledger.active is None
            and tuple(o.intent for o in options[:7]) == PANEL,
            "Invalid sensor time or intents",
        )
        self.pipe.send_bytes(pack(obs))
        check(self.pipe.poll(120), "Observation worker timed out")
        result = json.loads(self.pipe.recv_bytes(262144))
        check(result["observation"] == obs.key(), "Substituted query")
        self.observed = result
        if not result["supported"]:
            return [Estimate(None, "no_grip_support", {}) for _ in options]
        check(
            result["goal_bytes"] == b"".join(goals[:7]).hex() and len(result["scores"]) == 7,
            "Goal changed",
        )
        rows = []
        for i, s in enumerate(result["scores"]):
            factors = [
                dict(
                    ow=r["response"],
                    survival=r["survival"],
                    mass=[m["p"][i] for m in r["predictors"]],
                )
                for r in result["details"]
            ]
            rows.append(Estimate(s, None, dict(endpoint="release_only", factors=factors)))
        return rows + [Estimate(None, "outside_reset_probe", {}) for _ in options[7:]]


@contextmanager
def policy():
    with process("runtime", gpu=True) as link:
        check(link.recv_bytes(64).decode() == resets()[0]["engine"], "Unexpected prefix predictor")
        for parts in payloads():
            for piece in parts:
                link.send_bytes(piece)
        identity = link.recv_bytes(64).decode()
        check(identity == scope()["model"], "Model identity")
        try:
            yield Policy(link, identity)
        finally:
            try:
                link.send_bytes(b"")
            except (EOFError, BrokenPipeError, ConnectionResetError):
                pass


def receipt(path, key, head):
    items = check_complete(path, key, head)
    data = items[0]["data"]
    check(
        len(items) == 3
        and items[2]["kind"] == "applied"
        and data["skill"] == "GRASP"
        and 0 <= data["selected"] < 7
        and data["goals"][data["selected"]] == data["goal"],
        "Unsupported or vetoed invocation",
    )
    raw = items[1]["data"]
    check(
        items[0]["ns"] < items[1]["ns"]
        and raw["wire"] == data["wire"]
        and raw["target"] == items[2]["data"]["readback"],
        "Write before durable lock",
    )
    return dict(
        observation=data["observation"],
        selected=data["selected"],
        goal=data["goal"],
        wire=data["wire"],
        scores=data["scores"][:7],
        raw=digest(np.array(raw["raw"], "<f4").tobytes()),
        target=raw["target"],
        trial=digest(serial([r["data"] for r in items[:1]])),
    )


def run(replay=False):
    rows = registered()["route_fit"]
    _, keys = resets()
    cfg = scope()
    if not replay:
        sign(LOCK, dict(cfg, stamp=time.time_ns()))
    auth = signed(LOCK)
    check(auth.pop("stamp") > signed(assemble.BUNDLE)["stamp"] and auth == cfg, "Unknown policy")
    records = []
    heads = []
    with TemporaryDirectory(
        prefix="rw226-verify-"
    ) as scratch, policy() as remote, isolated_actor() as actor:
        folder = Path(scratch) if replay else PATH
        if not replay:
            folder.mkdir(exist_ok=False)
        for n, r in enumerate(rows):
            obs = start(r)
            writer = MockWriter(obs)
            path = folder / f"{n:02d}.jsonl"
            with Journal(path, remote.identity) as book:
                Controller(remote, actor, writer, book).step(obs)
            detail = receipt(path, remote.identity, book.head)
            prior = keys[r["slot"]]
            check(
                writer.calls == 1
                and detail["target"] == writer.register.tobytes().hex()
                and remote.observed["prefix"] == prior["prefix"]
                and remote.observed["station"] == prior["station"]
                and detail["observation"] == prior["observation"],
                "Unexpected observation or write",
            )
            records.append(detail)
            heads.append(book.head)
            if (n + 1) % 7 == 0:
                print("Reset decisions and actor writes", n + 1, flush=True)
    data = before.verify_decisions()
    scores = stable.scores(data)[0, 4, NAMES.index("combined")]
    delta = float(abs(np.array([r["scores"] for r in records]) - scores).max())
    same = np.array_equal([r["selected"] for r in records], scores.argmax(-1))
    proof = dict(
        scope=digest(LOCK),
        records=records,
        max_score_error=delta,
        exact_choices=bool(same),
        physical=False,
    )
    if not replay:
        sign(RESULT, dict(proof, stamp=time.time_ns(), heads=heads))
    saved = signed(RESULT)
    logged = saved.pop("heads")
    check(
        saved.pop("stamp") > signed(LOCK)["stamp"]
        and saved == proof
        and [receipt(PATH / f"{n:02d}.jsonl", cfg["model"], h) for n, h in enumerate(logged)]
        == records,
        "Nonreproducible invocation",
    )
    check(same and delta <= 1e-6, "Reset model diverged")
    print("Batch agreement", same, delta, flush=True)


if __name__ == "__main__":
    run()
