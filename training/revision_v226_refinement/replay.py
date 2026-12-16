"""Reproduce the signed forecasts from a single native observation in an isolated process."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from training.revision_v22.contracts import check, digest, hashes, serial
from training.revision_v226_camera.readout import signed
from training.revision_v226_transfer import dispatch as previous, protocol as old, factual, events
from . import study, menus, bundle

LOCK = study.REPORT / "invocation-scope.json"
FILE = study.REPORT / "invocations.json"
COMMANDS = study.REPORT / "commands.json"
JOURNAL = study.OUT / "journal"


def scope():
    root = old.resets()[0]["engine"]
    key = digest(serial([root, *(digest(b"".join(x)) for x in bundle.payloads())]))
    files = hashes(
        [
            study.HERE / "runtime.py",
            study.HERE / "replay.py",
            menus.RESULT,
            bundle.FILE,
            old.DIR / "dispatch.py",
            old.DIR / "factual.py",
            old.DIR / "runtime.py",
        ]
    )
    return dict(model=key, files=files, arm="bilinear_combined_scene", writes="mock", motion=False)


@contextmanager
def policy(expected):
    with bundle.worker("runtime", gpu=True) as link:
        check(link.recv_bytes(64).decode() == old.resets()[0]["engine"], "Wrong predictor")
        for packet in bundle.payloads():
            for buf in packet:
                link.send_bytes(buf)
        check(link.recv_bytes(64).decode() == expected, "Incorrect weights")
        try:
            yield previous.Policy(link, expected)
        finally:
            try:
                link.send_bytes(b"")
            except (BrokenPipeError, ConnectionResetError, EOFError):
                pass


def run(again=False):
    cfg = scope()
    stamp = study.commit(LOCK, cfg, again, signed(bundle.FILE)["stamp"])
    rows = old.registered()["route_fit"]
    _, meta = old.resets()
    records = []
    heads = []
    with TemporaryDirectory(prefix="i07-replay-") as scratch, policy(
        cfg["model"]
    ) as actor_input, previous.isolated_actor() as actor:
        folder = Path(scratch) if again else JOURNAL
        if not again:
            folder.mkdir(exist_ok=False)
        for i, r in enumerate(rows):
            o = old.start(r)
            writer = previous.MockWriter(o)
            path = folder / f"{i:02d}.jsonl"
            with previous.Journal(path, actor_input.identity) as journal:
                previous.Controller(actor_input, actor, writer, journal).step(o)
            receipt = previous.receipt(path, cfg["model"], journal.head)
            reset = meta[r["slot"]]
            check(
                writer.calls == 1
                and receipt["target"] == writer.register.tobytes().hex()
                and actor_input.observed["prefix"] == reset["prefix"]
                and actor_input.observed["station"] == reset["station"]
                and receipt["observation"] == reset["observation"],
                "Sensor replay drift",
            )
            records.append(receipt)
            heads.append(journal.head)
            if (i + 1) % 7 == 0:
                print("Isolated GRASP decisions", i + 1, flush=True)
    batch = np.array(signed(menus.RESULT)["menu"]["scores"])[0, 0, -1]
    difference = float(abs(np.asarray([x["scores"] for x in records]) - batch).max())
    exact = bool(np.array_equal(batch.argmax(-1), [x["selected"] for x in records]))
    if again:
        heads = signed(FILE)["heads"]
    evidence = dict(
        scope=digest(LOCK),
        records=records,
        heads=heads,
        error=difference,
        exact=exact,
        physical=False,
    )
    study.commit(FILE, evidence, again, stamp)
    check(difference <= 1e-6 and exact, "Application differs from batch")
    commands(again)


def commands(again):
    data = signed(FILE)
    check(data["exact"] and data["scope"] == digest(LOCK), "Uncommitted decisions")
    stamp = data["stamp"]
    ref = signed(events.TRUTH)["route"]
    roll = []
    with previous.isolated_actor() as actor:
        for i, (r, item, head, tag) in enumerate(
            zip(old.registered()["route_fit"], data["records"], data["heads"], ref, strict=True)
        ):
            check(
                item == previous.receipt(JOURNAL / f"{i:02d}.jsonl", signed(LOCK)["model"], head),
                "Journal changed",
            )
            roll.append(factual.replay(r, item, tag, actor))
    out = dict(
        scope=digest(FILE),
        items=roll,
        matches=sum(x["same_goal"] for x in roll),
        commands=sum(x["commands"] for x in roll),
        physical_executions=0,
    )
    study.commit(COMMANDS, out, again, stamp)
    print(
        "Verified command traces",
        out["matches"],
        out["commands"],
        "score error",
        data["error"],
        flush=True,
    )


if __name__ == "__main__":
    run()
