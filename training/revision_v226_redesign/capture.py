"""Charge each assignment once. The I-08 executor stops before PLACE, even on accepted handoffs."""

import time, sys, os, traceback, shutil
from pathlib import Path
from contextlib import contextmanager
import fcntl
import cv2
from training.revision_v22.contracts import check, digest, load, hashes, serial
from training.revision_v226_camera.readout import sign, signed
from . import registration as reg
from training.revision_v226_support import capture as frozen

FAULTS = reg.REPORT / "interruptions"


@contextmanager
def exclusive():
    reg.OUT.mkdir(parents=True, exist_ok=True)
    with (reg.OUT / "capture.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def incident(i):
    return FAULTS / f"{i:03}.json"


def inspect(i, row):
    folder = reg.STORE / row["slot"]
    path = incident(i)
    if not path.exists():
        check(frozen.consumed(folder, row, digest(reg.SIGN)), "Unknown missing attempt")
        return digest(folder / "seal.json")
    note = signed(path)
    check(
        note["allocation"] == digest(reg.SIGN)
        and note["index"] == i
        and note["slot"] == row["slot"]
        and note["files"] == hashes(sorted(folder.iterdir()))
        and not (folder / "seal.json").exists()
        and not note["retry"],
        "Interruption mutation",
    )
    return digest(path)


def pending(rows, batch):
    check(batch in range(5) and not reg.LOCK.exists(), "No capture authority")
    seen = {p.name for p in reg.STORE.iterdir()} if reg.STORE.exists() else set()
    check(seen == {r["slot"] for r in rows[: len(seen)]}, "Non-prefix acquisition")
    for i, r in enumerate(rows[: len(seen)]):
        inspect(i, r)
    tail = rows[len(seen) :]
    check(not tail or tail[0]["batch"] >= batch, "Skipped prefix")
    return [r for r in tail if r["batch"] == batch]


def quarantine(reason):
    with exclusive():
        rows, book = reg.registered()
        seen = {p.name for p in reg.STORE.iterdir()}
        i = len(seen) - 1
        check(
            i >= 0 and seen == {r["slot"] for r in rows[: i + 1]} and not reg.LOCK.exists(),
            "Wrong interrupted prefix",
        )
        r = rows[i]
        folder = reg.STORE / r["slot"]
        check(
            not (folder / "seal.json").exists() and not incident(i).exists(),
            "Completed or previously charged",
        )
        started = load(folder / "started.json")
        check(
            started["slot"] == r["slot"]
            and started["authority"] == digest(reg.SIGN)
            and book.stamp < started["started_ns"],
            "Unknown lease",
        )
        sign(
            incident(i),
            dict(
                index=i,
                slot=r["slot"],
                stamp=time.time_ns(),
                reason=reason,
                retry=False,
                files=hashes(sorted(folder.iterdir())),
                allocation=digest(reg.SIGN),
            ),
        )
        inspect(i, r)
        print("Preserved interrupted assignment", i + 1)


def worker(batch):
    cfg = reg.config()
    rows, book = reg.registered()
    todo = pending(rows, batch)
    if not todo:
        return
    lim = cfg["resources"]
    deadline = book.stamp + lim["deadline_s"] * 10**9
    cv2.setNumThreads(1)
    Path("/proc/self/oom_score_adj").write_text("850")
    with frozen.lease(1):
        frozen.resource_check()
        check(
            time.time_ns() < deadline
            and shutil.disk_usage(reg.OUT).free
            > lim["disk_floor_bytes"] + len(rows) * lim["estimated_max_per_attempt_bytes"],
            "Storage or time",
        )
        with frozen.motor() as actor:
            check(actor.identity == digest(reg.base.ACTORS), "Actor mismatch")
            from isaaclab.app import AppLauncher

            launcher = AppLauncher(
                headless=True,
                enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false",
            )
            from sim.revisewam_v2.preparation import make

            env = make(cfg["batches"][batch])
            for i, r in enumerate(todo):
                check(time.time_ns() < deadline, "Time reserve")
                check(
                    frozen.host_available() >= lim["minimum_launch_host_mib"]
                    and shutil.disk_usage(reg.OUT).free
                    > lim["disk_floor_bytes"] + lim["estimated_max_per_attempt_bytes"],
                    "Pause before assignment",
                )
                folder = reg.STORE / r["slot"]
                frozen.claim(folder, r, digest(reg.SIGN))
                start = time.monotonic()
                ticks = frozen.execute(env, r, folder, actor, cfg)
                print(
                    "SEALED",
                    batch,
                    cfg["sizes"][batch] - len(todo) + i + 1,
                    ticks,
                    round(time.monotonic() - start, 3),
                    flush=True,
                )


if __name__ == "__main__":
    if sys.argv[1] == "charge":
        quarantine(sys.argv[2])
    else:
        try:
            with exclusive():
                worker(int(sys.argv[1]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
