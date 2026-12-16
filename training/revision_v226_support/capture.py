"""Trusted host for a crossed GRASP and CARRY intervention. No PLACE, contact or outcome oracle."""

from pathlib import Path
import cv2, numpy as np
import sys, os, time, shutil, traceback
from training.revision_v2.collect import lease
from training.revision_v21 import executor
from training.revision_v21.journal import claim, consumed
from training.revision_v21.recovery import host_available
from training.revision_v22.release_rollin import resource_check
from training.revision_v22.response import Logged
from training.revision_v22.contracts import PickupV2, check, digest, load, publish
from training.revision_v225.practice import Upstream, EndPickup, motor
from .registration import base, config, registered, PLAN, SIGN, LOCK, STORE, OUT


class Trace(base.Trace):
    def step(self, target):
        check(self.stage in (0, 1), "Attempted unauthorized motion")
        begin = time.monotonic_ns()
        super().step(target)
        self.timestamps.append((begin, time.monotonic_ns()))


def execute(env, row, folder, actor, cfg):
    start = time.monotonic_ns()
    tr = Trace(Logged(env), folder, env.prepare(row), "actor", native=False)
    tr.timestamps = []
    tr.info.update(role=row["role"], bundle=cfg["bundle"])
    with (folder / "readback.bin").open("xb", buffering=0) as tr.actual:
        try:
            status = executor.execute(tr, PickupV2(*row["goal"]), Upstream(actor), "P1")
        except EndPickup:
            check(
                tr.info["arrived"] is True and tr.info["boundaries"]["arrival"] == len(tr.targets),
                "Bad exit",
            )
            status = "pickup_only"
        check(
            status != "withdrawn" and len(tr.timestamps) == len(tr.targets) == len(tr.env.rows),
            "Forbidden stage or missing target",
        )
        publish(
            folder / "timing.json",
            dict(begun=start, ticks=tr.timestamps, ended=time.monotonic_ns()),
        )
        tr.finish(status)
    return len(tr.targets)


def pending(batch, rows):
    check(0 <= batch < 4 and not LOCK.exists(), "Closed session")
    seen = {x.name for x in STORE.iterdir()} if STORE.exists() else set()
    check(seen == {r["slot"] for r in rows[: len(seen)]}, "Non-prefix population")
    for r in rows[: len(seen)]:
        check(consumed(STORE / r["slot"], r, digest(SIGN)), "Cannot replace an interrupted start")
    remaining = rows[len(seen) :]
    check(not remaining or remaining[0]["batch"] >= batch, "Skipped earlier attempts")
    return [r for r in remaining if r["batch"] == batch]


def worker(batch):
    cfg = config()
    rows, book = registered()
    todo = pending(batch, rows)
    if not todo:
        return
    limit = cfg["resources"]
    deadline = book.stamp + limit["deadline_s"] * 10**9
    cv2.setNumThreads(1)
    Path("/proc/self/oom_score_adj").write_text("850")
    with lease(1):
        resource_check()
        check(
            time.time_ns() < deadline
            and shutil.disk_usage(OUT).free
            > limit["disk_floor_bytes"] + len(rows) * limit["estimated_max_per_attempt_bytes"],
            "Storage or time",
        )
        with motor() as actor:
            check(actor.identity == digest(base.ACTORS), "Actor mismatch")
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
                    host_available() >= 14000
                    and shutil.disk_usage(OUT).free
                    > limit["disk_floor_bytes"] + limit["estimated_max_per_attempt_bytes"],
                    "Pause before assignment",
                )
                folder = STORE / r["slot"]
                claim(folder, r, digest(SIGN))
                began = time.monotonic()
                ticks = execute(env, r, folder, actor, cfg)
                print(
                    "SEALED",
                    batch,
                    28 - len(todo) + i + 1,
                    ticks,
                    round(time.monotonic() - began, 3),
                    flush=True,
                )


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]))
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
