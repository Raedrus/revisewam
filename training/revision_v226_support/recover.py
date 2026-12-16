"""Continuation from a signed incomplete prefix. Do not alter or retry an interrupted trial."""

from pathlib import Path
import time, sys, os, traceback, shutil
import cv2
from training.revision_v22.contracts import ROOT, digest, hashes, check, load, verify
from training.revision_v226_camera.readout import sign, signed
from . import registration as reg, capture

PLAN = ROOT / "plans/revision-v226-support-recovery.json"
LEDGER = reg.REPORT / "interruptions"


def seal_files(folder):
    check(
        folder.is_dir()
        and not (folder / "seal.json").exists()
        and (folder / "started.json").exists(),
        "Not an interrupted attempt",
    )
    check(
        all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "Unrecognized incident contents",
    )
    return {p.name: digest(p) for p in folder.iterdir()}


def bindings():
    return hashes(
        [
            PLAN,
            reg.SIGN,
            reg.PLAN,
            reg.DIR / "recover.py",
            reg.DIR / "capture.py",
            reg.REPORT / "prediction-scope.json",
        ]
    )


def recorded(rows):
    seen = {}
    for path in sorted(LEDGER.glob("*.json")):
        item = signed(path)
        n = item["index"]
        r = rows[n]
        f = reg.STORE / r["slot"]
        check(
            path.name == f"{n:03d}.json"
            and n not in seen
            and r["slot"] == item["slot"]
            and item["files"] == seal_files(f)
            and item["scope"] == bindings()
            and item["prefix"]
            == [
                (
                    digest(reg.STORE / z["slot"] / "seal.json")
                    if i not in seen
                    else digest(LEDGER / f"{i:03d}.json")
                )
                for i, z in enumerate(rows[:n])
            ],
            "Interruption or original evidence changed",
        )
        check(load(f / "started.json")["started_ns"] < item["stamp"], "Incident timing")
        seen[n] = item
    return seen


def charge(reason):
    cfg = load(PLAN)
    check(
        cfg["parent"] == digest(reg.SIGN)
        and cfg["readout"] == digest(reg.REPORT / "prediction-scope.json")
        and not reg.LOCK.exists(),
        "Wrong scope",
    )
    rows, _ = reg.registered()
    seen = recorded(rows)
    dirs = {p.name for p in reg.STORE.iterdir()}
    i = len(dirs) - 1
    check(
        i >= 0 and dirs == {r["slot"] for r in rows[: i + 1]} and i not in seen,
        "Not a fresh prefix",
    )
    prefix = []
    for k, r in enumerate(rows[:i]):
        f = reg.STORE / r["slot"]
        if k in seen:
            prefix.append(digest(LEDGER / f"{k:03d}.json"))
        else:
            check(capture.consumed(f, r, digest(reg.SIGN)), "Missing signed source")
            prefix.append(digest(f / "seal.json"))
    row = rows[i]
    folder = reg.STORE / row["slot"]
    started = load(folder / "started.json")
    check(
        started["slot"] == row["slot"]
        and started["authority"] == digest(reg.SIGN)
        and started["role"] == reg.ROLE,
        "Bad interrupted lease",
    )
    sign(
        LEDGER / f"{i:03d}.json",
        dict(
            index=i,
            slot=row["slot"],
            stamp=time.time_ns(),
            scope=bindings(),
            reason=reason,
            prefix=prefix,
            files=seal_files(folder),
            retry=False,
            completed=False,
        ),
    )
    check(i in recorded(rows), "Interrupted attempt lost")
    print("Preserved", i + 1, "remaining", len(rows) - i - 1, flush=True)


def pending(batch, rows):
    check(0 <= batch < 4 and not reg.LOCK.exists(), "Closed or wrong batch")
    interrupted = recorded(rows)
    check(interrupted and min(interrupted) == 40, "Missing original interruption")
    dirs = {x.name for x in reg.STORE.iterdir()}
    check(dirs == {r["slot"] for r in rows[: len(dirs)]}, "Non-prefix coverage")
    for i, r in enumerate(rows[: len(dirs)]):
        if i not in interrupted:
            check(capture.consumed(reg.STORE / r["slot"], r, digest(reg.SIGN)), "Unresolved start")
    remain = rows[len(dirs) :]
    check(not remain or remain[0]["batch"] >= batch, "Skipped earlier attempt")
    return [r for r in remain if r["batch"] == batch]


def worker(batch):
    cfg = reg.config()
    rows, book = reg.registered()
    todo = pending(batch, rows)
    if not todo:
        return
    limit = cfg["resources"]
    deadline = book.stamp + limit["deadline_s"] * 10**9
    cv2.setNumThreads(1)
    Path("/proc/self/oom_score_adj").write_text("850")
    with capture.lease(1):
        capture.resource_check()
        check(
            time.time_ns() < deadline
            and shutil.disk_usage(reg.OUT).free
            > limit["disk_floor_bytes"] + len(rows) * limit["estimated_max_per_attempt_bytes"],
            "Storage or time",
        )
        with capture.motor() as actor:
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
                    capture.host_available() >= 14000
                    and shutil.disk_usage(reg.OUT).free
                    > limit["disk_floor_bytes"] + limit["estimated_max_per_attempt_bytes"],
                    "Pause before assignment",
                )
                folder = reg.STORE / r["slot"]
                capture.claim(folder, r, digest(reg.SIGN))
                began = time.monotonic()
                ticks = capture.execute(env, r, folder, actor, cfg)
                print(
                    "SEALED",
                    batch,
                    28 - len(todo) + i + 1,
                    ticks,
                    round(time.monotonic() - began, 3),
                    flush=True,
                )


if __name__ == "__main__":
    if sys.argv[1] == "charge":
        charge(sys.argv[2])
    else:
        try:
            worker(int(sys.argv[1]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
