"""Stationary acquisition. No motor inference, stepping after preparation, or simulator grades."""

from pathlib import Path
import os
import shutil
import sys
import time
import traceback
import cv2
import numpy as np

from training.revision_v2.collect import lease
from training.revision_v21.recovery import host_available
from training.revision_v22.contracts import Observation22, check, digest, load, publish
from training.revision_v22.release_rollin import resource_check
from .protocol import OUT, STORE, PLAN, SIGN, LOCK, registered


def png(rgb):
    ok, buffer = cv2.imencode(
        ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    check(ok, "PNG encoding")
    return buffer.tobytes()


def capture(env, row, plan):
    folder = STORE / row["slot"]
    publish(
        folder / "started.json",
        dict(slot=row["slot"], allocation=digest(SIGN), begun=time.time_ns()),
    )
    hist = env.prepare(row)
    rest = env.rest[0].detach().cpu().numpy().copy()
    packet = {}
    for i in range(plan["captures"]):
        if i:
            env.warm(plan["between_captures_render_only"])
        rgb, q = env.capture()
        check(np.array_equal(hist[-1], q), "Stationary joint mismatch")
        obs = Observation22(rgb["workspace"], rgb["wrist"], hist, rest, 0, 0)
        for name in ("workspace", "wrist"):
            publish(folder / f"{i}-{name}.png", png(getattr(obs, name)))
        packet[str(i)] = obs.key()
    publish(folder / "robot.json", dict(history=hist.tolist(), previous=rest.tolist(), keys=packet))
    files = {p.name: digest(p) for p in folder.iterdir()}
    publish(folder / "seal.json", dict(files=files, finished=time.time_ns()))


def worker(batch):
    rows, book = registered()
    cfg = load(PLAN)
    deadline = book.stamp + cfg["deadline_s_after_registration"] * 10**9
    check(0 <= batch < 4 and not LOCK.exists(), "Invalid or closed session")
    for r in rows:
        if r["batch"] < batch:
            check((STORE / r["slot"] / "seal.json").is_file(), "Pending earlier session")
        else:
            check(not (STORE / r["slot"]).exists(), "Started slot, no repeat")
    todo = [r for r in rows if r["batch"] == batch]
    check(len(todo) == 6, "Session size")
    cv2.setNumThreads(1)
    Path("/proc/self/oom_score_adj").write_text("850")
    with lease(1):
        resource_check()
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(
            headless=True,
            enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false",
        )
        from sim.revisewam_v2.preparation import make

        env = make(cfg["batches"][batch])
        for j, r in enumerate(todo):
            check(
                host_available() >= 5000
                and shutil.disk_usage(OUT).free > 15_000_000_000
                and time.time_ns() < deadline,
                "Resource or time reserve",
            )
            capture(env, r, cfg)
            print("SEALED", batch, j + 1, flush=True)


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]))
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
