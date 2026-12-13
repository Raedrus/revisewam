"""Verify the write-once online observations before joining terminal grades."""
import numpy as np
from training.fixture_b_zeroshot.common import load_local, seal
from training.revision_qualification.trace_check import _decision
from training.revision_sliding.audit import camera, no_files, replay_place
from training.rack_skills import tip_pose
from .study import Step90, OUT, read, write, require, verify, digest, COMMANDS
from .endpoints import STEP, LIMIT


def reconstruct(images, reset, lift, q_lift, history, offset):
    """Independent reconstruction. No trial identity, grade, or pose metadata."""
    loc, delta, commands, released = replay_place(*images, reset, lift, q_lift, offset, history)
    axis = loc["rack_axis"] / np.linalg.norm(loc["rack_axis"])
    target = loc["nest_xy"] + delta * .001 * axis
    decision = _decision(history, target)[0]
    xy = None
    if len(history) > STEP:
        xy = float(np.linalg.norm(1000 * (tip_pose(history[STEP])[0][:2] - target)))
    return commands, released, decision, xy


def check_branch(job, cmd, decision_hash, offset):
    tid = job["branches"][str(cmd)]
    trial = OUT / "trials" / tid
    folder = OUT / "audit/instrumentation" / tid
    receipt_path = OUT / "audit/attempts" / tid / "receipt.json"
    receipt = read(receipt_path)
    trace = read(folder / "trace.json")
    require(trace["receipt"] == digest(receipt_path) and
            trace["trial_id"] == receipt["trial_id"] == tid and
            trace["command_mm"] == receipt["command_mm"] == cmd and
            trace["decision_hash"] == decision_hash == receipt["decision_seal_sha256"] and
            trace["scene_id"] == receipt["scene_id"] == job["scene_id"], "Trial lineage")
    verify(folder, trace["files"])
    for name in ("lift-wrist.png", "encoders.npz"):
        path = f"trials/{tid}/{name}"
        verify(OUT, {path: receipt["files_sha256"][path]})
    live = OUT / "signals" / f"{tid}.json"
    result = dict(trial=tid, reset=job["reset"], command=cmd, available=False,
                  decision=None, xy_mm=None, warning=None, released=False, steps=0)
    with np.load(folder/"sensors.npz", allow_pickle=False) as a, np.load(
                trial/"encoders.npz", allow_pickle=False) as b:
        reset = a["q_reset"]
        require(np.array_equal(reset, b["q_start"]), "Reset drift")
        if "q_place" not in a:
            require(trace["place"] is None and not live.exists(), "Missing PLACE")
            return result
        q, ticks, targets = a["q_place"], a["ticks"], a["targets"]
        q_lift, arrival = b["q_lift"], b["q_arrival_hist"][-1]
    frames = trace["frames"]
    require(len(q) == len(targets)+1 and np.array_equal(q[0], arrival) and
            np.array_equal(ticks, frames[2]["tick"] + np.arange(len(q))), "Tick drift")
    images = [camera(folder/f"reset-{v}.png") for v in ("workspace", "wrist")]
    lift = camera(trial/"lift-wrist.png")
    with no_files():
        replay, released, decision, xy = reconstruct(images, reset, lift, q_lift, q, offset)
    require(np.array_equal(replay, targets) and released == trace["place"]["released"],
            "Frozen PLACE replay changed")
    result.update(steps=len(targets), released=released, decision=decision)
    require(live.exists() == (xy is not None), "Missing or unexpected live reading")
    if xy is not None:
        record = read(live)
        require(record["step"] == STEP and frames[2]["host_ns"] < record["host_ns"] < frames[3]["host_ns"]
                and abs(record["xy_mm"]-xy) < 1e-10 and record["warning"] == (xy >= LIMIT),
                "Live measurement mismatch")
        if decision >= STEP:
            result.update(available=True, xy_mm=record["xy_mm"], warning=record["warning"],
                          tick=int(ticks[STEP]), arrival_tick=int(ticks[0]))
    return result


def run():
    study = Step90()
    plan = study.plan()
    sha, _ = study.choices(plan)
    offset = load_local("step90_offset", "outputs/mini-pilot-v2/held_offset.py").held_offset
    rows = [check_branch(j, c, sha, offset)
            for j in sorted(plan["scenes"], key=lambda x:x["reset"]) for c in COMMANDS]
    expected = {r["trial"] for r in rows if r["steps"] >= STEP}
    require({f.stem for f in (OUT/"signals").glob("*.json")} == expected, "Signal set mismatch")
    path = OUT / "before-grades.json"
    lock = OUT / "measurement-lock.json"
    paths = [path, OUT/"decisions.sha256.json", OUT/"issued.json", OUT/"manifest.json",
             *sorted((OUT/"signals").glob("*.json")),
             *sorted((OUT/"audit/instrumentation").glob("*/trace.json"))]
    if not lock.exists():
        require(not (OUT/"results").exists(), "Premature evaluation")
        write(path, rows)
        write(lock, seal(OUT, [p.relative_to(OUT) for p in paths]))
    require(read(path) == rows and read(lock) == seal(OUT, [p.relative_to(OUT) for p in paths]),
            "Sealed observation drift")
    print(len(rows), "branches verified,", sum(r["steps"] for r in rows),
          "commands reproduced. Measurement lock", digest(lock))


if __name__ == "__main__":
    run()
