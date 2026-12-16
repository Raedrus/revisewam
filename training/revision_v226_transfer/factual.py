"""Recorded actuator audit. Only trajectories with a byte-identical selected intent can be replayed."""

import time
import numpy as np
from training.revision_v2.contracts import ControlV2
from training.revision_v2.replay import unpack
from training.revision_v2.actuator import dispatch as limit
from training.revision_v21.executor import LOG
from training.revision_v21.invocation import START, CONTINUE
from training.revision_v22.clearance_replay import written
from training.revision_v22.contracts import check, digest, load, serial, PANEL
from training.revision_v226.control_replay import isolated_actor
from training.revision_v226.boundary import localize
from training.revision_v226_camera.readout import sign, signed
from .protocol import REPORT, registered, start, source, GOALS
from . import dispatch, events

PROOF = REPORT / "commands.json"


def replay(row, decision, actual, actor):
    obs = start(row)
    pickup = localize(obs)
    check(
        decision["observation"] == obs.key() and row["slot"] == actual["slot"],
        "Wrong recorded reset",
    )
    goal = bytes.fromhex(decision["goal"])
    check(goal == pickup.goal(PANEL[decision["selected"]]), "Incompatible handoff")
    match = goal == pickup.goal(PANEL[GOALS.index(actual["goal"])])
    result = dict(
        slot=row["slot"],
        same_goal=match,
        selected=decision["selected"],
        recorded=GOALS.index(actual["goal"]),
        commands=0,
    )
    if not match:
        return result
    f = source(row, ("motion.npz", "issued.bin", "readback.bin", "images.npz", "motor.bin"))
    m = unpack(f / "motion.npz")
    commands = written(f, m)
    crops = unpack(f / "images.npz")["crops"]
    measured = np.fromfile(f / "motor.bin", dtype=LOG)
    use = np.flatnonzero(m["stage"] == 0)
    check(
        len(use) > 0
        and np.array_equal(use, np.arange(len(use)))
        and np.array_equal(m["initial"][-1], m["q"][0]),
        "No matched GRASP prefix",
    )
    hist = np.vstack((m["initial"][:-1], m["q"]))
    prev = m["rest"].copy()
    rolled = []
    for t in range(len(use)):
        i = int(m["frames"].searchsorted(t, side="right")) - 1
        check(i >= 0 and 0 <= t - m["frames"][i] < 3, "No fresh camera history")
        quote = ControlV2(
            hist[t : t + 5],
            prev,
            crops[i, 1],
            crops[i, 0],
            t,
            int(m["frames"][i]),
            0,
            np.frombuffer(goal, "<f4").copy(),
        )
        raw, wire = actor.predict(quote, pickup.pixels, START if t == 0 else CONTINUE)
        target = limit(quote.q[-1], raw[:8])
        if t == 0:
            check(
                wire == decision["wire"]
                and digest(raw.tobytes()) == decision["raw"]
                and target.tobytes().hex() == decision["target"],
                "First proposal differs",
            )
        check(
            measured[t]["stage"] == 0
            and not measured[t]["override"]
            and np.array_equal(raw[:152], measured[t]["raw"][:152])
            and np.array_equal(target, measured[t]["target"])
            and target.tobytes() == commands[t].tobytes(),
            "Divergent actor proposal, bounded target or readback",
        )
        prev = target
        rolled.append(target.tobytes())
    return dict(result, commands=len(rolled), sha=digest(b"".join(rolled)))


def compute():
    saved = signed(dispatch.RESULT)
    trace = signed(events.TRUTH)["route"]
    check(
        saved["scope"] == digest(dispatch.LOCK)
        and saved["exact_choices"]
        and saved["max_score_error"] <= 1e-6
        and len(trace) == 42,
        "No valid prior decision",
    )
    scope = dispatch.scope()
    check(signed(dispatch.LOCK)["model"] == scope["model"], "Wrong selector")
    summaries = []
    with isolated_actor() as actor:
        for i, (r, d, a, head) in enumerate(
            zip(registered()["route_fit"], saved["records"], trace, saved["heads"], strict=True)
        ):
            check(
                d == dispatch.receipt(dispatch.PATH / f"{i:02d}.jsonl", scope["model"], head),
                "Missing invocation",
            )
            summaries.append(replay(r, d, a, actor))
    return dict(
        scope="Historical same-goal GRASP replay only",
        decisions=digest(dispatch.RESULT),
        events=digest(events.TRUTH),
        items=summaries,
        matched=sum(r["same_goal"] for r in summaries),
        ticks=sum(r["commands"] for r in summaries),
        new_executions=0,
    )


def run(again=False):
    data = compute()
    if not again:
        sign(PROOF, dict(data, stamp=time.time_ns()))
    ref = signed(PROOF)
    check(
        ref.pop("stamp") > signed(dispatch.RESULT)["stamp"] and ref == data, "Changed motor trace"
    )
    print("Exact command matches", data["ticks"], "on matched goals", data["matched"], flush=True)


if __name__ == "__main__":
    run()
