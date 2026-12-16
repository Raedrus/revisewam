"""Trusted post-lock scoring on the executed training branches only."""

import time
import numpy as np
import torch
from training.revision_v22 import joint_audit
from training.revision_v22.events import SKILLS, Scope, reduce_events
from training.revision_v22.contracts import check, serial, digest, load, hashes, ROOT
from training.revision_v226 import provenance as prov
from training.revision_v226_camera.readout import signed, sign
from .protocol import registered, source, GOALS, DIR, OLD, PRACTICE, REPORT
from . import before, after, controls

TRUTH = REPORT / "observed-events.json"


def event(row, tags, tick=None):
    r = tags[row["slot"]]
    role = row["role"]
    check(
        role == r["role"]
        and role in ("B_old_fit", "route_fit")
        and row["parent"] == r["group"]
        and r["layout"] in ("IO", "OI"),
        "Ineligible pairing",
    )
    f = source(row, ("command.json", "motion.npz", "outcome.json"))
    command = load(f / "command.json")
    info = load(f / "outcome.json")
    check(
        info["role"] == role
        and info["source"] == command["source"] == "actor"
        and not info["assistance"]
        and not info["engineered_control"]
        and info["arrived"]
        and r["goal"] == command["goal"]
        and info["arm"] == "P1",
        "Different physical command",
    )
    if tick is not None:
        check(info["boundaries"]["arrival"] == tick, "Wrong handoff time")
    with np.load(f / "motion.npz", allow_pickle=False) as z:
        m = {k: z[k] for k in ("stage", "q", "targets")}
    result = reduce_events(
        Scope(SKILLS, True),
        joint_audit.turns(m, info),
        m["q"],
        m["targets"],
        joint_audit.termination(info["status"]),
        "u",
    )
    check(result.S.value is None and result.A.value is True, "Non-sensor response")
    O, W = result.O.value, result.W.value
    joint = W if O is True else (False if O is False else None)
    path = prov.OUT / "packets" / role / (row["slot"] + ".pt")
    check(digest(path) == row["sha"], "Changed packet")
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if role == "route_fit":
        check(packet["chosen"] == GOALS.index(command["goal"]), "Factual command changed")
        target = packet["branch"]["outcomes"]
    else:
        target = packet["target"]
    check(
        np.array_equal(
            target.numpy(),
            np.array([np.nan if q is None else float(q) for q in (O, W)]),
            equal_nan=True,
        ),
        "Sensor label changed",
    )
    return dict(
        slot=row["slot"],
        parent=row["parent"],
        role=role,
        layout=r["layout"],
        goal=command["goal"],
        opening=O,
        withdrawal=W,
        joint=joint,
        arrival=info["boundaries"]["arrival"],
    )


def collect():
    before.verify_decisions()
    post, _ = after.locked()
    controls.recover()
    roles = registered()
    tags = {r["slot"]: r for r in load(PRACTICE)["rows"] if r["role"] in ("route_fit", "B_old_fit")}
    trace = post["observations"]
    check(
        len(trace) == 42 and [x["slot"] for x in trace] == [r["slot"] for r in roles["route_fit"]],
        "Changed order",
    )
    rows = [event(r, tags, x["arrival"]) for r, x in zip(roles["route_fit"], trace, strict=True)]
    held = [event(r, tags) for r in roles["B_old_fit"]]
    return dict(
        files=hashes(
            [
                DIR / "events.py",
                controls.CROSSED,
                before.DECISIONS,
                after.POST,
                OLD / "source.json",
                ROOT / "training/revision_v22/events.py",
                ROOT / "training/revision_v22/joint_audit.py",
            ]
        ),
        route=rows,
        old=held,
    )


def run(replay=False):
    record = collect()
    if not replay:
        sign(TRUTH, dict(record, stamp=time.time_ns()))
    observed = signed(TRUTH)
    check(
        observed.pop("stamp") > signed(controls.CROSSED)["stamp"] and observed == record,
        "Unbound historical events",
    )
    return record


if __name__ == "__main__":
    run()
