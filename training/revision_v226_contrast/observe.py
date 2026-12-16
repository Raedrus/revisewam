"""After predictions are sealed, reconstruct sensor events and measured arrival grips."""

from collections import Counter
import numpy as np
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.feedback import lift_ok
from training.revision_v2.replay import camera, unpack
from training.revision_v2.sensors import pickup_frame, tip_pose, finger_gap_m
from training.revision_v22.contracts import check, load, digest, verify, PANEL
from training.revision_v22.events import reduce_events, Scope, SKILLS
from training.revision_v22 import joint_audit
from training.revision_v226_camera.readout import signed
from training.revision_v226_support import sources, measure
from training.revision_v226_redesign import inputs
from . import registration as reg, capture, lineage, forecast, protocol as host

FILE = reg.REPORT / "observations.json"


def consequence(status, opening, withdrawal):
    if status in ("interrupted", "sensor_fault", "missing"):
        return None
    if status != "withdrawn":
        return False
    if opening is False or withdrawal is False:
        return False
    if opening is None or withdrawal is None:
        return None
    return True


def read(i, r, b, pre, q, net, models):
    f = lineage.recorded(r)
    src = b.sources[r["slot"]]
    j = reg.config()["panel_mm"].index(r["goal"])
    check(
        q["slot"] == pre["slot"] == r["slot"]
        and pre["source"] == src.payload
        and q["usable"] == pre["usable"],
        "Missing prediction",
    )
    item = dict(
        slot=r["slot"],
        index=j,
        source=src.payload,
        exact=False,
        accepted=False,
        available=False,
        hand=None,
        clear=None,
        status="interrupted",
        rgb="u",
        opening=None,
        withdrawal=None,
        sustained=None,
        lift=False,
    )
    if src.state == "interrupted":
        return item
    verify(f, load(f / "seal.json"))
    start = sources.initial(f)
    motion = unpack(f / "motion.npz")
    info = load(f / "outcome.json")
    goal = load(f / "command.json")
    blind = signed(capture.receipt(f, capture.BLIND))
    status = info["status"]
    check(
        start.key() == pre["observation"]
        and goal["source"] == info["source"] == "actor"
        and goal["goal"] == r["goal"]
        and info["actor"] == digest(reg.base.ACTORS)
        and info["bundle"] == load(reg.PLAN)["bundle"]
        and info["arm"] == r["arm"] == "P1"
        and not info["assistance"]
        and not info["engineered_control"]
        and blind["seal"] == src.payload
        and blind["slot"] == r["slot"]
        and blind["answer"] in ("m", "s", "u")
        and info["finished"] < blind["stamp"] < src.finished,
        "Sensor or actor provenance",
    )
    xyz, axis = pickup_frame(start.workspace, start.wrist, start.history[-1])
    check(
        np.array_equal(xyz, goal["local"]["tab_xyz"])
        and np.array_equal(axis, goal["local"]["tab_axis"])
        and np.array_equal(start.history[-1], motion["q"][0]),
        "Different start",
    )
    expected = grasp_goal(goal["local"], PANEL[j]).tobytes().hex()
    exact = q["usable"] and expected == q["goals"][j]
    check(exact or not q["usable"], "Projected and executed argument differ")
    # The unqualified reviewer may be inspected but does not enter event reduction.
    ev = reduce_events(
        Scope(SKILLS, True),
        joint_audit.turns(motion, info),
        motion["q"],
        motion["targets"],
        joint_audit.termination(status),
        "u",
    )
    check(ev.S.value is None and ev.Y.value is not True, "Seat path enabled")
    end = motion["q"][-1]
    item.update(
        status=status,
        exact=exact,
        goal=expected,
        xyz=xyz.tolist(),
        axis=axis.tolist(),
        initial_joints=motion["q"][0].tolist(),
        lift=ev.L.value,
        opening=ev.O.value,
        withdrawal=ev.W.value,
        sustained=ev.H.value,
        clear=consequence(status, ev.O.value, ev.W.value),
        events=ev.pack(),
        rgb=blind["answer"],
        blind=digest(capture.receipt(f, capture.BLIND)),
        final_gap_mm=finger_gap_m(end) * 1000,
        tip_z_mm=float(tip_pose(end)[0][2]) * 1000,
    )
    t = info["boundaries"].get("arrival")
    if t is None:
        return item
    check(
        t >= 4 and motion["stage"][t - 1] == 1 and lift_ok(motion["q"][info["boundaries"]["lift"]]),
        "Not a carried grip",
    )
    views = [camera(f / ("arrival-" + v + ".png")) for v in ("workspace", "wrist", "comparison")]
    hand = measure.read_hand(*views, motion["q"][t - 4 : t + 1].copy(), net, models)
    check(hand["gate"] is info["arrived"], "Handoff changed")
    item.update(hand=hand, accepted=hand["gate"] is True, available=exact and hand["gate"] is True)
    return item


def run(rows, b, replay=False):
    ranking = signed(forecast.RANK)
    proof, _ = forecast.frozen(rows)
    check(
        ranking["forecasts"] == digest(forecast.FORECAST)
        and proof["stamp"] < ranking["stamp"]
        and not ranking["execution"],
        "Early unblinding",
    )
    pre = signed(forecast.START)
    net = inputs.dino()
    models = measure.encoders()
    obs = []
    for i, (row, t, q) in enumerate(zip(rows, pre["records"], proof["records"], strict=True)):
        obs.append(read(i, row, b, t, q, net, models))
        if (i + 1) % 14 == 0:
            print("Measured", i + 1, flush=True)
    host.write(
        FILE,
        dict(
            rank=digest(forecast.RANK),
            source=digest(lineage.LINE),
            records=obs,
            qualified=False,
            seat_signal=False,
        ),
        ranking["stamp"],
        replay,
    )
    print("Sensor exits", Counter(r["status"] for r in obs), flush=True)
