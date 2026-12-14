"""External instrument. Only run against a previously closed, immutable decision.

No policy, reviewer, trainer, scheduler or selection code imports this module.
"""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import check, digest, load
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose, finger_gap_m
from training.fixture_seat_evaluation.terminal import score_terminal
from .contracts import REPORT, OUT, HERE, once


def grade(slot,seal):
    folder=OUT/"slots"/slot
    check(digest(folder/"seal.json")==seal,"Changed input")
    files=load(folder/"seal.json")
    for k in ("motion.npz","outcome.json"):
        check(digest(folder/k)==files[k],"Changed terminal record")
    info=load(folder/"outcome.json")
    if info["status"]!="withdrawn":
        return dict(success=False,status=info["status"],object_only=None,scored=False)
    p=OUT/"audit_only"/(slot+".json")
    audit=load(p)
    check(audit["seal"]==seal,"Detached grade")
    q=np.asarray(audit["q"],np.float32)
    with np.load(folder/"motion.npz",allow_pickle=False) as m:
        check(np.array_equal(m["q"][-1],q),"Unsynchronized settlement")
    result=score_terminal(audit["state"],envelope(audit["boxes"]),
                          tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
    return dict(success=bool(result["success"]),status=result["status"],scored=True,
                object_only=all(v for k,v in result["checks"].items() if k!="gripper_clear"),
                checks={k:bool(v) for k,v in result["checks"].items()},source=digest(p))


def summary(rows):
    return dict(n=len(rows),physical=sum(r["success"] for r in rows),
                object_only=sum(r["object_only"] is True for r in rows),
                sensor=sum(r["Y"] is True for r in rows),
                false_credit=sum(r["Y"] is True and not r["success"] for r in rows),
                missed_credit=sum(r["Y"] is not True and r["success"] for r in rows),
                status=dict(Counter(r["status"] for r in rows)))


def screen():
    source=REPORT/"place-screen.json"
    d=load(source)
    check(d["source"]==digest(HERE/"screen.py") and len(d["rows"])==144 and "disposition" in d["decision"],
          "Close sensor-only decision first")
    check(len({r["slot"] for r in d["rows"]})==144,"Duplicate attempt")
    rows=[]
    for r in d["rows"]:
        row={k:r[k] for k in ("slot","match","draw","layout","arm","goal","Y","matched")}
        rows.append(dict(row,**grade(r["slot"],r["seal"])))
    by={arm:summary([r for r in rows if r["arm"]==arm]) for arm in sorted({r["arm"] for r in rows})}
    once(REPORT/"place-external.json",dict(sensor_decision=digest(source),source=digest(HERE/"audit.py"),
             scope="Scoring only. No selection or calibration.",totals=by,rows=rows))
    print(by)


if __name__=="__main__":
    screen()
