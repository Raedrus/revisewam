"""Closed controls only. Apply the frozen image reviewer to every settled pair.

The primary motor decision is already closed under the incumbent instrument.
No training, threshold change or external score is used by this diagnostic.
"""
from collections import Counter
import cv2
import numpy as np
from training.revision_v2.contracts import load,digest,check,verify
from training.revision_v2.replay import unpack
from .contracts import OUT,REPORT,HERE,once
from .review_isolation import isolated,PROOF
from .review_labels import inputs
from .events import reduce_events


def examine(row,reader):
    f=OUT/"slots"/row["slot"]
    token=dict(id=row["slot"],seal=row["seal"])
    check(digest(f/"seal.json")==token["seal"],"Detached control")
    seal=load(f/"seal.json")
    verify(f,{k:seal[k] for k in ("motion.npz","outcome.json")})
    m=unpack(f/"motion.npz")
    info=load(f/"outcome.json")
    records=dict(**token,arm=row["arm"],incumbent=row["visual"],call="u",held=None,
                 crossed=row["O"],clear=row["W"],legacy=row["Y"],status=info["status"])
    if row["status"]=="withdrawn":
        call,p=reader(inputs(token,f))
        end=info["boundaries"]["withdrawal"]
        u=m["targets"]
        after=u[end:]
        records.update(call=call,prob=p,settlement_ticks=len(after),
             held=bool(np.all(after==u[end-1])),stable=bool(np.all(after==after[0])),
             max_target_change_mrad=float(np.max(np.abs(after[0,:7]-u[end-1,:7]))*1000),
             reanchored=bool(np.array_equal(after[0,:7],m["q"][end,:7])),
             min_gap_mm=float(np.min(m["q"][end:,7:].sum(1))*1000))
    event=reduce_events(m,info,records["call"])
    check(event.W.value==row["W"] and event.O.value==row["O"],"Changed eligibility")
    records.update(y=event.Y.value)
    return records


def run():
    cv2.setNumThreads(1)
    src=REPORT/"controls.json"
    d=load(src)
    check(len(d["rows"])==128 and d["authority"]==digest(REPORT/"controls-authority.json"),"Open controls")
    with isolated() as reader:
        rows=[examine(x,reader) for x in d["rows"]]
    once(REPORT/"control-review.json",dict(source=digest(src),program=digest(HERE/"control_review.py"),
         judge=digest(PROOF),rows=rows,scope="Post hoc review of closed controls only. Not a qualification."))
    print(Counter((x["arm"],x["call"]) for x in rows if x["crossed"] is True))


if __name__=="__main__":
    run()
