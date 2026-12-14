"""Fitting-side observability audit. Measured anchors never enter planning.

Before any new K=0 fit, test nine-tick coverage of two measured regions on
the original actor's *training* roll-ins. Even these retrospective anchors
can miss decision events. No placement labels, transfer or validation data.
"""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import check,load,digest
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from .contracts import HERE,OUT,REPORT,once
from .roles import ROLES,schedule,require_fit
from .recovery import SLOT
from .events import reduce_events


def locate(z):
    check(z.ndim==1 and len(z)>0 and np.isfinite(z).all(),"Expected height trace")
    low=int(z.argmin())
    # Geometry-independent upward displacement from the actual low point.
    # The same detector runs when the actor refuses to open.
    rise=np.flatnonzero(z[low:]-z[low]>=25.)
    late=low+int(rise[0]) if len(rise) else None
    return low,late


def record(row):
    require_fit(row)
    path=OUT/"slots"/row["slot"]
    sealed=load(path/"seal.json")
    check(all(digest(path/k)==sealed[k] for k in ("motion.npz","outcome.json")),"Changed trajectory")
    motion=unpack(path/"motion.npz")
    event=reduce_events(motion,load(path/"outcome.json"))
    ids=np.flatnonzero(motion["stage"]==2)
    out=dict(slot=row["slot"],group=row["group"],seal=digest(path/"seal.json"),n=len(ids))
    if not len(ids):
        return out
    start=ids[0]
    z=np.array([tip_pose(q)[0][2]*1.e3 for q in motion["q"][ids+1]])
    low,late=locate(z)
    # Each window advances at most nine commands. Its effects appear one
    # observation later. Requested openings and measured crossings differ.
    window=lambda center:set(range(max(0,center-4),min(len(ids),center+5))) if center is not None else set()
    primary=window(low)
    tail=window(late)-primary
    asked=int(event.D.tick-start) if event.D.value else None
    opening=int(event.O.tick-1-start) if event.O.value else None
    dip=int(event.dips[0]-1-start) if event.dips else None
    return dict(out,low=low,late=late,requested=asked,confirmed=opening,dip=dip,
           request_covered=asked in primary if asked is not None else None,
           opening_covered=opening in primary if opening is not None else None,
           reversal_covered=dip in tail if dip is not None else None,
           reversal_in_place=dip<len(ids) if dip is not None else None,
           explicit_ticks=len(primary|tail))


def run():
    rows=[record(r) for r in schedule(ROLES[0]) if r["slot"]!=SLOT]
    counts={}
    for key in ("request_covered","opening_covered","reversal_covered","reversal_in_place"):
        used=[r for r in rows if r.get(key) is not None]
        counts[key]=dict(count=sum(r[key] for r in used),n=len(used),groups=len(set(r["group"] for r in used)))
    counts.update(total=len(rows),entered=sum(r["n"]>0 for r in rows),
                  no_late=sum(r.get("late") is None for r in rows))
    once(REPORT/"timing-check.json",dict(code=digest(HERE/"timing_check.py"),role=ROLES[0],
        scope="P0 training diagnostic. Retrospective PLACE minimum, then first measured 25 mm rise. Two disjoint windows of at most nine issued commands. No planning or fit authority.",
        partial=SLOT,counts=counts,rows=rows))
    print(counts)


if __name__=="__main__":
    run()
