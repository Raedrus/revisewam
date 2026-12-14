"""Read-only post-screen diagnosis. Cannot select or train a candidate."""
from collections import Counter,defaultdict
import numpy as np
from training.revision_v2.contracts import digest,load,check
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from .contracts import HERE,OUT,REPORT,once
from .access import contrast


def inspect(r,external):
    d=OUT/"slots"/r["slot"]
    check(digest(d/"seal.json")==r["seal"],"Changed episode")
    m=unpack(d/"motion.npz")
    ids=np.flatnonzero(m["stage"]==2)
    v=dict(slot=r["slot"],arm=r["arm"],layout=r["layout"],goal=r["goal"],group=r["group"],
       match=r["match"],visual=r["raw_visual"],hit=external["success"],matched=r["matched"],
       result=external["status"],clear=r["W"],sensor=r["Y"],failed_checks=external.get("checks",{}))
    if not len(ids):
        return dict(v,cause="no_place")
    q=m["q"]
    z=np.array([tip_pose(x)[0][2]*1.e3 for x in q[ids+1]])
    cmd=m["targets"][ids,7:].sum(1)*1000
    gap=q[ids+1,7:].sum(1)*1000
    request=r["reasons"]["D"]["tick"] if r["D"] else None
    opened=r["reasons"]["O"]["tick"] if r["O"] else None
    if not r["D"]:
        cause="refusal" if r["status"]=="withdrawn" else "abort_before_request"
    elif not r["O"]:
        cause="unconfirmed"
    elif r["W"] is not True:
        cause=r["reasons"]["W"]["reason"]
    elif r["S"] is False:
        cause="clear_visual_miss"
    elif r["S"] is None:
        cause="clear_ambiguous"
    else:
        cause="sensor_completion"
    return dict(v,cause=cause,minimum_tip_mm=float(z.min()),minimum_tick=int(ids[z.argmin()]+1),
            requested=request,opening=opened,max_target_mm=float(cmd.max()),max_measured_mm=float(gap.max()),
            measured_final_mm=float(q[-1,7:].sum()*1000),tip_final_mm=float(tip_pose(q[-1])[0][2]*1000),
            first_dip=r["reasons"]["dips"][0] if r["reasons"]["dips"] else None)


def compare(a,b):
    check(set(a)==set(b),"No unmatched outcomes")
    def effect(keys):
        d=[int(a[k]["hit"])-int(b[k]["hit"]) for k in keys]
        return dict(n=len(d),gain=d.count(1),loss=d.count(-1),both=sum(a[k]["hit"] and b[k]["hit"] for k in keys),
                     contrast=contrast(d,[a[k]["group"] for k in keys],2121) if d else None)
    return dict(all=effect(sorted(a)),matched=effect([k for k in sorted(a) if a[k]["matched"] and b[k]["matched"]]))


def main():
    p=REPORT/"place-screen.json"
    grade=REPORT/"place-external.json"
    d=load(p)
    g=load(grade)
    check(g["sensor_decision"]==digest(p) and len(d["rows"])==len(g["rows"])==144,"Post-decision only")
    grades={r["slot"]:r for r in g["rows"]}
    rows=[inspect(r,grades[r["slot"]]) for r in d["rows"]]
    arms=defaultdict(dict)
    for r in rows:
        arms[r["arm"]][r["match"]]=r
    effects={k:compare(arms[k[:2]],arms[k[-2:]]) for k in d["decision"]["contrasts"]}
    agg={}
    for name,by in sorted(arms.items()):
        x=list(by.values())
        agg[name]=dict(causes=dict(Counter(r["cause"] for r in x)),physical=sum(r["hit"] for r in x),
                 sensor=sum(r["sensor"] is True for r in x),
                 physical_by_goal={f"{l} {offset:+d}":sum(r["hit"] for r in x if r["layout"]==l and
                   r["goal"][0]==offset) for l in ("IO","OI") for offset in (-12,0,12)})
    once(REPORT/"place-diagnosis.json",dict(source=digest(HERE/"diagnose.py"),grade=digest(grade),
       grade_assignment="After closure only. Physical contrasts are descriptive. Never feed a grade to a model.",
       totals=agg,physical_effects=effects,rows=rows))
    print(agg)


if __name__=="__main__":
    main()
