"""Test the incumbent geometric overlap on the complete earlier training cohort.

Only the sensor rule is applied. No skill is selected, learned, or simulated.
"""
from collections import Counter
import cv2
import numpy as np
from training.revision_v2.contracts import check,load,digest
from training.revision_v2.rgb import read_native
from training.revision_v2.handoff import arrival
from .contracts import OUT,REPORT,HERE,once
from .roles import ROLES,schedule
from .instrument import read
from .recovery import SLOT,AUTH,check_incident


def opportunity(frames,end):
    check(frames and frames[-1]==(end,True) and
          all(t<u and u-t<=3 for (t,_),(u,_) in zip(frames,frames[1:])),"Incomplete exposures")
    early=[end-t for t,y in frames[:-1] if y is True]
    return dict(early=len(early),interior=len(frames)-1,max_advance=max([0,*early]),
                unknown=sum(y is None for _,y in frames),
                transient=any(y is not True and end-t<max(early,default=0) for t,y in frames),
                frames=[list(x) for x in frames])


def audit(row):
    key={k:row[k] for k in ("slot","layout","goal","group")}
    if row["slot"]==SLOT:
        check_incident()
        return dict(**key,status="interrupted_before_carry")
    folder=OUT/"slots"/row["slot"]
    m,info,_,_=read(row,AUTH)
    b=info["boundaries"]
    frames=[]
    for t,_,wr in read_native(folder,m["frames"]):
        if b["lift"]<t<=b["arrival"]:
            a=arrival(wr,m["q"][t])
            frames.append((t,None if a is None else bool(a)))
    return dict(**key,status="observed",seal=digest(folder/"seal.json"),**opportunity(frames,b["arrival"]))


def main():
    cv2.setNumThreads(1)
    check(load(REPORT/"M1.json")["authority"]==AUTH,"Different acquisition")
    rows=[audit(row) for row in schedule(ROLES[0])]
    observed=[r for r in rows if r["status"]=="observed"]
    check(len(rows)==32 and len(observed)==31,"Missing training trajectory")
    summary=dict(n=len(rows),reached=len(observed),early=sum(r["early"]>0 for r in observed),
              groups=len({r["group"] for r in observed if r["early"]}),
              advances=dict(Counter(str(r["max_advance"]) for r in observed)),
              transient=sum(r["transient"] for r in observed))
    once(REPORT/"switch-training.json",dict(authority=AUTH,source=digest(REPORT/"switch-window.json"),
          code=digest(HERE/"overlap_training.py"),rows=rows,summary=summary,
          scope="P0 training roll-ins, incumbent geometry only. No actor replay or performance estimate."))
    print(summary)


if __name__=="__main__":
    main()
