"""Read-only explanation of a closed RGB result. Never reads a score or changes a model."""
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
from training.revision_v2.contracts import digest,check,load
from .contracts import OUT,REPORT,HERE,once
from .inspector_fit import pixels
from .inspector_rgb import BOXES, descriptor
from .matched_lock import isolated
from .matched_rgb import NAMES
from .journal import bind,verify_authority

ROLE="reviewer_dependence"
ASSIGN=REPORT/"inspector-matched-assignments.json"
LOCK=REPORT/"inspector_execution-predictions.json"
AUTH=REPORT/(ROLE+"-authority.json")
RESULT=REPORT/"reviewer-dependence.json"
DIRECTIONS=((0,-1),(0,1),(-1,0),(1,0))
TESTS=("other_empty","orange_only","no_orange","one_pixel_near","one_pixel_top","one_pixel_both")


def move(pair,keys,dx,dy):
    check((dx,dy) in DIRECTIONS,"Only fixed one-pixel translations")
    z=pair.copy()
    for k in keys:
        for i in (k,k+2):
            z[i]=cv2.warpAffine(pair[i],np.float32([[1,0,dx],[0,1,dy]]),(1280,960),flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_REPLICATE)
    return z


def mask(pair,keep):
    z=pair.copy()
    for j,(y0,y1,x0,x1) in enumerate(BOXES):
        view=z[2+j,y0:y1,x0:x1]
        pixels=cv2.inRange(cv2.cvtColor(view,cv2.COLOR_RGB2HSV),(8,58,45),(20,255,255))
        n,ids,stats,_=cv2.connectedComponentsWithStats(pixels,8)
        check(n>1,"Foreground missing")
        tab=ids==1+stats[1:,4].argmax()
        if keep:
            for frame in (j,j+2):
                z[frame,y0:y1,x0:x1][~tab]=(49,82,103)
            z[j,y0:y1,x0:x1][tab]=(72,103,139)
        else:
            view[tab]=z[j,y0:y1,x0:x1][tab]
    return z


def register():
    ctx=dict(phase="Post hoc dependence only. Never update or grant qualification.",n=128,
             controls=TESTS,directions=DIRECTIONS,uses_physics=False,confirmation=False)
    bind(ROLE,[LOCK,ASSIGN,HERE/"reviewer_dependence.py",HERE/"matched_lock.py",HERE/"matched_rgb.py",
                HERE/"inspector_rgb.py",REPORT/"inspector-matched-freeze-authority.json"],ctx)


def main():
    cv2.setNumThreads(1)
    key=digest(AUTH)
    verify_authority(ROLE,key)
    p=load(LOCK)
    by_id={r["id"]:r for r in p["rows"]}
    groups=defaultdict(list)
    for t in load(ASSIGN)["rows"]:
        if t["role"]=="inspector_execution":
            groups[t["group"]].append(t["slot"])
    check(len(groups)==32 and all(len(g)==4 for g in groups.values()),"Group loss")
    summary={k:Counter() for k in TESTS}
    records=[]
    with isolated() as run:
        for group in groups.values():
            # Shift only the reference between siblings, independent of their outcomes.
            ids=sorted(group)
            frames=[pixels(OUT/"slots"/i,by_id[i]) for i in ids]
            for j,(i,rgb) in enumerate(zip(ids,frames)):
                ref=by_id[i]["dense"]["call"]
                native=run(rgb)
                check(all(native[n]==by_id[i][n] for n in NAMES),"Original read does not reproduce")
                rec=dict(slot=i,native=ref)
                for name in TESTS:
                    if name=="other_empty":
                        a=rgb.copy()
                        a[:2]=frames[(j+1)%4][:2]
                        cases=[a]
                    elif name.endswith("orange") or name=="orange_only":
                        cases=[mask(rgb,name=="orange_only")]
                    else:
                        keys={"one_pixel_near":(0,),"one_pixel_top":(1,),"one_pixel_both":(0,1)}[name]
                        cases=(move(rgb,keys,*shift) for shift in DIRECTIONS)
                    votes=[run(a)["dense"]["call"] for a in cases]
                    rec[name]=votes
                    counts=summary[name]
                    counts["images"]+=len(votes)
                    counts["different"]+=sum(v!=ref for v in votes)
                    counts["opposite"]+=sum(v!="u" and v!=ref for v in votes)
                    counts["changed_trials"]+=int(any(v!=ref for v in votes))
                    counts["miss_to_seat"]+=sum(v=="s" and ref=="m" for v in votes)
                    counts["unknown"]+=votes.count("u")
                records.append(rec)
    check(len(records)==128 and len({r["slot"] for r in records})==128,"Coverage")
    once(RESULT,dict(authority=key,lock=digest(LOCK),summary={k:dict(v) for k,v in summary.items()},rows=records,
          scope="Artificial image perturbations, same samples. No new evidence for accuracy, no optimization."))
    print(summary)


if __name__=="__main__":
    import sys
    {"register":register,"test":main}[sys.argv[1]]()
