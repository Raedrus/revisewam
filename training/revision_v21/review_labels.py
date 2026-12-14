"""Blind panels and consensus. Setup records are outside the annotation package."""
import argparse
import cv2
import numpy as np
from training.revision_v2.contracts import check, load, digest, publish, verify
from training.revision_v2.replay import camera
from .contracts import OUT,REPORT,HERE,once
from .reference import BoundaryRead,crops,REFERENCE
from .review import Review21

STORE=OUT/"review"
ANON=STORE/"anonymous"
ROLES=("judge_fit","judge_cal","judge_challenge")
SIZE=dict(zip(ROLES,(48,24,48)))


def inputs(token,folder=None):
    f=(STORE/"pairs"/token["id"]) if folder is None else folder
    check(digest(f/"seal.json")==token["seal"],"Unsealed review pair")
    receipt=load(f/"seal.json")
    keys=["start-comparison.png","start-workspace.png","settled-comparison.png","settled-workspace.png"]
    verify(f,{k:receipt[k] for k in keys})
    return Review21(*(camera(f/k) for k in keys))


def entries(role):
    check(role in ROLES,"Not a staged review role")
    rec=load(ANON/(role+".json"))
    check(rec["role"]==role and rec["authority"]==digest(REPORT/"review-acquisition-authority.json"),
          "Anonymous enrollment mismatch")
    items=rec["entries"]
    check(len({r["id"] for r in items})==len(items)==SIZE[role],"Invalid anonymous split")
    return items


def permission(role):
    check(role in ROLES,"No rights for this role")
    if role=="judge_cal":
        check((REPORT/"review-fit.json").exists(),"Freeze reviewer before calibration")
    if role=="judge_challenge":
        check((REPORT/"review-predictions.json").exists(),"Blind challenge decisions must be locked")


def make_panels(items,d,read=inputs):
    hashes={}
    for start in range(0,len(items),8):
        tiles=[]
        for i,item in enumerate(items[start:start+8],start+1):
            packet=read(item)
            near,top=crops(packet.settled_near,packet.settled_top)
            tile=np.hstack((near,top)).copy()
            cv2.putText(tile,str(i),(10,32),cv2.FONT_HERSHEY_DUPLEX,1.,(8,8,8),2,cv2.LINE_AA)
            tiles.append(tile)
        if len(tiles)%2:
            tiles.append(np.zeros_like(tiles[0]))
        panel=np.vstack([np.hstack(tiles[j:j+2]) for j in range(0,len(tiles),2)])
        ok,encoded=cv2.imencode(".png",cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
        check(ok,"Cannot encode review")
        name=f"panel-{start//8:02d}.png"
        once(d/name,encoded.tobytes())
        hashes[name]=digest(d/name)
    once(d/"panels.json",hashes)


def annotate(items,d,votes,read=inputs):
    check(len(votes)==len(items) and set(votes)<=set("smu"),"Incomplete annotations")
    verify(d,load(d/"panels.json"))
    check(load(REFERENCE)["passed"] and load(REFERENCE)["source"]==digest(HERE/"reference.py"),
          "Unverified second reference")
    once(d/"primary.json",dict(calls=votes,panels=digest(d/"panels.json"),
         method="Blind assistant visual interpretation of paired RGB, before algorithmic second read"))
    judge=BoundaryRead()
    rows=[]
    for tok,first in zip(items,votes,strict=True):
        packet=read(tok)
        second,distance=judge(packet.settled_near,packet.settled_top)
        rows.append(dict(id=tok["id"],seal=tok["seal"],first=first,second=second,distance=distance,
                         consensus=first if first==second else "u"))
    once(d/"consensus.json",dict(rows=rows,reference=digest(REFERENCE),primary=digest(d/"primary.json")))
    from collections import Counter
    print("Consensus",Counter(r["consensus"] for r in rows),"disagreement",sum(r["first"]!=r["second"] for r in rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("role",choices=ROLES)
    cli.add_argument("--votes")
    args=cli.parse_args()
    cv2.setNumThreads(1)
    permission(args.role)
    items=entries(args.role)
    if args.votes:
        annotate(items,STORE/args.role,args.votes)
    else:
        make_panels(items,STORE/args.role)
