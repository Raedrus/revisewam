"""Independently compare decoded start images, crops, reset ancestry and control receipts."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import cv2
import numpy as np
from .contracts import ROOT,OUT,REPORT,HERE,check,load,publish,digest,serial
from .registry import PARENT,MANIFEST,scheduled
from .cohorts import ownership,locked,path,receipt
from .replay import camera
from .sensors import images


def start_hashes(f):
    key=[]
    pair=[]
    sig=load(f/("receipt.json" if (f/"receipt.json").exists() else "seal.json"))
    for name in ("start-workspace.png","start-wrist.png"):
        check(sig[name]==digest(f/name),"Start changed")
        u=camera(f/name)
        pair.append(u)
        key.append(digest(u.tobytes()))
    crops=images(*pair)
    return dict(ws=key[0],wr=key[1],pickup=digest(crops[0].tobytes()),
          wrist=digest(crops[1].tobytes()),paired=digest(crops[:2].tobytes()),
          nest=digest(crops[3].tobytes()))


def snapshot(name):
    dest=OUT/"index"/(name+".json")
    if dest.exists():
        return load(dest)
    items=[]
    if name=="legacy":
        for folder in sorted((PARENT/"evaluation/starts").iterdir()):
            if not (folder/"receipt.json").exists():
                continue
            items.append(dict(role="audit_only",slot=folder.name,group="v1",views=start_hashes(folder)))
    else:
        rows=scheduled() if name=="acquisition" else locked(name)["rows"]
        for r in rows:
            folder=OUT/"slots"/r["slot"]
            check((folder/"seal.json").is_file(),"Open cohort")
            items.append(dict(role=r["role"],slot=r["slot"],group=r["group"],
                         seal=digest(folder/"seal.json"),views=start_hashes(folder)))
    result=dict(program=digest(HERE/"integrity.py"),name=name,entries=items)
    publish(dest,result)
    print(name,len(items),"views checked",flush=True)
    return result


def overlaps(items):
    index=defaultdict(lambda:defaultdict(list))
    for row in items:
        for k,v in row["views"].items():
            index[k][v].append(row)
    result={}
    for k,hashes in index.items():
        pairs=[]
        for sha,same in hashes.items():
            if len({r["role"] for r in same})>1:
                pairs.append(dict(value=sha,slots=[r["slot"] for r in same],
                                  roles=sorted({r["role"] for r in same})))
        result[k]=pairs
    return result


def scan(cohorts):
    cv2.setNumThreads(1)
    all_rows=[]
    ancestry=scheduled()
    inputs={}
    for name in ["legacy","acquisition",*cohorts]:
        if name not in ("acquisition","legacy"):
            ancestry+=locked(name)["rows"]
        snap=snapshot(name)
        check(snap["program"]==digest(HERE/"integrity.py"),"Index version")
        all_rows.extend(snap["entries"])
        inputs[name]=digest(OUT/"index"/(name+".json"))
    n=ownership(ancestry)
    collision=overlaps(all_rows)
    # Identical nest-only crops are expected on a fixed camera/fixture. They are
    # reported separately and do not establish an identical pickup observation.
    counts={k:len(d) for k,d in collision.items()}
    result=dict(index=inputs,parents=len(n),attempts=len(ancestry),roles=dict(Counter(
          r["role"] for r in all_rows)),cross_role_counts=counts,collisions=collision,
          clean=not any(counts[k] for k in ("paired","ws","wr")))
    receipt(REPORT/("image-audit-"+cohorts[-1]+".json"),result)
    print(counts,result["clean"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("closed",nargs="+")
    scan(p.parse_args().closed)
