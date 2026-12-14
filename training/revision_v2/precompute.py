"""Asynchronous training-only feature extraction. Cache identity pins both code and source."""
import time
import os
import io
import sys
import cv2
import numpy as np
import torch
from .features import dino,robot,wrist_points,vision,DINO_SHA
from .contracts import HERE,OUT,DEST,check,load,digest,serial,publish,PickupV2
from .registry import scheduled
from .control_data import grasp_goal,views,align,steps
from .replay import unpack,audit,camera

CACHE=OUT/"imitation"


def identity(folder):
    code=["precompute.py","features.py","control_data.py","sensors.py"]
    return digest(serial([digest(folder/"seal.json"),DINO_SHA]+[digest(HERE/k) for k in code]))


def extract(net,row):
    check(row["role"]=="demo_fit","Bad role")
    slot=row["slot"]
    folder=OUT/"slots"/slot
    m,cmd,info=audit(row,full=False)
    check(info["source"]==cmd["source"]=="teacher","Actor cannot be own teacher")
    imgs=unpack(folder/"images.npz")["crops"]
    data={}
    for stage,boundary in enumerate(("start","lift","arrival")):
        if stage not in m["stage"]:
            continue
        lo,hi,ids,age,hist,prev=align(m,stage)
        q=m["q"][lo:hi+1]
        u=m["targets"][lo:hi]
        goal=grasp_goal(cmd["local"],PickupV2(*cmd["goal"])) if not stage else np.array(DEST,np.float32)
        f,ix=np.unique(ids,return_inverse=True)
        pair=views(stage,imgs[f])
        desc,spatial=vision(net,pair)
        pixel=wrist_points(camera(folder/(boundary+"-wrist.png")))
        chunk,events,mask=steps(q,u)
        xyz,j,pinv=map(np.stack,zip(*(robot(x) for x in q)))
        data.update({f"s{stage}_{k}":v for k,v in dict(q=q,prev=prev,age=age.astype(np.int16),
            hist=hist,goal=goal,desc=desc,spatial=spatial,index=ix,pixel=pixel,xyz=xyz,j=j,
            pinv=pinv,targets=u,chunk=chunk,events=events,mask=mask).items()})
    f=io.BytesIO()
    np.savez(f,**data)
    publish(CACHE/(slot+".npz"),f.getvalue())
    publish(CACHE/(slot+".json"),dict(lineage=identity(folder),npz=digest(f.getvalue())))


def cached(row,s):
    check(row["role"]=="demo_fit","Unpermitted source")
    stem=row["slot"]
    meta=load(CACHE/(stem+".json"))
    folder=OUT/"slots"/stem
    path=CACHE/(stem+".npz")
    check(meta["lineage"]==identity(folder) and meta["npz"]==digest(path),"Stale feature cache")
    with np.load(path,allow_pickle=False) as z:
        return {k[3:]:z[k] for k in z.files if k.startswith("s%d_"%s)}


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net=dino()
    pending=[r for r in scheduled() if r["role"]=="demo_fit" and not (CACHE/(r["slot"]+".json")).exists()]
    deadline=time.time()+2400
    while pending and time.time()<deadline:
        jobs=[r for r in pending if (OUT/"slots"/r["slot"]/"seal.json").exists()]
        if not jobs:
            time.sleep(2)
        for r in jobs:
            t=time.time()
            extract(net,r)
            pending.remove(r)
            print(r["slot"],round(time.time()-t,2),"remaining",len(pending),flush=True)
    check(not pending,"Collection incomplete")


if __name__=="__main__":
    main()
