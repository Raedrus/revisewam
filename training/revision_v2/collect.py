"""Immutable slot allocation, synchronized acquisition, and separated output sinks."""
import argparse
import fcntl
import io
import os
import sys
import time
import traceback
import shutil
from contextlib import contextmanager
from datetime import datetime
import cv2
import numpy as np
from .contracts import (ROOT,HERE,OUT,TICKS,STRIDE,check,load,digest,serial,publish,
                        PickupV2, array, fingers)
from .registry import MANIFEST, PLAN, scheduled, preflight
from .sensors import images

SOURCES=[HERE/k for k in ("__init__.py","registry.py","contracts.py","sensors.py","collect.py","rgb.py",
                         "demonstrator.py")]+[ROOT/"sim/revisewam_v2/scene.py",PLAN,MANIFEST]


def png(path,img):
    ok,b=cv2.imencode(".png",cv2.cvtColor(img,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,1])
    check(ok,"Cannot encode frame")
    publish(path,b.tobytes())


def npz(path,**arrays):
    f=io.BytesIO()
    np.savez_compressed(f,**arrays)
    publish(path,f.getvalue())


@contextmanager
def lease(limit):
    for i in range(limit):
        lock=(OUT/f"sim-{i}.lock").open("a")
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            lock.close()
    else:
        raise RuntimeError("Both simulator slots occupied")
    try:
        yield
    finally:
        lock.close()


class Trace:
    """The outgoing command is logged before dispatch. One more observation than commands."""
    def __init__(self,env,folder,initial,source,native=False):
        self.folder=folder
        self.env=env
        self.initial=initial
        self.q=[initial[-1]]
        self.rest=env.rest[0].detach().cpu().numpy().copy()
        self.log=(folder/"issued.bin").open("xb",buffering=0)
        self.targets,self.stages,self.frames,self.rgb,self.packets=[],[],[],[],[]
        self.stage=0
        self.native=None
        if native:
            from .rgb import RawStream
            self.native=RawStream(folder)
        self.info=dict(source=source,boundaries={})
        self.boundary("start")

    def intent(self):
        info=dict(goal=[self.goal.x,self.goal.z],source=self.info["source"],
                  local={k:np.asarray(v).tolist() for k,v in self.local.items()},
                  start=[digest(self.folder/f"start-{name}.png") for name in ("workspace","wrist")])
        publish(self.folder/"command.json",info)

    def sense(self):
        return None,None,self.q[-1]

    def capture(self):
        v,q=self.env.capture()
        check(np.array_equal(q,self.q[-1]),"RGB/q mismatch")
        self.views=v["workspace"],v["wrist"]
        if self.native is not None:
            self.native.add(len(self.targets),*self.views)
        self.comparison=v["comparison"]
        self.frames.append(len(self.targets))
        self.rgb.append(images(*self.views))

    def boundary(self,name):
        tick=len(self.targets)
        if not self.frames or self.frames[-1]!=tick:
            self.capture()
        self.info["boundaries"][name]=tick
        if name in ("lift","arrival"):
            check(tick>=4,"Missing history")
            fingers(np.stack(self.q[-5:]),np.arange(tick-4,tick+1),tick)
        for k,image in zip(("workspace","wrist"),self.views):
            png(self.folder/(name+"-"+k+".png"),image)

    def step(self,u):
        tick=len(self.targets)
        check(0<=self.stage<=3 and tick<sum(TICKS)+45,"Trial timeout")
        array(u,(9,))
        self.log.write(bytes([self.stage])+u.tobytes())
        self.targets.append(u.copy())
        self.stages.append(self.stage)
        self.q.append(self.env.step(u))
        if self.stage!=3 and len(self.targets)%STRIDE==0:
            self.capture()

    def finish(self,status):
        if status=="withdrawn":
            self.stage=3
            if self.info["source"]=="teacher":
                jaw=.04 if self.info["open_commanded"] else .002
                hold=np.r_[self.q[-1][:7],jaw,jaw].astype(np.float32)
            else:
                hold=self.targets[-1]
            for _ in range(45):
                self.step(hold)
            self.boundary("settled")
            png(self.folder/"settled-comparison.png",self.comparison)
        os.fsync(self.log.fileno())
        self.log.close()
        if self.native is not None:
            self.native.finish()
        self.info.update(status=status,ticks=len(self.targets),finished=time.time_ns())
        npz(self.folder/"motion.npz",q=np.stack(self.q),targets=np.asarray(self.targets,np.float32).reshape(-1,9),
            stage=np.asarray(self.stages,np.int8),initial=self.initial,rest=self.rest,frames=np.array(self.frames))
        npz(self.folder/"images.npz",crops=np.stack(self.rgb))
        publish(self.folder/"outcome.json",self.info)
        publish(self.folder/"seal.json",{p.name:digest(p) for p in self.folder.iterdir() if p.is_file()})


def trial(env,row,source,run,seal):
    name=row["slot"]
    folder=OUT/"slots"/name
    folder.mkdir(parents=True,exist_ok=False)
    publish(folder/"started.json",dict(slot=name,registry=digest(MANIFEST),source=source,
                                      code=seal,started=time.time_ns()))
    start=time.monotonic()
    tr=Trace(env,folder,env.reset(row["jitter"]),source,native=row["role"]=="actor_qualify")
    status=run(tr,PickupV2(*row["goal"]))
    tr.finish(status)
    if status=="withdrawn":
        publish(OUT/"audit_only"/(name+".json"),env.audit_only()|dict(seal=digest(folder/"seal.json")))
    print("CLOSED",name,status,len(tr.targets),round(time.monotonic()-start,2),flush=True)


def active(p):
    check(time.time()+65 < datetime.fromisoformat(p["deadline"]).timestamp(),"Collection deadline")
    check(shutil.disk_usage(OUT).free>p["reserve_bytes"],"Disk budget")


def worker(args):
    p=preflight()
    active(p)
    source="teacher" if args.role in ("parity","demo_fit","judge_fit","judge_valid") else "actor"
    if source=="teacher":
        from .demonstrator import teacher as run
        extra=[]
    else:
        from .executor import bind
        run,extra=bind(args)
    rows=[r for r in scheduled() if r["role"]==args.role and r["layout"]==args.layout
          and args.lo<=r["draw"]<args.hi]
    check(rows,"No slots")
    hashes={str(f.relative_to(ROOT)):digest(f) for f in SOURCES+extra}
    seal=digest(serial(hashes))
    tag=OUT/"sources"/(seal+".json")
    if not tag.exists():
        try:
            publish(tag,hashes)
        except FileExistsError:
            pass
    check(load(tag)==hashes,"Code tag mismatch")
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    with lease(p["workers"]):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.scene import make
        env=make(args.layout)
        for row in rows:
            active(p)
            folder=OUT/"slots"/row["slot"]
            if folder.exists():
                check((folder/"seal.json").is_file(),"Interrupted slot. Quarantine before advancing.")
                continue
            trial(env,row,source,run,seal)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("role")
    parser.add_argument("layout",choices=("IO","OI"))
    parser.add_argument("--lo",type=int,default=0)
    parser.add_argument("--hi",type=int,default=100000)
    parser.add_argument("--bundle")
    args=parser.parse_args()
    try:
        worker(args)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)


if __name__=="__main__":
    main()
