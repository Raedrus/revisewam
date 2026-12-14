"""Natural and interior CARRY observations. Shadow handoff study, no PLACE authority."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import random
import subprocess
import sys
import time
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import ROOT,check,load,digest,publish,serial,PickupV2
from training.revision_v2.collect import png
from training.revision_v2.executor import run_policy
from training.revision_v2.isolation import isolated_broker,assemble
from training.revision_v2.features import dino
from training.revision_v2.handoff import arrival
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.replay import camera,unpack
from .contracts import OLD,OUT,HERE,REPORT,PARENT,once
from .handoff_collect import HandoffRecorded,Trace
from .journal import lease,claim,capacity,consumed,bind,verify_authority
from .opening import runtime
from .recovery import wait_memory
from . import foreground_study as fg,handoff_fit as ref,handoff
from .visibility import observed_hold
from .face_qualification import LIVE,BASE as LIVE_BASE,LEDGER as LIVE_LEDGER,file as live_file

ROLE="entry_timing"
PLAN=ROOT/"plans/revision-v21-entry-timing.json"
LEDGER=REPORT/"timing-assignments.json"
AUTH=REPORT/(ROLE+"-authority.json")
BASE=OUT/"entry_timing"
ARMS=("incumbent","wrist","multi","checked")


def allocate(cfg,past):
    rows=[]
    rng=random.Random(cfg["seed"])
    for i in range(8):
        yaw=(-1 if i%2==0 else 1)*(10+8*(i//2))
        jitter=[round(rng.uniform(-v,v),4) for v in (2,3)]+[yaw]
        check(tuple(jitter) not in past,"Overlapping parent")
        past.add(tuple(jitter))
        g=digest(serial([ROLE,jitter]))[:20]
        for j,x in enumerate(rng.sample((-12,0,12),3)):
            rows.append(dict(slot=digest(serial([g,x]))[:20],group=g,jitter=jitter,role=ROLE,mode="free",
                 gap=None,layout=("IO","OI")[(i+i//2)%2],ordinal=j,goal=[x,13],draw=i))
    check(len({r["slot"] for r in rows})==len(rows)==cfg["n"]==24,"Wrong budget")
    return rows


def register():
    check(not LEDGER.exists() and not load(PLAN)["confirmation"],"Not a new challenge")
    prev=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),*sorted(REPORT.glob("*-assignments.json"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in prev:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    once(LEDGER,dict(plan=digest(PLAN),rows=allocate(load(PLAN),past)))
    bind(ROLE,[PLAN,LEDGER,*prev,fg.FIT,fg.CAL,ref.PLAN,PARENT/"bundle.json",REPORT/"face-allocation-authority.json",
         *(HERE/(s+".py") for s in ("entry_timing","handoff_collect","handoff_fit","handoff","foreground",
               "foreground_study","hold_reference","visibility","record","opening","journal","face_qualification")),
         *(ROOT/"training/revision_v2"/(s+".py") for s in ("executor","collect","isolation","actuator","features","sensors")),
         ROOT/"sim/revisewam_v2/preparation.py"],dict(n=24,parent=digest(PARENT/"bundle.json"),confirmation=False))


class EntryTrace(Trace):
    def __init__(self,*args,**kwargs):
        self.recent=deque(maxlen=12)
        super().__init__(*args,**kwargs)

    def capture(self):
        super().capture()
        if self.stage==1 and "lift" in self.info["boundaries"]:
            self.recent.append((len(self.targets),*self.views,self.comparison))

    def retain(self):
        end=self.info["boundaries"]["arrival"]
        choices=[v for v in self.recent if v[0]<=end-24]
        if not choices:
            return
        t,w,r,a=choices[-1]
        check(24<=end-t<=26,"Wrong timing")
        self.info["early"]=t
        for k,v in (("workspace",w),("wrist",r),("comparison",a)):
            png(self.folder/("early-"+k+".png"),v)


def worker(layout,key):
    ctx=verify_authority(ROLE,key)
    cfg=runtime()
    wait_memory(11500,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-entry-") as folder:
        d=Path(folder)
        b=isolated_broker(d)(assemble(d,PARENT))
        try:
            check(b.identity==ctx["parent"],"Wrong actor")
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v2.preparation import make
            env=make(layout)
            for row in load(LEDGER)["rows"]:
                if row["layout"]!=layout:
                    continue
                capacity(cfg)
                wait_memory(4600,cfg)
                f=BASE/"slots"/row["slot"]
                claim(f,row,key)
                tr=EntryTrace(env,f,env.prepare(row),"actor",native=False)
                try:
                    status=run_policy(tr,PickupV2(*row["goal"]),b)
                except HandoffRecorded:
                    tr.retain()
                    status="handoff_only"
                except ValueError as e:
                    if tr.targets or str(e) not in ("No visible tab contour","Insufficient visible tab area","Tab not localized"):
                        raise
                    tr.info.update(actor=b.identity,assistance=0,start_error=str(e))
                    status="unlocalized"
                tr.finish(status)
                print("CLOSED",row["slot"],flush=True)
        finally:
            b.close()


def schedule(role):
    check(role in (LIVE,ROLE),"Wrong study")
    path=LEDGER if role==ROLE else LIVE_LEDGER
    return [r for r in load(path)["rows"] if r["role"]==role]


def directory(role):
    return BASE if role==ROLE else LIVE_BASE


def result(role,name):
    return REPORT/(role+"-entry-"+name+".json")


def packet(role,t,extra=False):
    f=directory(role)/"slots"/t["id"]
    check(t["seal"]==digest(f/"seal.json"),"Detached reading")
    h=unpack(f/"motion.npz")["q"][t["tick"]-4:t["tick"]+1]
    im=lambda k:camera(f/(t["sample"]+"-"+k+".png"))
    data=im("wrist"),im("workspace"),h
    return (*data,im("comparison")) if extra else data


def lock(role):
    verify_authority(ROLE,digest(AUTH))
    check(not result(role,"predictions").exists() and load(fg.CAL)["fit"]==digest(fg.FIT),"Frozen calibration")
    key=digest(AUTH if role==ROLE else live_file(LIVE,"authority"))
    verify_authority(role,key)
    tokens=[]
    status=[]
    for r in schedule(role):
        f=directory(role)/"slots"/r["slot"]
        check(consumed(f,r,key),"Lost trial")
        info=load(f/"outcome.json")
        check(info["source"]=="actor" and not info["assistance"],"Not learned execution")
        m=unpack(f/"motion.npz")
        if role==ROLE:
            check((m["stage"]<2).all() and info["actor"]==digest(PARENT/"bundle.json"),"Unexpected action")
        token=dict(id=r["slot"],seal=digest(f/"seal.json"))
        status.append(dict(**token,status=info["status"]))
        if "arrival" in info["boundaries"]:
            tokens.append(dict(**token,sample="arrival",tick=info["boundaries"]["arrival"]))
        if "early" in info:
            t=info["early"]
            check(t in m["frames"] and 24<=info["boundaries"]["arrival"]-t<=26 and m["stage"][t]==1,
                  "Wrong interior exposure")
            tokens.append(dict(**token,sample="early",tick=t))
    random.Random(2189268).shuffle(tokens)
    net=dino()
    calibration=load(fg.CAL)["arms"]
    for start in range(0,len(tokens),12):
        block=tokens[start:start+12]
        obs=[packet(role,t) for t in block]
        for r,(w,s,h) in zip(block,obs):
            r["incumbent"]=arrival(w,h[-1])
            r["veto_ok"]=observed_hold(w,s,h) is not None
        for mode in ("normal","blackout","occlude","truncate"):
            with fg.learner():
                x=fg.tensorize(obs,net,mode)
                preds={k:ref.predict(k,x) for k in ("wrist","multi")}
            for arm in ARMS[1:]:
                head="wrist" if arm=="wrist" else "multi"
                for t,v,p,(_,_,q) in zip(block,x[2].cpu().numpy(),preds[head],obs,strict=True):
                    choice=handoff.decision(q[-1],p,v,calibration[head],head=="wrist")
                    if arm=="checked" and choice is True:
                        check(mode=="normal","Unmasked corruption")
                        if not t["veto_ok"]:
                            choice=None
                    if mode=="normal":
                        t[arm]=dict(**p,accepted=choice)
                    else:
                        t[arm][mode]=choice
    once(result(role,"predictions"),dict(rows=tokens,attempts=status,authority=key,locked_ns=time.time_ns(),
            calibration=digest(fg.CAL)))
    print("Frozen handoff predictions",role,len(tokens),flush=True)


def reference(role,votes=None):
    verify_authority(ROLE,digest(AUTH))
    path=result(role,"predictions")
    preds=load(path)
    check(preds["calibration"]==digest(fg.CAL),"Recalibration")
    tokens=[{k:r[k] for k in ("id","seal","sample","tick")}|dict(reached=True) for r in preds["rows"]]
    with patch.multiple(ref,STORE=BASE/"reads",cohort=lambda name:tokens,
              packets=lambda t,*args:packet(role,t,*args)):
        d=ref.STORE/role
        if votes is None:
            ref.panels(role)
            return
        check((d/"panels.json").stat().st_mtime_ns>preds["locked_ns"],"Late calls")
        ref.label(role,votes)
        provided=load(d/"reference.json")
    table={r["slot"]:r for r in schedule(role)}
    out=[]
    for t,r in zip(preds["rows"],provided["rows"],strict=True):
        check(all(t[k]==r[k] for k in ("id","sample","tick","seal")),"Mismatched image")
        a=table[r["id"]]
        out.append(dict(**t,held=r["held"],pose=r["pose"],reason=r["reason"],valid=r["valid"],
                        group=a["group"],mode=a["mode"],layout=a["layout"]))
    cfg=load(ref.PLAN)["qualification"]
    stats={}
    for mode,sample in sorted({(x["mode"],x["sample"]) for x in out}):
        sub=[r for r in out if r["sample"]==sample and r["mode"]==mode]
        stats[mode+"_"+sample]={arm:ref.metrics(sub,arm,cfg) for arm in ARMS}
    once(result(role,"assessment"),dict(attempts=len(table),rows=out,statistics=stats,source=digest(path),
           reference=digest(d/"reference.json"),scope="Never pool interior and terminal handoffs"))
    print(stats,flush=True)


def run():
    key=digest(AUTH)
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"{ROLE}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.entry_timing",layout,key],
                   stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted capture")
    lock(ROLE)
    reference(ROLE)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if len(sys.argv)==3 and sys.argv[1] in ("IO","OI"):
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        {"register":register,"lock":lock,"run":run,"reference":reference}[sys.argv[1]](*sys.argv[2:])
