"""Separate, event-aligned motor calibration. No inspector or terminal score in training."""
from contextlib import ExitStack
from datetime import datetime,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from itertools import product
import json
import os
import random
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,PickupV2,check,digest,load,publish,serial,verify
from training.revision_v2.collect import png
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import resize
from training.revision_v2.registry import historical,scheduled
from .contracts import OUT,OLD,PARENT,HERE,REPORT,once
from . import carry_fit,carry_run,executor,record
from .carry_probe import Guarded,RangeStop
from .carry_rgb_replay import sample,BYTES
from .events import GAP
from .journal import claim,consumed,lease,bind,verify_authority,capacity
from .recovery import wait_memory
from .roles import config

PLAN=ROOT/"plans/revision-v21-opening.json"
LEDGER=REPORT/"opening-assignments.json"
BASE=OUT/"opening"
TRAIN="opening_practice"
TEST="opening_comparison"
AUTH=REPORT/(TRAIN+"-authority.json")
LOCK=REPORT/(TEST+"-authority.json")
FIT=REPORT/"opening-fit.json"
ARMS=("arrival","constant","conditioned")


def schedule(cfg,prior):
    rng=random.Random(cfg["seed"])
    rows=[]
    for role in (TRAIN,TEST):
        for draw in range(cfg["practice_draws" if role==TRAIN else "assessment_draws"]):
            jitter=[round(rng.uniform(-s,s),4) for s in (2,3,4)]
            check(tuple(jitter) not in prior,"Reset overlap")
            prior.add(tuple(jitter))
            g=digest(serial([role,jitter]))[:20]
            for layout in (("IO",) if role==TRAIN else cfg["layouts"]):
                jobs=list(product(cfg["setups"],("arrival",) if role==TRAIN else ARMS))
                rng.shuffle(jobs)
                for k,((mode,gap),v) in enumerate(jobs):
                    pair=digest(serial([role,g,layout,mode]))[:20]
                    rows.append(dict(slot=digest(serial([pair,v]))[:20],group=g,jitter=jitter,
                          role=role,layout=layout,draw=draw,mode=mode,gap=gap,goal=cfg["intent"],
                          variant=v,match=pair,ordinal=k,arm="P1",native=role==TEST and draw==0,replicate=0))
    check(len(rows)==len({r["slot"] for r in rows})==96,"Wrong budget")
    return rows


def register():
    cfg=load(PLAN)
    check(not cfg["confirmation"] and not LEDGER.exists() and not FIT.exists(),"Already active")
    files=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),*sorted(REPORT.glob("*-assignments.json"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in files:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    once(LEDGER,dict(rows=schedule(cfg,past),plan=digest(PLAN)))
    first=verify_authority(carry_fit.TEST,digest(carry_fit.LOCK))
    proof=load(carry_run.PROOF)
    check(first["fit"]==proof["fit"]==digest(carry_fit.FIT),"Unverified parent")
    check(load(REPORT/"approach-optics.json")["source"]==digest(HERE/"approach_read.py"),"Missing sensor basis")
    bind(TRAIN,[PLAN,LEDGER,carry_fit.FIT,carry_fit.LOCK,carry_run.PROOF,carry_run.PLEDGE,
         PARENT/"bundle.json",OUT/"actors/bundle.json",*files,
         *(HERE/(k+".py") for k in ("opening","opening_score","carry_fit","carry_rgb_replay","carry_run","carry_probe",
            "carry_score","record","executor","instrument","events","screen","journal","contrast_analysis",
            "recovery","reference","audit","stereo","matched_lock"))],
         dict(n=24,confirmation=False,place=first["place"],bundles={"arrival":first["bundles"]["conditioned"]}))


def runtime():
    # A per-process lease for the extension. No change to any earlier time limit.
    return dict(load(PLAN),matching=config()["matching"],deadline=(datetime.now().astimezone()+timedelta(hours=2)).isoformat())


def folder(v):
    check(v in ARMS,"Unknown calibration")
    return carry_fit.BASE/"conditioned" if v=="arrival" else BASE/v


def actor(stack,v,ctx):
    src=folder(v)
    check(digest(src/"bundle.json")==ctx["bundles"][v],"Wrong CARRY")
    verify(src,load(src/"bundle.json"))
    d=Path(stack.enter_context(TemporaryDirectory(prefix="rw21-opening-")))
    with patch.object(executor,"PARENT",src):
        b=executor.isolated(d,ctx["place"])
    stack.callback(b.close)
    check(digest(d/"bundle/bundle.json")==ctx["bundles"][v],"Wrong motor worker")
    return b


class StopPractice(Exception):
    pass


def usable(t,frame,entry):
    return 0<=t-frame<=2 and frame>=entry and frame-entry!=90


class Trace(Guarded):
    def step(self,u):
        k=len(self.targets)
        stop=False
        if (self.stage==2 and "request" not in self.info and
            self.q[-1][7:].sum(dtype=np.float64)<GAP<=u[7:].sum(dtype=np.float64)):
            frame=self.frames[-1]
            entry=self.info["boundaries"]["arrival"]
            self.info.update(request=k,request_exposure=frame)
            if usable(k,frame,entry):
                png(self.folder/"request-wrist.png",self.views[1])
            stop=self.practice
        super().step(u)
        if stop:
            raise StopPractice

    def boundary(self,name):
        super().boundary(name)
        if name=="withdrawal" and self.practice:
            raise StopPractice


def collect(role,layout,key):
    cfg=runtime()
    ctx=verify_authority(role,key)
    verify_authority(TRAIN,digest(AUTH))
    practice=role==TRAIN
    rows=[r for r in load(LEDGER)["rows"] if r["role"]==role and r["layout"]==layout]
    check(len(rows)==(24 if practice else 36) and role in (TRAIN,TEST),"Invalid role")
    delta={"arrival":load(carry_fit.FIT)["delta_mm"]["conditioned"]} if practice else load(FIT)["delta_mm"]
    wait_memory(12500,cfg)
    with lease(cfg),ExitStack() as stack,patch.object(record,"OUT",BASE):
        actors={v:actor(stack,v,ctx) for v in delta}
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in rows:
            wait_memory(4600,cfg)
            capacity(cfg)
            f=BASE/"slots"/r["slot"]
            claim(f,r,key)
            t=time.monotonic()
            initial=env.prepare(r)
            sensor=env if practice else record.ResetPair(env,f,r["match"],cfg["matching"])
            tr=Trace(sensor,f,initial,"actor",native=r["native"])
            v=r["variant"]
            tr.practice=practice
            tr.delta=np.asarray(delta[v])
            tr.info.update(carry_bundle=ctx["bundles"][v])
            try:
                status=executor.execute(tr,PickupV2(*r["goal"]),actors[v],"P1")
            except StopPractice:
                check(practice,"Unauthorized early stop")
                status="practice_stopped"
            except RangeStop:
                status="abstain"
            check(not practice or status!="withdrawn","Placement in practice")
            tr.finish(status)
            if status=="withdrawn":
                publish(BASE/"audit_only"/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(f/"seal.json")))
            print("CLOSED",r["slot"],round(time.monotonic()-t,2),flush=True)


def wire(f,practice):
    # The exporter checks the event and strips identity and action fields.
    m=unpack(f/"motion.npz")
    info=load(f/"outcome.json")
    q=m["q"]
    check(info["source"]=="actor" and info["assistance"]==0 and not info["engineered_control"],"Assisted")
    if practice:
        check("settled" not in info["boundaries"] and not np.any(m["stage"]==3)
              and not (BASE/"audit_only"/(f.name+".json")).exists(),"Terminal measurement forbidden")
    requests=np.flatnonzero((m["stage"]==2)&(q[:-1,7:].sum(1,dtype=float)<GAP)&
                            (m["targets"][:,7:].sum(1,dtype=float)>=GAP))
    present=(f/"request-wrist.png").is_file()
    if not len(requests):
        check(not present and "request" not in info,"Not a request")
        return None
    k=int(requests[0])
    frame=int(m["frames"][m["frames"]<=k][-1])
    check((not practice or k+1==len(m["targets"])) and info["request"]==k and info["request_exposure"]==frame
          and present==usable(k,frame,info["boundaries"]["arrival"]),"Post-request observation")
    if not present:
        return None
    lift=camera(f/"lift-wrist.png")
    last=camera(f/"request-wrist.png")
    crops=unpack(f/"images.npz")["crops"]
    for raw,t in ((lift,info["boundaries"]["lift"]),(last,frame)):
        index=int(np.searchsorted(m["frames"],t))
        check(m["frames"][index]==t and np.array_equal(crops[index,1],resize(raw,(192,288,1088,864)))
              and np.array_equal(crops[index,2],resize(raw,(384,307,896,538))),"Unverified wrist exposure")
    payload=lift.tobytes()+last.tobytes()
    payload+=np.ascontiguousarray(q[frame-4:frame+1],dtype="<f4").tobytes()
    check(len(payload)==BYTES,"Malformed sample")
    return payload


def fit():
    ctx=verify_authority(TRAIN,digest(AUTH))
    check(not LOCK.exists() and not FIT.exists(),"No refitting")
    records=[]
    with TemporaryDirectory(prefix="rw21-photo-fit-") as tmp:
        proc=carry_run.prepare(Path(tmp))
        try:
            for r in load(LEDGER)["rows"]:
                if r["role"]!=TRAIN:
                    continue
                f=BASE/"slots"/r["slot"]
                check(consumed(f,r,digest(AUTH)) and load(f/"outcome.json")["carry_bundle"]==ctx["bundles"]["arrival"],
                      "Wrong practice")
                payload=wire(f,True)
                info=dict(slot=r["slot"],group=r["group"],seal=digest(f/"seal.json"))
                if payload is not None:
                    proc.stdin.write(payload)
                    info.update(wire=digest(payload))
                    value=sample(payload)
                    if value is not None:
                        x,y=value
                        info.update(x=[1.,*x],error_mm=-y)
                records.append(info)
            proc.stdin.close()
            check(len(records)==24,"Missing practice starts")
            n=sum("error_mm" in r for r in records)
            if n<18 or len({r["group"] for r in records if "error_mm" in r})<9:
                once(REPORT/"opening-insufficient.json",dict(rows=records,n=n,reason="missing sensor support"))
                return
            check(proc.wait(timeout=90)==0,"No clean reproduction")
            replica=json.loads(proc.stdout.read())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    solved=carry_fit.study(records)
    diff=max(float(np.max(abs(np.array(replica[k])-solved["delta_mm"][k]))) for k in ARMS[1:])
    check(replica["n"]==n and diff<1e-7,"Unreproduced optical fit")
    base=np.array(load(carry_fit.FIT)["delta_mm"]["conditioned"])
    corrections={"arrival":base.tolist(),**{v:(base+solved["delta_mm"][v]).tolist() for v in ARMS[1:]}}
    bundles=dict(ctx["bundles"])
    with patch.object(carry_fit,"BASE",BASE):
        for v in ARMS[1:]:
            bundles[v]=carry_fit.create_bundle(v,np.asarray(corrections[v]))
    once(FIT,dict(authority=digest(AUTH),rows=records,replica=replica,max_abs_delta=diff,
          solver=solved,delta_mm=corrections,bundles=bundles,frozen_ns=time.time_ns()))
    bind(TEST,[AUTH,PLAN,LEDGER,FIT,HERE/"opening.py",HERE/"opening_score.py",
          *(folder(v)/"bundle.json" for v in ARMS)],
          dict(place=ctx["place"],bundles=bundles,n=72,confirmation=False))
    print("Frozen",n,"stable practice examples. Coefficient discrepancy",diff,flush=True)


def run():
    check(not (BASE/"slots").exists() and not FIT.exists(),"No repeating trials")
    check((REPORT/"transfer-predictions.json").exists() or (REPORT/"transfer-deferred.json").exists(),
          "Prior simulator active")
    for role,layout in ((TRAIN,"IO"),(TEST,"IO"),(TEST,"OI")):
        key=digest(AUTH if role==TRAIN else LOCK)
        log=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.opening",role,layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted acquisition")
        if role==TRAIN:
            fit()
            if not FIT.exists():
                print("Insufficient sensor support. Assessment not started.")
                return
    for op in ("lock","sensor","audit"):
        subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.opening_score",op],check=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if len(sys.argv)==2:
        {"register":register,"run":run,"fit":fit}[sys.argv[1]]()
    elif len(sys.argv)==4 and sys.argv[1] in (TRAIN,TEST):
        try:
            collect(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Unknown operation")
