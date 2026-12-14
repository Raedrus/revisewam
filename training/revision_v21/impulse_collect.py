"""One prespecified partial motor response per start, no outcome or fit authority."""
import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import time
import subprocess
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import ROOT,check,digest,load,publish,serial,PickupV2
from training.revision_v2.isolation import assemble,isolated_broker
from training.revision_v2.registry import historical,scheduled
from .contracts import HERE,OUT,OLD,REPORT,DESIGN,PARENT,once
from .roles import SCHEDULE,config
from .record import ResetPair,SensorTrace
from .journal import capacity,lease,claim,bind,verify_authority,consumed
from .recovery import wait_memory
from .executor import execute,isolated,guarded,ABORT,LIMIT
from .impulse_model import files,forecast,load_laws
from .motor_worker import FLOATS

PLAN=ROOT/"plans/revision-v21-impulse.json"
LEDGER=REPORT/"motion-assignments.json"
ROLE="motion_probe"
STORE=OUT/ROLE


def allocate(plan,past):
    rows=[]
    rng=random.Random(plan["seed"])
    ticks=[list(items) for items in plan["ticks"]]
    check(all(len(set(v))==len(v)==plan["draws"] for v in ticks),"Duplicate clocks")
    for t in ticks:
        rng.shuffle(t)
    for draw in range(plan["draws"]):
        jitter=[round(rng.uniform(-u,u),4) for u in (2,3,4)]
        check(tuple(jitter) not in past,"Repeat parent")
        past.add(tuple(jitter))
        group=digest(serial([ROLE,jitter]))[:20]
        layout=("IO","OI")[draw%2]
        jobs=[(s,i) for s in range(3) for i in range(3)]
        rng.shuffle(jobs)
        for ordinal,(s,i) in enumerate(jobs):
            match=digest(serial([group,s]))[:20]
            slot=digest(serial([match,i]))[:20]
            rows.append(dict(role=ROLE,draw=draw,group=group,match=match,slot=slot,jitter=jitter,
                       layout=layout,goal=plan["goal"],stage=s,point=ticks[s][draw],ordinal=ordinal,
                       dose=i,native=False))
    check(len(rows)==len({r["slot"] for r in rows})==plan["attempts"]==108,"Wrong motion cost")
    return rows


def register():
    config()
    plan=load(PLAN)
    check(plan["role"]==ROLE and plan["design"]==digest(DESIGN),"Invalid motion study")
    evidence=[REPORT/(k+".json") for k in ("actor_qualify","controls","live_review_qualify")]
    records=[load(p) for p in evidence]
    check(records[0]["passed"] and records[1]["passed"] and "passed" in records[2],
          "No open qualification panels or failed motor gate")
    for role,p in zip(("actor_qualify","controls","live_review_qualify"),evidence,strict=True):
        ctx=verify_authority(role,load(p)["authority"])
        check(ctx["candidate"]=="P1" and ctx["bundle"]==digest(OUT/"actors/bundle.json"),"Different policy")
    previous=[SCHEDULE,REPORT/"review-assignments.json",REPORT/"handoff-assignments.json",
              REPORT/"qualification-assignments.json",*(OLD/"cohorts").glob("*/schedule.json")]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for f in previous:
        past.update(tuple(r["jitter"]) for r in load(f)["rows"])
    rows=allocate(plan,past)
    once(LEDGER,dict(plan=digest(PLAN),rows=rows))
    src=[*files(),LEDGER,PLAN,DESIGN,*evidence,OUT/"actors/bundle.json",PARENT/"bundle.json",
         ROOT/"sim/revisewam_v21/scene.py",ROOT/"sim/revisewam_v2/scene.py"]
    src.extend(HERE/(f+".py") for f in ("impulse_collect","impulse_model","impulse_analysis",
            "journal","record","recovery","contracts","roles","executor","actors","motor_worker","events"))
    src.extend(ROOT/"training/revision_v2"/(f+".py") for f in ("collect","actuator","matching","contracts",
            "features","policy","sensors","isolation","executor","handoff","actors"))
    return bind(ROLE,src,dict(candidate="P1",bundle=digest(OUT/"actors/bundle.json"),
            cost=len(rows),no_updates=True,sensor_motion_only=True))


class Captured(Exception):
    pass


class Observer:
    def __init__(self,driver,shadow,step_laws,row,folder,plan):
        self.driver,self.shadow,self.laws=driver,shadow,step_laws
        self.stage,self.point=row["stage"],row["point"]
        self.plan,self.folder=plan,folder
        self.identity=driver.identity
        self.bound=False
        self.count=0
        self.prior=0

    def predict(self,p,pixel,arm):
        raw,key=self.driver.predict(p,pixel,arm)
        # The separate policy is an observation encoder for the old PLACE law.
        # Its actions have no dispatch path. It sees the actual applied commands.
        if self.stage==2:
            _,_,latent,_=self.shadow.predict(p,pixel)
        else:
            latent=raw[88:152]
        if self.stage==p.stage:
            prior=self.prior
            _,_,veto,self.prior,_=guarded(p.q[-1],raw,p.stage,arm,prior)
            if self.count==self.point:
                scored=forecast(self.laws,p,latent,raw[:8],self.plan["joint"],self.plan["deltas"])
                when=time.monotonic_ns()
                publish(self.folder/"forecast.json",dict(**scored,packet=key,tick=p.tick,
                    epoch=when,actor_event=raw[64:67].tolist(),prior_severe=prior,veto=bool(veto&(ABORT|LIMIT))))
                self.bound=True
            self.count+=1
        return raw,key


class Trace(SensorTrace):
    observer=None

    def step(self,u):
        if not self.observer.bound:
            return super().step(u)
        # Only the prespecified, guard-checked pulse may differ. No predictor
        # output or hidden physical reading can change which command is issued.
        folder=self.folder
        record=load(folder/"forecast.json")
        check(record["tick"]==len(self.targets) and not record["veto"] and
            np.array_equal(u,np.array(record["targets"][1],np.float32)),"Wrong pulse time")
        raw=np.zeros(FLOATS,np.float32)
        raw[:8]=record["raw"]
        raw[64:67]=record["actor_event"]
        raw[1]+=self.observer.plan["deltas"][self.dose]
        target,_,flags,_,_=guarded(self.q[-1],raw,self.stage,"P1",record["prior_severe"])
        check(np.array_equal(target,record["targets"][self.dose]),"Wrong intervention")
        blocked=bool(flags&(ABORT|LIMIT))
        publish(folder/"dose.json",dict(forecast=digest(folder/"forecast.json"),dose=self.dose,
                flags=int(flags),veto=blocked,target=target.tolist(),epoch=time.monotonic_ns()))
        if not blocked:
            super().step(target)
        raise Captured("pulse_veto" if blocked else "one_step")


def trial(env,row,key,ctx,driver,shadow,laws,plan,cfg):
    folder=STORE/"slots"/row["slot"]
    claim(folder,row,key)
    t=time.monotonic()
    common=ResetPair(env,folder,row["match"],cfg["matching"])
    tr=Trace(common,folder,env.reset(row["jitter"]),"actor",native=False)
    tr.dose=row["dose"]
    tr.observer=Observer(driver,shadow,laws,row,folder,plan)
    try:
        status=execute(tr,PickupV2(*row["goal"]),tr.observer,ctx["candidate"])
    except Captured as e:
        status=str(e)
    # A premature skill exit is a missing intervention. No task evaluation.
    tr.finish("unreached_withdrawal" if status=="withdrawn" else status)
    print("CLOSED",row["slot"],status,round(time.monotonic()-t,2),flush=True)


def worker(layout,key):
    cfg=config()
    ctx=verify_authority(ROLE,key)
    plan=load(PLAN)
    rows=[r for r in load(LEDGER)["rows"] if r["layout"]==layout]
    pending=[r for r in rows if not consumed(STORE/"slots"/r["slot"],r,key)]
    if not pending:
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    wait_memory(11200,cfg)
    laws=load_laws()
    with lease(cfg),TemporaryDirectory(prefix="rw21-response-") as d:
        driver=isolated(Path(d),ctx["bundle"])
        proxy=Path(d)/"proxy"
        proxy.mkdir()
        shadow=isolated_broker(proxy)(assemble(proxy,PARENT))
        try:
            from isaaclab.app import AppLauncher
            app=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v21.scene import make
            env=make(layout)
            for r in pending:
                wait_memory(3600,cfg)
                capacity(cfg)
                trial(env,r,key,ctx,driver,shadow,laws,plan,cfg)
        finally:
            driver.close()
            shadow.close()


def launch():
    key=register()
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"motion_probe-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            ret=subprocess.run([sys.executable,"-u","-B","-m","training.revision_v21.impulse_collect",
                               layout,key],stdout=out,stderr=subprocess.STDOUT)
        publish(log.with_suffix(".json"),dict(exit=ret.returncode,layout=layout,authority=key))
        check(ret.returncode==0,"Interrupted motion probe")
    from .impulse_analysis import close
    close(key)


if __name__=="__main__":
    if len(sys.argv)==1:
        launch()
    elif len(sys.argv)==3 and sys.argv[1] in ("IO","OI"):
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Unrecognized motion study")
