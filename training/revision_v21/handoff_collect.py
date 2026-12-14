"""Independent assignment ledger for handoff observations, with no PLACE action."""
import os
import random
import subprocess
import time
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import cv2
from training.revision_v2.contracts import ROOT,check,load,digest,serial,publish,PickupV2
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.collect import png
from training.revision_v2.executor import run_policy
from training.revision_v2.handoff import arrival
from training.revision_v2.isolation import isolated_broker,assemble
from .contracts import DESIGN,OLD,REPORT,HERE,PARENT,OUT,once
from .record import SensorTrace
from .roles import SCHEDULE,config
from .journal import claim,consumed,lease,capacity,bind,verify_authority
from .recovery import wait_memory

PLAN=ROOT/"plans/revision-v21-handoff.json"
LEDGER=REPORT/"handoff-assignments.json"
AUTH="handoff-acquisition"
STORE=OUT/"handoff"
ROLES=("handoff_fit","handoff_cal","handoff_challenge")


def assignment(cfg,past):
    rows=[]
    rng=random.Random(cfg["seed"])
    for role in ROLES:
        for i in range(cfg["draws"][role]):
            jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
            check(tuple(jitter) not in past,"Repeated handoff ancestry")
            past.add(tuple(jitter))
            group=digest(serial(["handoff",jitter]))[:20]
            mode=("free","flat2")[(i//2)%2]
            layout=("IO","OI")[i%2]
            goals=cfg["goals_mm"].copy()
            rng.shuffle(goals)
            for ordinal,goal in enumerate(goals):
                slot=digest(serial([group,goal]))[:20]
                rows.append(dict(slot=slot,group=group,draw=i,layout=layout,jitter=jitter,mode=mode,
                            gap=16 if mode=="flat2" else None,role=role,goal=goal,ordinal=ordinal))
    check(len({r["slot"] for r in rows})==len(rows)==144 and len(past)>=36,"Cost")
    return rows


def register():
    cfg=config()
    hand=load(PLAN)
    check(digest(DESIGN)==hand["design"],"Design change")
    check((REPORT/"place-screen.json").is_file(),"Open actor panel")
    review=REPORT/"review-challenge.json"
    if not review.is_file():
        review=REPORT/"review-calibration.json"
        check(load(review)["threshold"] is None,"Open review panel")
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in [SCHEDULE,REPORT/"review-assignments.json",*(OLD/"cohorts").glob("*/schedule.json")]:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    rows=assignment(hand,past)
    once(LEDGER,dict(plan=digest(PLAN),rows=rows))
    files=[LEDGER,PLAN,review,REPORT/"place-screen.json",PARENT/"bundle.json",
          ROOT/"sim/revisewam_v2/preparation.py",ROOT/"sim/revisewam_v2/scene.py"]
    files.extend(HERE/(k+".py") for k in ("handoff_collect","geometry","hold_reference","handoff",
          "handoff_fit","record","journal","recovery","roles","contracts"))
    return bind(AUTH,files,dict(n=len(rows),parent=cfg["parent"],no_place=True))


class HandoffRecorded(Exception):
    pass


class Trace(SensorTrace):
    def boundary(self,name):
        super().boundary(name)
        if name in ("lift","arrival"):
            png(self.folder/(name+"-comparison.png"),self.comparison)
        if name=="arrival":
            self.info["handoff_sensor_only"]=arrival(self.views[1],self.q[-1])
            raise HandoffRecorded

    def step(self,u):
        check(self.stage in (0,1),"No PLACE authority")
        super().step(u)


def worker(layout,key):
    cfg=config()
    verify_authority(AUTH,key)
    rows=[r for r in load(LEDGER)["rows"] if r["layout"]==layout]
    todo=[r for r in rows if not consumed(STORE/"slots"/r["slot"],r,key)]
    if not todo:
        return
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    wait_memory(9300,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-sensor-") as tmp:
        d=Path(tmp)
        actor=isolated_broker(d)(assemble(d,PARENT))
        try:
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v2.preparation import make
            env=make(layout)
            for r in todo:
                wait_memory(3200,cfg)
                capacity(cfg)
                folder=STORE/"slots"/r["slot"]
                claim(folder,r,key)
                started=time.monotonic()
                tr=Trace(env,folder,env.prepare(r),"actor",native=r["role"]=="handoff_fit")
                try:
                    status=run_policy(tr,PickupV2(*r["goal"]),actor)
                except HandoffRecorded:
                    status="handoff_only"
                tr.finish(status)
                print("CLOSED",r["slot"],status,round(time.monotonic()-started,2),flush=True)
        finally:
            actor.close()


def launch():
    key=register()
    def run(layout):
        p=OUT/"logs"/f"handoff-{layout}-{time.time_ns()}.log"
        with p.open("xb") as log:
            result=subprocess.run([sys.executable,"-u","-B","-m","training.revision_v21.handoff_collect",
                                   layout,key],stdout=log,stderr=subprocess.STDOUT)
        publish(p.with_suffix(".json"),dict(layout=layout,exit=result.returncode,authority=key))
        check(result.returncode==0,"Handoff incident")
    # Two cold starts need independent host headroom in addition to GPU memory.
    workers=1  # Serial after the training host incident, including cache pressure.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run,("IO","OI")))
    enrolled=load(LEDGER)["rows"]
    rng=random.Random(91804)
    for role in ROLES:
        entries=[]
        for row in enrolled:
            if row["role"]!=role:
                continue
            f=STORE/"slots"/row["slot"]
            check(consumed(f,row,key),"Incomplete handoff panel")
            entries.append(dict(id=row["slot"],seal=digest(f/"seal.json"),
                                reached=(f/"arrival-wrist.png").is_file()))
        rng.shuffle(entries)
        once(STORE/(role+".json"),dict(role=role,authority=key,entries=entries))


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
        raise ValueError("Unknown handoff allocation")
