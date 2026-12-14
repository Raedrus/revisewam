"""Single separate motor study after the fixed-CARRY optical, entry and height checks."""
from contextlib import ExitStack
from datetime import datetime
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import random
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT, PickupV2, check, digest, load, serial, publish, verify
from training.revision_v2.registry import historical, scheduled
from training.revision_v2.executor import run_policy
from training.revision_v2.isolation import isolated_broker, assemble
from .contracts import OUT, OLD, PARENT, REPORT, HERE, DESIGN, once
from .carry_fit import PLAN, LEDGER, FIT, BASE, TRAIN, TEST, AUTH, LOCK, design
from .handoff_collect import Trace as PracticeTrace, HandoffRecorded
from .contrast_collect import Trace
from .record import ResetPair
from . import executor
from .journal import claim, consumed, verify_authority, bind, capacity, lease
from .recovery import wait_memory
from .roles import config

CALLS = REPORT/"carry-predictions.json"
OPTICS = REPORT/"carry-sensor.json"
EXTERNAL = REPORT/"carry-external.json"


def assign(cfg,used):
    rng=random.Random(cfg["seed"])
    rows=[]
    for role,draws in ((TRAIN,cfg["practice_draws"]),(TEST,cfg["test_draws"])):
        for draw in range(draws):
            jitter=[round(rng.uniform(-s,s),4) for s in (2,3,4)]
            check(tuple(jitter) not in used,"Reused reset")
            used.add(tuple(jitter))
            group=digest(serial([role,jitter]))[:20]
            for layout in (("IO",) if role==TRAIN else ("IO","OI")):
                jobs=list(product(cfg["setups"],("parent",) if role==TRAIN else cfg["test_variants"]))
                rng.shuffle(jobs)
                for index,((mode,gap),variant) in enumerate(jobs):
                    pair=digest(serial([group,layout,mode]))[:20]
                    slot=digest(serial([pair,variant]))[:20]
                    rows.append(dict(group=group,jitter=jitter,role=role,draw=draw,slot=slot,match=pair,
                          layout=layout,mode=mode,gap=gap,goal=cfg["intent"],ordinal=index,replicate=0,
                          variant=variant,arm="P1",native=role==TEST and draw==0))
    check(len(rows)==len({r["slot"] for r in rows})==96 and sum(r["role"]==TRAIN for r in rows)==24,"Budget")
    return rows


def register():
    cfg=load(PLAN)
    check(cfg["intent"]==[0,13] and not cfg["confirmation"],"Invalid intent")
    earlier=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),
            *(REPORT/(n+"-assignments.json") for n in ("review","handoff","qualification","motion",
                                      "contrast","inspector-matched","foreground","height"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in earlier:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    ctx=verify_authority("height_probe",digest(REPORT/"height_probe-authority.json"))
    diag=load(REPORT/"carry-decomposition.json")
    check(diag["sensor"]==digest(REPORT/"contrast-sensor.json") and
          diag["parent"]==digest(PARENT/"bundle.json") and diag["source"]==digest(HERE/"contrast_diagnosis.py")
          and diag["summary"]["flat2_0"]["paired"]["aim"]["n"]==16,"Missing sensor diagnosis")
    once(LEDGER,dict(plan=digest(PLAN),rows=assign(cfg,past)))
    src=[PLAN,LEDGER,DESIGN,REPORT/"carry-decomposition.json",PARENT/"bundle.json",OUT/"actors/bundle.json",
         REPORT/"height_probe-authority.json",ROOT/"sim/revisewam_v2/preparation.py",
         ROOT/"sim/revisewam_v2/scene.py",*earlier]
    src.extend(HERE/(k+".py") for k in ("carry_fit","carry_probe","carry_score","contrast_diagnosis",
        "contrast_collect","contrast_analysis","handoff_collect","stereo","foreground","geometry","hold_reference",
        "projection_probe","journal","record","motor_worker","actors","executor","instrument","screen","events",
        "matched_lock","audit","contracts","recovery","roles"))
    src.extend(ROOT/"training/revision_v2"/(k+".py") for k in ("actors","sensors","contracts","executor",
        "actuator","policy","isolation","feedback","handoff","control_data","features","matching","collect"))
    return bind(TRAIN,src,dict(n=24,parent=diag["parent"],place=ctx["bundle"],confirmation=False))


class RangeStop(Exception):
    pass


class Guarded(Trace):
    """Bound only the learned change. There is no substitute motor command."""
    def boundary(self,name):
        super().boundary(name)
        if name=="lift":
            correction=float(design(self.views[1])@self.delta)
            self.info["correction_mm"]=correction
            if not np.isfinite(correction) or abs(correction)>12.:
                raise RangeStop


def create_actor(stack,variant,ctx):
    d=Path(stack.enter_context(TemporaryDirectory(prefix="rw21-carry-")))
    if variant is None:
        who=isolated_broker(d)(assemble(d,PARENT))
        check(who.identity==ctx["parent"],"Wrong practice")
    else:
        parent=PARENT if variant=="parent" else BASE/variant
        # Each worker receives a separate bundle at the same anonymous path.
        # Only the caller knows which checkpoint it contains.
        from unittest.mock import patch
        with patch.object(executor,"PARENT",parent):
            who=executor.isolated(d,ctx["place"])
        check(digest(d/"bundle/bundle.json")==ctx["bundles"][variant],"Wrong variant")
    stack.callback(who.close)
    return who


def one(env,row,key,broker,cfg,fit):
    practice=row["role"]==TRAIN
    f=BASE/"practice"/row["slot"] if practice else OUT/"slots"/row["slot"]
    claim(f,row,key)
    begin=time.monotonic()
    initial=env.prepare(row)
    if practice:
        tr=PracticeTrace(env,f,initial,"actor",native=False)
        try:
            status=run_policy(tr,PickupV2(*row["goal"]),broker)
        except HandoffRecorded:
            status="handoff_only"
    else:
        sensor=ResetPair(env,f,row["match"],cfg["matching"])
        tr=Guarded(sensor,f,initial,"actor",native=row["native"])
        tr.delta=np.asarray(fit["delta_mm"][row["variant"]])
        tr.info["carry_bundle"]=fit["bundles"][row["variant"]]
        try:
            status=executor.execute(tr,PickupV2(*row["goal"]),broker,"P1")
        except RangeStop:
            status="abstain"
    tr.finish(status)
    if status=="withdrawn":
        check(not practice,"Unexpected placement")
        publish(OUT/"audit_only"/(row["slot"]+".json"),env.audit_only()|dict(seal=digest(f/"seal.json")))
    print("CLOSED",row["slot"],round(time.monotonic()-begin,2),flush=True)


def worker(role,layout,key):
    ctx=verify_authority(role,key)
    verify_authority(TRAIN,digest(AUTH))
    cfg=dict(load(PLAN),matching=config()["matching"])
    practice=role==TRAIN
    fit=None if practice else load(FIT)
    rows=[r for r in load(LEDGER)["rows"] if r["role"]==role and r["layout"]==layout]
    check(len(rows)==(24 if practice else 36),"Missing charges")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    wait_memory(13000,cfg)
    with lease(cfg),ExitStack() as stack:
        actors=({"parent":create_actor(stack,None,ctx)} if practice else
                {k:create_actor(stack,k,ctx) for k in cfg["test_variants"]})
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in rows:
            wait_memory(4600,cfg)
            capacity(cfg)
            one(env,r,key,actors[r["variant"]],cfg,fit)


def launch():
    cfg=load(PLAN)
    left=lambda:datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()
    check(left()>2050 and (REPORT/"height-predictions.json").exists() and
          (REPORT/"foreground-challenge.json").exists(),"Previous comparison open or insufficient time")
    check(not FIT.exists() and not (BASE/"practice").exists(),"No reissue")
    for role,layout in ((TRAIN,"IO"),(TEST,"IO"),(TEST,"OI")):
        key=digest(AUTH if role==TRAIN else LOCK)
        verify_authority(role,key)
        log=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.carry_probe",role,layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted acquisition")
        if role==TRAIN:
            subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.carry_fit"],check=True)
            check(left()>1510,"Insufficient comparison reserve")
    subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.carry_score","lock"],check=True)


if __name__=="__main__":
    if len(sys.argv)==2:
        {"register":register,"run":launch}[sys.argv[1]]()
    elif len(sys.argv)==4 and sys.argv[1] in (TRAIN,TEST):
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Invalid operation")
