"""Matched, supported-only execution. A learned measurement may veto a PLACE entry."""
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import random
import subprocess
import sys
import time
import os
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import ROOT,PickupV2,check,load,digest,publish,serial
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.handoff import arrival as legacy
from .contracts import OUT,REPORT,OLD,HERE,once
from . import opening,executor,record,gate_adapter,foreground_study as fg
from .journal import bind,claim,capacity,lease,verify_authority
from .recovery import wait_memory

ROLE="handoff_live"
BASE=OUT/"handoff_live"
PLAN=ROOT/"plans/revision-v21-handoff-live.json"
LEDGER=REPORT/"gate-assignments.json"
AUTH=REPORT/(ROLE+"-authority.json")
ARMS=("legacy","checked")
PROOF=gate_adapter.REPLICA
SHADOW=REPORT/"opening-handoff-shadow.json"
BASIS=REPORT/"opening-diagnosis.json"


def allocate(cfg,prior):
    rng=random.Random(cfg["seed"])
    rows=[]
    for draw in range(cfg["parents"]):
        jitter=[round(rng.uniform(-s,s),4) for s in (2,3,4)]
        check(tuple(jitter) not in prior,"Duplicate reset")
        prior.add(tuple(jitter))
        g=digest(serial([ROLE,jitter]))[:20]
        for layout in cfg["layout"]:
            pair=digest(serial([g,layout]))[:20]
            for j,k in enumerate(rng.sample(ARMS,2)):
                rows.append(dict(slot=digest(serial([pair,k]))[:20],role=ROLE,group=g,match=pair,
                    jitter=jitter,draw=draw,replicate=0,layout=layout,ordinal=j,mode="flat2",gap=16,
                    arm="P1",goal=[0,13],gate=k,native=draw==0))
    check(len({x["slot"] for x in rows})==len(rows)==cfg["n"]==64,"Wrong budget")
    return rows


def prerequisite():
    check(load(REPORT/"foreground-challenge.json")["summary"]["flat2"]["arrival"]["checked"]["passed"],
          "Support family not qualified")
    previous=load(REPORT/"opening-sensor.json")
    check(previous["fit"]==digest(opening.FIT) and load(PROOF)["source"]==digest(SHADOW) and
          load(PROOF)["adapter"]==digest(HERE/"gate_adapter.py"),"Unverified calibration")
    cases={r["slot"]:r for r in previous["rows"] if r["mode"]=="flat2" and r["variant"]=="conditioned"}
    ref={r["slot"]:r for r in load(BASIS)["rows"]}
    check(load(BASIS)["source"]==digest(HERE/"opening_diagnosis.py"),"Wrong reference")
    proof={r["slot"]:r for r in load(PROOF)["rows"]}
    check(len(proof)==24 and len(cases)==12,"Shadow scope")
    differences=[]
    for r in load(SHADOW)["rows"]:
        i=r["slot"]
        check(all(r[k]==proof[i][k] for k in ("distance","radius","checked","verified")),"Gate replica mismatch")
        if i in cases:
            check(cases[i]["seal"]==r["seal"]==ref[i]["seal"] and r["legacy"]==cases[i]["A"],"Detached gate")
            if r["legacy"] is False and r["checked"] is True and ref[i].get("in_band") is True:
                differences.append(i)
    check(len(differences)>=2,"Insufficient disagreements")
    return differences


def register():
    check(not LEDGER.exists() and not AUTH.exists(),"Do not reissue")
    cfg=load(PLAN)
    check(not cfg["confirmation"],"Development only")
    differences=prerequisite()
    ctx=verify_authority(opening.TEST,digest(opening.LOCK))
    earlier=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),*sorted(REPORT.glob("*-assignments.json"))]
    prior=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for f in earlier:
        prior.update(tuple(r["jitter"]) for r in load(f)["rows"])
    once(LEDGER,dict(rows=allocate(cfg,prior),plan=digest(PLAN)))
    bind(ROLE,[PLAN,LEDGER,PROOF,BASIS,SHADOW,opening.LOCK,opening.FIT,fg.FIT,fg.CAL,
         REPORT/"opening-sensor.json",REPORT/"foreground-challenge.json",REPORT/"face-freeze-authority.json",
         *earlier,*gate_adapter.files(),*(fg.BUNDLE/k for k in load(fg.FIT)["models"] if k.startswith("multi-")),
         *(HERE/(s+".py") for s in ("gate_adapter","gate_live","gate_score","entry_readback","opening_diagnosis",
             "opening","record","executor","instrument","contrast_analysis","screen","events","journal","hold_reference",
             "face_isolation","carry_score","audit"))],
         dict(n=64,differences=differences,place=ctx["place"],bundles=ctx["bundles"],confirmation=False))


def choose(which,old,new):
    check(which in ARMS and all(v is None or type(v) is bool for v in (old,new)),"Bad admission")
    return old if which=="legacy" else new


def worker(layout,key):
    ctx=verify_authority(ROLE,key)
    verify_authority(opening.TEST,digest(opening.LOCK))
    cfg=opening.runtime()
    fit=load(opening.FIT)
    wait_memory(13200,cfg)
    with lease(cfg),ExitStack() as stack,patch.object(record,"OUT",BASE):
        motor=opening.actor(stack,"conditioned",ctx)
        gate=stack.enter_context(gate_adapter.isolated())
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in load(LEDGER)["rows"]:
            if r["layout"]!=layout:
                continue
            wait_memory(4700,cfg)
            capacity(cfg)
            f=BASE/"slots"/r["slot"]
            claim(f,r,key)
            t=time.monotonic()
            initial=env.prepare(r)
            sensor=record.ResetPair(env,f,r["match"],cfg["matching"])
            tr=opening.Trace(sensor,f,initial,"actor",native=r["native"])
            tr.practice=False
            tr.delta=np.asarray(fit["delta_mm"]["conditioned"])
            tr.info["carry_bundle"]=fit["bundles"]["conditioned"]
            def admit(w,q):
                check(w is tr.views[1] and np.array_equal(q,tr.q[-1]) and tr.frames[-1]==len(tr.targets)
                      and tr.stage==1 and not (f/"admission.json").exists(),"Invalid handoff exposure")
                old=legacy(w,q)
                decision=gate(w,tr.views[0],np.stack(tr.q[-5:]))
                call=choose(r["gate"],old,decision["checked"])
                publish(f/"admission.json",dict(**decision,legacy=old,used=call,tick=len(tr.targets),
                        decided_ns=time.time_ns(),assigned=r["gate"]))
                return call
            try:
                with patch.object(executor,"arrival",admit):
                    status=executor.execute(tr,PickupV2(*r["goal"]),motor,"P1")
            except opening.RangeStop:
                status="abstain"
            tr.finish(status)
            if status=="withdrawn":
                publish(BASE/"audit_only"/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(f/"seal.json")))
            print("CLOSED",r["slot"],round(time.monotonic()-t,2),flush=True)


def run():
    check(not (BASE/"slots").exists() and (REPORT/"face_live-entry-predictions.json").exists(),
          "Missing prior lock or attempted repeat")
    key=digest(AUTH)
    verify_authority(ROLE,key)
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"{ROLE}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.gate_live",layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted collection")
    for op in ("lock","sensor","audit"):
        subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.gate_score",op],check=True)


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
        {"register":register,"run":run}[sys.argv[1]]()
