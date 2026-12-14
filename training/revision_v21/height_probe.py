"""One comparison of the remaining grasp parameter. Frozen actors, camera calls before grading."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
import os
import sys
import subprocess
import random
import time
import cv2
import torch
from training.revision_v2.contracts import check,digest,load,serial,publish,ROOT
from training.revision_v2.registry import historical,scheduled
from .contracts import OUT,OLD,HERE,REPORT,once
from .journal import bind,verify_authority,capacity,lease,consumed
from .recovery import wait_memory
from .contrast_collect import trial
from .roles import config
from .executor import isolated
from .inspector_fit import pixels
from .matched_lock import original,a1,isolated as matched,packet,ARMS,PROOF,FREEZE
from .review_labels import make_panels,inputs

PLAN=ROOT/"plans/revision-v21-height-probe.json"
ROLE="height_probe"
LEDGER=REPORT/"height-assignments.json"
AUTH=REPORT/(ROLE+"-authority.json")
LOCK=REPORT/"height-predictions.json"
STORE=OUT/"height_blind"
READY=STORE/"anonymous.json"


def assign(cfg,past):
    rng=random.Random(cfg["seed"])
    rows=[]
    for draw in range(cfg["draws"]):
        jitter=[round(rng.uniform(-u,u),4) for u in (2,3,4)]
        check(tuple(jitter) not in past,"Reused reset")
        past.add(tuple(jitter))
        group=digest(serial([ROLE,jitter]))[:20]
        for layout in cfg["layouts"]:
            jobs=list(product(cfg["setups"],range(cfg["repeats"]),cfg["menu"]))
            rng.shuffle(jobs)
            for ordinal,((mode,gap),rep,goal) in enumerate(jobs):
                match=digest(serial([group,layout,mode,gap,rep]))[:20]
                slot=digest(serial([match,goal]))[:20]
                rows.append(dict(role=ROLE,group=group,slot=slot,match=match,mode=mode,gap=gap,jitter=jitter,
                         layout=layout,arm="P1",goal=goal,draw=draw,ordinal=ordinal,replicate=rep,native=draw==rep==0))
    check(len(rows)==len({r["slot"] for r in rows})==cfg["attempts"]==96,"Wrong study cost")
    return rows


def register():
    cfg=load(PLAN)
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    verify_authority("inspector-freeze",digest(REPORT/"inspector-freeze-authority.json"))
    ctx=verify_authority("contrast_probe",digest(REPORT/"contrast_probe-authority.json"))
    check(load(PROOF)["freeze"]==digest(FREEZE) and cfg["menu"]==[[0,z] for z in (13,15,17)],"Wrong controls")
    previous=load(REPORT/"contrast-sensor.json")
    check(previous["summary"]["clear_misses"]>=2 and all(not r["headroom"] for r in previous["families"].values()),
          "No identified frozen-menu deficiency")
    paths=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),
           *(REPORT/(n+"-assignments.json") for n in ("review","handoff","qualification","motion",
                                                     "contrast","inspector-matched","foreground"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in paths:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    rows=assign(cfg,past)
    once(LEDGER,dict(rows=rows,plan=digest(PLAN)))
    files=[PLAN,LEDGER,FREEZE,PROOF,REPORT/"contrast_probe-authority.json",
         REPORT/"contrast-sensor.json",REPORT/"foreground-acquisition-authority.json",*paths,
         *(HERE/(name+".py") for name in ("height_probe","height_analysis","contrast_collect","contrast_analysis",
             "matched_lock","inspector_fit","inspector_rgb","events","record","instrument","executor","screen",
             "review_isolation","review_labels","reference","journal","roles"))]
    return bind(ROLE,files,dict(n=len(rows),bundle=ctx["bundle"],arms=list(ARMS),
                   primary="inspector",confirmation=False,training=False))


def collect(layout,key):
    ctx=verify_authority(ROLE,key)
    cfg=dict(load(PLAN),matching=config()["matching"])
    todo=[r for r in load(LEDGER)["rows"] if r["layout"]==layout and not consumed(OUT/"slots"/r["slot"],r,key)]
    if not todo:
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    wait_memory(12000,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-height-") as tmp:
        actor=isolated(Path(tmp),ctx["bundle"])
        try:
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v2.preparation import make
            env=make(layout)
            for r in todo:
                wait_memory(4500,cfg)
                capacity(cfg)
                trial(env,r,key,actor,cfg)
        finally:
            actor.close()


def run():
    key=digest(AUTH)
    verify_authority(ROLE,key)
    cfg=load(PLAN)
    check(datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()>2300,"Insufficient completion budget")
    check(not any((OUT/"slots"/r["slot"]).exists() for r in load(LEDGER)["rows"]),"No automatic reissue")
    for layout in cfg["layouts"]:
        log=OUT/"logs"/f"{ROLE}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.height_probe",
                layout,key],stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key,layout=layout))
        check(rc==0,"Interrupted acquisition")
    items=[]
    for r in load(LEDGER)["rows"]:
        f=OUT/"slots"/r["slot"]
        check(consumed(f,r,key),"Missing start")
        if load(f/"outcome.json")["status"]=="withdrawn":
            items.append(dict(id=r["slot"],seal=digest(f/"seal.json")))
    random.Random(32651214).shuffle(items)
    once(READY,dict(items=items,authority=key))
    lock()


def lock():
    src=load(READY)
    ctx=verify_authority(ROLE,src["authority"])
    check(not LOCK.exists() and not (STORE/"primary.json").exists() and
          not (REPORT/"height-external.json").exists(),"No retrospective calls")
    rows=[]
    with original() as old,a1() as first,matched() as current:
        for tok in src["items"]:
            f=OUT/"slots"/tok["id"]
            check(load(f/"started.json")["started_ns"]>load(REPORT/"inspector-matched-fit.json")["frozen_ns"],
                  "Late fit")
            rgb=pixels(f,tok)
            c,p=old(packet(rgb))
            rows.append(dict(**tok,original=dict(call=c,prob=p),**first(rgb),**current(rgb)))
    once(LOCK,dict(authority=src["authority"],source=digest(READY),freeze=digest(FREEZE),n=ctx["n"],
                   rows=rows,locked_ns=time.time_ns()))
    make_panels(src["items"],STORE,lambda item:inputs(item,OUT/"slots"/item["id"]))
    print("Locked all shadow arms",len(rows))


if __name__=="__main__":
    if len(sys.argv)==2:
        {"register":register,"run":run,"lock":lock}[sys.argv[1]]()
    elif len(sys.argv)==3 and sys.argv[1] in ("IO","OI"):
        try:
            collect(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Invalid operation")
