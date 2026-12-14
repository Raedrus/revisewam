"""Finite staged reviewer study. Its setup and assignments cannot enter learning."""
from pathlib import Path
import os
import sys
import subprocess
import random
import time
import numpy as np
import cv2
from training.revision_v2.contracts import ROOT,check,load,digest,publish,serial,verify
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.collect import png
from .contracts import OUT,OLD,REPORT,HERE,DESIGN,once
from .roles import config,SCHEDULE
from .journal import claim,consumed,lease,capacity,bind,verify_authority
from .recovery import wait_memory

REVIEW=OUT/"review"
PLAN=ROOT/"plans/revision-v21-review.json"
LEDGER=REPORT/"review-assignments.json"
ROLES=("judge_fit","judge_cal","judge_challenge")
AUTH="review-acquisition"


def build(cfg,prior):
    rng=random.Random(cfg["seed"])
    rows=[]
    for role in ROLES:
        for layout in cfg["independent_layouts"]:
            n=cfg["coverage"][role]
            check(n%12==0,"Incomplete reference blocks")
            types=cfg["per_twelve"]*(n//12)
            rng.shuffle(types)
            for j,mode in enumerate(types):
                jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
                check(tuple(jitter) not in prior,"Review ancestry collision")
                prior.add(tuple(jitter))
                slot=digest(serial(["staged review",role,jitter]))[:20]
                x,y,z=rng.uniform(-.9,.9),rng.uniform(-.9,.9),rng.uniform(19,25)
                angle=rng.uniform(-1,1)
                roll=pitch=0.
                if mode=="lateral":
                    y=rng.choice((-1,1))*rng.uniform(6,11)
                    z=46.
                elif mode=="end":
                    x=rng.choice((-1,1))*rng.uniform(8,15)
                    z=42.
                elif mode in ("edge","side_dim"):
                    y=rng.choice((-1,1))*rng.uniform(24,47)
                    z=52.
                elif mode=="crooked":
                    angle=rng.choice((-1,1))*rng.uniform(9,25)
                    z=48.
                elif mode=="tilt":
                    pitch=rng.choice((-1,1))*rng.uniform(12,24)
                    y+=rng.choice((-1,1))*rng.uniform(4,9)
                    z=62.
                elif mode=="occluded":
                    z=42.
                    y=rng.uniform(-8,8)
                gain=rng.uniform(.59,.79) if mode.endswith("_dim") else 1.
                pos=None if mode=="empty" else [.340+x*.001,.115+y*.001,z*.001]
                rows.append(dict(slot=slot,group=slot,layout=layout,role=role,jitter=jitter,
                    position=pos,rpy=[roll,pitch,angle],mode=mode,gain=gain,ordinal=j))
    check(len({r["slot"] for r in rows})==len(rows)==120,"Unbudgeted reference examples")
    return rows


def register():
    parent=load(REPORT/"place-screen.json")
    check(len(parent["rows"])==144 and parent["source"]==digest(HERE/"screen.py"),"Motor screen incomplete")
    check(load(REPORT/"reference-check.json")["passed"],"Earlier reference not prequalified")
    cfg=load(PLAN)
    check(cfg["design"]==digest(DESIGN),"Change of design")
    prior=historical()
    for r in scheduled():
        prior.add(tuple(r["jitter"]))
    for p in [SCHEDULE,*(OLD/"cohorts").glob("*/schedule.json")]:
        prior.update(tuple(r["jitter"]) for r in load(p)["rows"])
    rows=build(cfg,prior)
    once(LEDGER,dict(plan=digest(PLAN),rows=rows))
    files=[LEDGER,PLAN,REPORT/"place-screen.json",REPORT/"reference-check.json",HERE/"review_acquisition.py",
           HERE/"review.py",HERE/"review_fit.py",HERE/"review_labels.py",HERE/"reference.py",HERE/"journal.py",
           ROOT/"sim/revisewam_v21/review_scene.py",ROOT/"sim/revisewam_v21/scene.py",ROOT/"sim/revisewam_v2/scene.py"]
    return bind(AUTH,files,dict(n=len(rows),scope="Staged sensors. No action, task or transfer credit."))


def appearance(rgb,k,job):
    out=np.rint(rgb.astype(np.float32)*job["gain"]).clip(0,255).astype(np.uint8)
    if job["mode"]=="occluded":
        # Controlled sensor corruption, recorded as such, never a physical failure.
        ys,xs=((slice(365,652),slice(455,824)) if k=="comparison" else
               (slice(199,512),slice(705,1022)))
        out[ys,xs]=[101,101,101]
    return out


def stage(env,row,authority):
    from sim.revisewam_v21.review_scene import generate
    f=REVIEW/"pairs"/row["slot"]
    claim(f,row,authority)
    before,after=generate(env,row)
    for t,views in (("start",before),("settled",after)):
        for name,rgb in views.items():
            check(rgb.shape==(960,1280,3) and rgb.dtype==np.uint8 and rgb.std()>6.,"Camera invalid")
            if row["gain"]!=1. or row["mode"]=="occluded":
                png(f/("original-"+t+"-"+name+".png"),rgb)
            png(f/(t+"-"+name+".png"),appearance(rgb,name,row))
    publish(f/"seal.json",{p.name:digest(p) for p in f.iterdir()})
    publish(REVIEW/"audit_only"/(row["slot"]+".json"),env.audit_only()|dict(seal=digest(f/"seal.json")))
    print("CAPTURE",row["slot"],flush=True)


def collect(layout,key):
    verify_authority(AUTH,key)
    rows=[r for r in load(LEDGER)["rows"] if r["layout"]==layout]
    todo=[r for r in rows if not consumed(REVIEW/"pairs"/r["slot"],r,key)]
    if not todo:
        return
    cfg=config()
    wait_memory(8000,cfg)
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    with lease(cfg):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v21.scene import make
        env=make(layout)
        for row in todo:
            wait_memory(2400,cfg)
            capacity(cfg)
            stage(env,row,key)


def release_anonymous(key):
    verify_authority(AUTH,key)
    rng=random.Random(583579)
    for role in ROLES:
        ids=[]
        for row in load(LEDGER)["rows"]:
            if row["role"]!=role:
                continue
            f=REVIEW/"pairs"/row["slot"]
            check(consumed(f,row,key),"Review incomplete")
            ids.append(dict(id=row["slot"],seal=digest(f/"seal.json")))
        rng.shuffle(ids)
        once(REVIEW/"anonymous"/(role+".json"),dict(authority=key,role=role,entries=ids))


def main():
    key=register()
    for layout in ("IO","OI"):
        p=OUT/"logs"/f"review-{layout}-{time.time_ns()}.log"
        with p.open("xb") as s:
            subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.review_acquisition",
                            layout,key],stdout=s,stderr=subprocess.STDOUT,check=True)
    release_anonymous(key)


if __name__=="__main__":
    if len(sys.argv)==1:
        main()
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
        raise ValueError("Unknown allocation")
