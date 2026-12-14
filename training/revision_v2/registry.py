"""Seal fresh independent resets, costs and exclusions before motion."""
import random
from pathlib import Path
from .contracts import (ROOT, SPEC, SPEC_SHA, OUT, GOALS, load, serial, digest,
                        verify, publish, check, TICKS, STRIDE)
import time
import shutil

PARENT = ROOT/"outputs/revision-confirmation-20261213-v1"
PLAN = ROOT/"plans/revision-v2-acquisition.json"
MANIFEST = OUT/"manifests/acquisition.json"


def historical():
    prior = {(0.,0.,0.),(.5,0.,0.)}
    def visit(x):
        if isinstance(x,dict):
            for k,val in x.items():
                if k in ("reset_jitter","jitter") and isinstance(val,list) and len(val)==3 and all(isinstance(v,(float,int)) for v in val):
                    prior.add(tuple(round(v,4) for v in val))
                elif k=="draws" and isinstance(val,list):
                    for d in val:
                        if isinstance(d,list) and len(d)==3 and all(isinstance(v,(float,int)) for v in d):
                            prior.add(tuple(round(v,4) for v in d))
                else:
                    visit(val)
        elif isinstance(x,list):
            for val in x:
                visit(val)
    for name in ("manifest.json","roles.json","calibration.json","evaluation.json","audit/jobs.json"):
        for p in (ROOT/"outputs").glob("*/"+name):
            if p.parent == OUT or not p.is_file():
                continue
            visit(load(p))
    return prior


def make(plan, prior):
    rng=random.Random(plan["seed"])
    rows=[]
    for role,count in plan["draws"].items():
        for i in range(count):
            jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
            check(tuple(jitter) not in prior,"Collision with earlier reset")
            prior.add(tuple(jitter))
            group=digest(serial([role,i,jitter]))[:20]
            layout=("IO","OI")[i%2]
            goals=list(GOALS)
            if role=="parity":
                goals=goals[:3]
            elif role.startswith("judge"):
                goals=goals[:3]
            elif role=="demo_fit":
                # Alternate full matched panels and interpolating goals.
                if i%4 in (2,3):
                    goals=goals[:3]+[(round(rng.uniform(-12,32),3), round(rng.uniform(13,17),3)) for _ in range(4)]
            rng.shuffle(goals)
            for index,goal in enumerate(goals):
                slot=digest(serial([group,goal,index]))[:20]
                rows.append(dict(slot=slot, group=group, role=role, draw=i, layout=layout,
                                 jitter=jitter, goal=list(goal), ordinal=index))
    check(len(set(r["slot"] for r in rows))==len(rows),"duplicate trial")
    return rows


def preflight():
    plan=load(PLAN)
    check(plan["spec"]==digest(SPEC)==SPEC_SHA,"Architecture version")
    check(tuple(plan["tick_caps"])==TICKS and plan["rgb_stride"]==STRIDE,"Control cadence")
    verify(ROOT,load(PARENT/"protocol.json")["sources"])
    check((ROOT/"sim/assets/panda.usd").is_file(),"Missing arm USD")
    check(digest(Path.home()/".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")==
          "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9","DINOv2 weights")
    check(shutil.disk_usage(OUT).free>plan["reserve_bytes"],"Insufficient disk")
    return plan


def register():
    plan=preflight()
    past=historical()
    parents=len(past)
    rows=make(plan,past)
    publish(MANIFEST,dict(plan_sha=digest(PLAN),past=parents,rows=rows,created=time.time_ns()))
    publish(MANIFEST.with_suffix(".sha256"),digest(MANIFEST).encode())
    print("past draws",parents,"registered",len(rows),digest(MANIFEST))


def scheduled():
    check(digest(MANIFEST)==MANIFEST.with_suffix(".sha256").read_text(),"Registry changed")
    m=load(MANIFEST)
    check(m["plan_sha"]==digest(PLAN),"Plan changed")
    return m["rows"]


if __name__=="__main__":
    register()
