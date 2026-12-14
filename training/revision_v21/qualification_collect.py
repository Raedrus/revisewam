"""Fresh qualification and controls. Each role has its own irreversible allocation."""
import random
import time
import os
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT,GOALS,SKILLS,PickupV2,check,load,serial,digest,publish
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.isolation import assemble,isolated_broker
from training.revision_v2.executor import run_policy
from training.revision_v2.handoff import arrival
from training.revision_v2.skill_controls import FixedViews,timed
from .contracts import HERE,OUT,OLD,REPORT,DESIGN,once
from .roles import SCHEDULE,config
from .actors import LEARNED
from .record import SensorTrace
from .journal import capacity,lease,bind,verify_authority,consumed,claim
from .recovery import wait_memory
from .executor import execute,isolated

PLAN=ROOT/"plans/revision-v21-qualification.json"
BASE=ROOT/"plans/revision-v2-policy-controls.json"
SCREEN=REPORT/"place-screen.json"
ROLES=("actor_qualify","controls","live_review_qualify")
LEDGER=REPORT/"qualification-assignments.json"


def assignments(plan,base,past):
    rng=random.Random(plan["seed"])
    rows=[]
    for role in ROLES:
        s=plan["roles"][role]
        ctrl=role=="controls"
        arms=base["controls"]["arms"] if ctrl else ["selected"]
        goals=base["controls"]["goals"] if ctrl else s.get("goals",list(map(list,GOALS)))
        for draw in range(s["draws"]):
            jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
            check(tuple(jitter) not in past,"Repeated qualification ancestor")
            past.add(tuple(jitter))
            group=digest(serial([role,jitter]))[:20]
            for layout in (["IO","OI"] if ctrl else [("IO","OI")[draw%2]]):
                jobs=[(a,g) for a in arms for g in goals]
                rng.shuffle(jobs)
                for ordinal,(arm,goal) in enumerate(jobs):
                    slot=digest(serial([group,layout,arm,goal]))[:20]
                    rows.append(dict(role=role,slot=slot,group=group,draw=draw,jitter=jitter,
                        layout=layout,goal=goal,arm=arm,ordinal=ordinal,native=draw==0 and arm=="selected"))
        check(sum(r["role"]==role for r in rows)==s["n"],"Allocation error")
    check(len({r["slot"] for r in rows})==len(rows),"Duplicate slot")
    return rows


def donor_controls():
    demos=[r for r in scheduled() if r["role"]=="demo_fit"]
    alternatives={}
    for g in load(BASE)["controls"]["goals"]:
        candidates=[]
        for d in demos:
            if d["goal"]==g:
                o=load(OLD/"slots"/d["slot"]/"outcome.json")
                if o["status"]=="withdrawn":
                    candidates.append((d["slot"],o["ticks"]))
        med=np.median([n for _,n in candidates])
        alternatives[str(g)]=min(candidates,key=lambda x:abs(x[1]-med))[0]
    return dict(replay=alternatives,fixed=demos[0]["slot"])


def finished():
    # An inadequate diagnostic closes that branch. It may never change the
    # candidate policy. There is a separate live reviewer gate below.
    paths=[]
    for k,parts in (("review",["fit","calibration","challenge"]),
                    ("handoff",["fit","calibration","challenge"])):
        for stage in parts:
            p=REPORT/(k+"-"+stage+".json")
            o=load(p)
            paths.append(p)
            if (stage=="calibration" and k=="review" and o["threshold"] is None) or not o.get("adequate",True):
                break
    return paths


def register(role):
    config()
    check(role in ROLES and digest(DESIGN)==load(PLAN)["design"],"Wrong authority")
    screen=load(SCREEN)
    chosen=screen["decision"]["candidate"]
    check(chosen in LEARNED and screen["decision"]["gates"][chosen]["passed"],"No qualifying learned candidate")
    closures=finished()
    if role!="actor_qualify":
        p=REPORT/"actor_qualify.json"
        check(load(p)["passed"],"No independent policy passage")
        closures.append(p)
    if role=="live_review_qualify":
        closures.extend([REPORT/"controls.json",REPORT/"review-challenge.json"])
        check(all(load(p)["passed"] for p in closures[-2:]),"Unqualified instruments")
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for f in [SCHEDULE,REPORT/"handoff-assignments.json",REPORT/"review-assignments.json",
              *(OLD/"cohorts").glob("*/schedule.json")]:
        past.update(tuple(r["jitter"]) for r in load(f)["rows"])
    rows=assignments(load(PLAN),load(BASE),past)
    donors=donor_controls()
    once(LEDGER,dict(plan=digest(PLAN),screen=digest(SCREEN),candidate=chosen,rows=rows,donors=donors))
    files=[LEDGER,PLAN,BASE,SCREEN,DESIGN,OUT/"actors/bundle.json",ROOT/"plans/revision-v2-acquisition.json",
           ROOT/"sim/revisewam_v21/scene.py",ROOT/"sim/revisewam_v2/scene.py",*closures]
    files.extend(HERE/(x+".py") for x in ("qualification_collect","qualify","events","screen","executor","journal",
                 "instrument","roles","record","motor_worker","actors","review","review_labels","review_fit","reference",
                 "review_worker","review_isolation"))
    files.extend(ROOT/"training/revision_v2"/(x+".py") for x in ("qualify","skill_controls","demonstrator",
                 "collect","isolation","executor","visual_judge","handoff","sensors","actuator","features"))
    files.extend([OLD/"actors"/x/"bundle.json" for x in ("one00","bc04","bc05")])
    files.extend(OLD/"slots"/x/"seal.json" for x in [donors["fixed"],*donors["replay"].values()])
    if role=="live_review_qualify":
        files.extend(REPORT/(name+".json") for name in ("review-isolation","review-calibration","review-predictions"))
        files.extend([ROOT/"plans/revision-v21-review.json",OUT/"review/judge/seal.json"])
    files.extend([ROOT/"training/rack_skills.py",ROOT/"outputs/mini-pilot-v2/held_offset.py"])
    return bind(role,files,dict(bundle=screen["bundle"],candidate=chosen,role=role,
                n=sum(r["role"]==role for r in rows),allow_updates=False))


class Masked(FixedViews):
    def predict(self,p,pixel,arm):
        return self.broker.predict(*self.mask(p,pixel),arm)


def trial(r,key,env,drivers,donor,candidate):
    f=OUT/"slots"/r["slot"]
    claim(f,r,key)
    started=time.monotonic()
    goal=PickupV2(*r["goal"])
    name=r["arm"]
    kind={"teacher":"teacher","time_replay":"replay"}.get(name,"actor")
    tr=SensorTrace(env,f,env.reset(r["jitter"]),kind,native=r["native"])
    if name=="teacher":
        from training.revision_v2.demonstrator import teacher
        status=teacher(tr,goal)
        if "arrival" in tr.info["boundaries"]:
            from training.revision_v2.replay import camera
            # Preserve script result. Score its handoff using the same sensor test.
            t=tr.info["boundaries"]["arrival"]
            tr.info["arrived"]=arrival(camera(f/"arrival-wrist.png"),tr.q[t])
    elif name=="time_replay":
        status=timed(tr,goal,donor["replay"][str(r["goal"])])
    elif name in ("one00","bc04"):
        status=run_policy(tr,goal,drivers[name])
    else:
        broker=drivers["selected"]
        if name.startswith("blind_"):
            broker=Masked(broker,donor["fixed"],SKILLS.index(name[6:]))
        else:
            check(name=="selected","Unknown control")
        status=execute(tr,goal,broker,candidate)
    tr.finish(status)
    if status=="withdrawn":
        publish(OUT/"audit_only"/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(f/"seal.json")))
    print("CLOSED",r["slot"],status,round(time.monotonic()-started,2),flush=True)


def worker(role,layout,key):
    cfg=config()
    ctx=verify_authority(role,key)
    check(ctx["role"]==role,"Role changed")
    data=load(LEDGER)
    rows=[r for r in data["rows"] if (r["role"],r["layout"])==(role,layout)]
    todo=[r for r in rows if not consumed(OUT/"slots"/r["slot"],r,key)]
    if not todo:
        return
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    wait_memory(12000 if role=="controls" else 9300,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-qualification-") as tmp:
        drivers={"selected":isolated(Path(tmp),ctx["bundle"])}
        try:
            if role=="controls":
                for name in ("one00","bc04"):
                    d=Path(tmp)/name
                    d.mkdir()
                    drivers[name]=isolated_broker(d)(assemble(d,OLD/"actors"/name))
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v21.scene import make
            env=make(layout)
            for r in todo:
                capacity(cfg)
                wait_memory(3600,cfg)
                trial(r,key,env,drivers,data["donors"],data["candidate"])
        finally:
            for v in drivers.values():
                v.close()


def launch(role):
    key=register(role)
    for layout in ("IO","OI"):
        p=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with p.open("xb") as out:
            result=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.qualification_collect",
                          role,layout,key],stdout=out,stderr=subprocess.STDOUT)
        publish(p.with_suffix(".json"),dict(exit=result.returncode,authority=key,layout=layout))
        check(result.returncode==0,"Incomplete role")
    from .qualify import close
    close(role)


if __name__=="__main__":
    if len(sys.argv)==2:
        launch(sys.argv[1])
    elif len(sys.argv)==4 and sys.argv[1] in ROLES:
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Denied")
