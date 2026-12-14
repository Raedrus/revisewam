"""Fixed actor experiments. Setup never reaches the policy channel."""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
from .contracts import HERE,OUT,REPORT,ROOT,GOALS,SPEC_SHA,load,publish,digest,check,verify
from .registry import MANIFEST
from .cohorts import Register,source_files,path,locked,tag
from .executor import Broker,run_policy
from .skill_controls import require_screen
from .matching import DEVELOP

ARCHIVE=ROOT/"plans/revision-v2-archive.json"


def approved():
    selected=require_screen()
    q=load(REPORT/"actor-qualified.json")
    check(q["passed"] and q["actor"]==selected["bundle"] and
          q["controls"]==digest(REPORT/"skill-controls.json") and
          q["isolation"]==digest(REPORT/"qualifying-replay.json") and
          q["screen"]==digest(REPORT/"actor-screen.json"),"Missing learned control qualification")
    return selected


def identifiable(actor):
    # This condition is decided on validation only, independently of probe outcomes.
    for lo in (0,4):
        d=load(REPORT/f"actor_valid-{lo}-{lo+4}.json")
        if d["actor"]==actor:
            rows=d["rows"]
            break
    else:
        raise ValueError("Actor missing from validation")
    cells=defaultdict(dict)
    for r in rows:
        if tuple(r["goal"]) in GOALS[:3]:
            cells[r["layout"],r["draw"]][r["goal"][0]]=r["task"]
    checks={}
    for layout,expected in (("IO",12),("OI",-12)):
        checks[layout]=sum(group==layout and series=={x:(x==expected) for x in (-12,12,32)}
            for (group,i),series in cells.items())
    return dict(validation=checks,eligible=min(checks.values())>=2)


def check_ready(name,data):
    selected=approved()
    check(data["description"]["actor"]==selected["bundle"],"Actor drift")
    if name!="judge_transfer":
        check(load(REPORT/"judge-transfer.json")["passed"],"Unqualified review domain")
    if name in ("archive","interventions"):
        exit_record=load(REPORT/"probe-exit.json")
        check(exit_record["archive"]==digest(ARCHIVE) and exit_record["eligible_k0"],"No admitted study")


def add_probe_rows(bank,cfg):
    a,b=cfg["action"],cfg["hand"]
    for i in range(a["draws"]):
        tasks=[(gap,goal,rep) for gap in a["gaps"] for goal in a["goals"] for rep in range(a["repeats"])]
        bank.rng.shuffle(tasks)
        for gap,goal,rep in tasks:
            bank.add(a["role"],i,a["layout"],goal,mode=a["mode"],gap=gap,repeat=rep,
                     job="action"+str(i%2),match=tag(a["role"],i,gap))
    for layout in b["layouts"]:
        for i in range(b["draws"]):
            tasks=[(mode,rep) for mode in b["modes"] for rep in range(b["repeats"])]
            bank.rng.shuffle(tasks)
            for mode,rep in tasks:
                bank.add(b["role"],i,layout,b["goal"],mode=mode,gap=b["gap"],repeat=rep,
                     job="hand"+layout,match=tag(b["role"],i,layout,mode))
    return a["attempts"]+b["attempts"]


def add_archive_rows(bank,cfg):
    for k in ("A","B"):
        for role,n in cfg[k]["roles"].items():
            for i in range(n):
                if k=="A":
                    mode,gap=[("free",None),("flat2",4),("free",None),("flat2",16)][i%4]
                    tasks=[("tray",g,r) for g in cfg["goals"] for r in (0,1)]
                else:
                    mode,gap="free",None
                    tasks=[(layout,g,0) for layout in cfg[k]["layouts"] for g in cfg["goals"][:4]]
                bank.rng.shuffle(tasks)
                for layout,goal,rep in tasks:
                    bank.add(role,i,layout,goal,mode=mode,gap=gap,repeat=rep,native=True,
                           job=("A"+str(i%2)) if k=="A" else ("B"+layout))
    return cfg["A"]["attempts"]+cfg["B"]["attempts"]


def add_interventions(bank,cfg):
    c=cfg["intervention"]
    for i in range(c["draws"]):
        layout=("IO","OI")[i%2]
        tasks=[(j,v) for j in range(3) for v in c["perturb_rad"]]
        bank.rng.shuffle(tasks)
        for j,v in tasks:
            bank.add(c["role"],i,layout,[0,13],mode="free",gap=None,stage=j,
                joint=c["joint"],tick=c["stage_tick"][j],delta=v,
                job="intervene"+layout,match=tag(c["role"],i,layout))
    return c["attempts"]


def register(name):
    selected=approved()
    dev=load(DEVELOP)
    archive=load(ARCHIVE)
    check(dev["spec"]==archive["spec"]==SPEC_SHA,"Wrong spec")
    files=[HERE/"effects.py",HERE/"matching.py",HERE/"skill_audit.py",HERE/"skill_controls.py",
           ROOT/"sim/revisewam_v2/preparation.py",OUT/"actors"/selected["name"]/"bundle.json",
           OUT/"actor_selection.json",REPORT/"judge.json",REPORT/"actor-qualified.json",DEVELOP,ARCHIVE]
    if name=="judge_transfer":
        c=dev["judge_transfer"]
        bank=Register(name,c["seed"])
        for layout in c["layouts"]:
            tasks=[(i,g,mode,gap) for i in range(c["draws"]) for g in c["goals"] for mode,gap in c["supports"]]
            bank.rng.shuffle(tasks)
            for i,g,mode,gap in tasks:
                bank.add(name,i,layout,g,mode=mode,gap=gap,job="review"+layout)
        n=c["attempts"]
        files.append(HERE/"transfer_review.py")
    elif name=="probes":
        bank=Register(name,dev["seed"])
        n=add_probe_rows(bank,dev)
        files.extend([HERE/"probes.py",HERE/"readouts.py",REPORT/"judge-transfer.json"])
    elif name=="archive":
        bank=Register(name,archive["seed"])
        n=add_archive_rows(bank,archive)
        files.extend([REPORT/"probe-exit.json",REPORT/"judge-transfer.json"])
    elif name=="interventions":
        bank=Register(name,archive["seed"]+1)
        n=add_interventions(bank,archive)
        files.extend([REPORT/"probe-exit.json",REPORT/"judge-transfer.json"])
    else:
        raise ValueError("No schedule")
    data=dict(actor=selected["bundle"],model=selected["name"],k0=identifiable(selected["bundle"]))
    check_ready(name,dict(description=data))
    return bank.seal(data,source_files(files),n)


class StopBeforePlace(Exception):
    pass


class Driver:
    def __init__(self,broker,row,trace):
        self.broker=broker
        self.identity=broker.identity
        self.trace=trace
        self.ticks=[0,0,0]
        self.stop=row["role"] in ("A_fit","A_valid")
        self.change=None if row["role"]!="dynamics_intervene" else (
            row["stage"],row["tick"],row["joint"],row["delta"])

    def predict(self,p,pixel):
        if self.stop and p.stage==2:
            raise StopBeforePlace()
        a,e,b,h=self.broker.predict(p,pixel)
        t=self.ticks[p.stage]
        self.ticks[p.stage]+=1
        if self.change and self.change[:2]==(p.stage,t):
            _,_,joint,delta=self.change
            self.trace.info["intervention"]=dict(tick=p.tick,stage=p.stage,joint=joint,
                actor_row=a[0].tolist(),request=delta)
            a=a.copy()
            a[0,joint]+=delta
        return a,e,b,h


def bind(data,todo):
    model=data["description"]["model"]
    broker=Broker(OUT/"actors"/model)
    check(broker.identity==data["description"]["actor"],"Model mismatch")
    def for_row(r):
        def run(tr,intent):
            control=Driver(broker,r,tr)
            try:
                return run_policy(tr,intent,control)
            except StopBeforePlace:
                check(control.stop and tr.info["arrived"] and control.ticks[2]==0,"Invalid archive handoff")
                return "pickup_only"
        return run
    return "actor",for_row,broker.close


if __name__=="__main__":
    from .supplement import launch
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=["judge_transfer","probes","archive","interventions"])
    cli.add_argument("--register-only",action="store_true")
    args=cli.parse_args()
    if not path(args.name).exists():
        register(args.name)
    data=locked(args.name)
    check_ready(args.name,data)
    if not args.register_only:
        launch(args.name)
