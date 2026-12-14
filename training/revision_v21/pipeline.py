"""Finite development runner. No promotion or confirmation path in this build.

A separate reviewer closes the blind optical decisions. This runner cannot
invent votes, use evaluator labels to select an action, or retry an experiment.
"""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from training.revision_v2.contracts import ROOT,check,digest,load,publish
from .contracts import REPORT,OUT,HERE,PLAN,DESIGN
from .journal import capacity,verify_authority
from .recovery import host_available

TARGETS=("motion_probe","contrast_probe","context_predictions","projection_predictions")
PROFILES=("inspect","offline","development","stream","confirm","audit")


def verdicts(folder=REPORT):
    def read(name):
        path=folder/(name+".json")
        return load(path) if path.is_file() else {}
    actor=read("actor_qualify")
    staged=read("review-challenge")
    handoff=read("handoff-challenge")
    controls=read("controls")
    live=read("live_review_qualify")
    inst=read("M1")
    screen=read("place-screen")
    support={}
    for rack in ("IO","OI"):
        support["staged_"+rack]=staged.get("families",{}).get(rack,{}).get("passed")
        support["live_"+rack]=live.get("families",{}).get(rack,{}).get("passed")
    for family in ("free","flat2"):
        support["handoff_"+family]=handoff.get("statistics",{}).get(family,{}).get("multi",{}).get("passed")
    checks=dict(motor=actor.get("passed"),controls=controls.get("passed"),**support)
    motion=read("motion-probe")
    contrast=read("contrast-sensor")
    open_roles=[k for k,v in checks.items() if v is None]
    if not motion:
        open_roles.append("motion_probe")
    if not contrast:
        open_roles.append("contrast_probe")
    return dict(instrumentation=dict(completed=inst.get("completed"),charged_loss=inst.get("interrupted")),
         candidate=screen.get("decision",{}).get("candidate"),gates=checks,
         blocked=[k for k,v in checks.items() if v is False],pending=open_roles,
         motion_groups={k:v["groups"] for k,v in motion.get("summary",{}).items()},
         centered_rescue={k:v["headroom"] for k,v in contrast.get("families",{}).items()},
         qualified_live_routing=False,stream_permitted=False,confirmation_permitted=False)


def progress():
    result={}
    for name in ("place-schedule","review-assignments","handoff-assignments","qualification-assignments",
                 "motion-assignments","contrast-assignments"):
        f=REPORT/(name+".json")
        if not f.exists():
            continue
        root={"review-assignments":OUT/"review/pairs","handoff-assignments":OUT/"handoff/slots",
              "motion-assignments":OUT/"motion_probe/slots"}.get(name,OUT/"slots")
        for row in load(f)["rows"]:
            a=result.setdefault(row["role"],dict(assigned=0,started=0,sealed=0))
            d=root/row["slot"]
            a["assigned"]+=1
            a["started"]+=int((d/"started.json").is_file())
            a["sealed"]+=int((d/"seal.json").is_file())
    return result


def seconds_left(cfg):
    return datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()


def choose(gates,exists):
    """Consume only pending, authorized studies. Never look at a physical score."""
    check(gates["candidate"]=="P1" and gates["gates"]["motor"] is True and
          gates["gates"]["controls"] is True,"Motor gate closed")
    for role in ("staged_IO","staged_OI","live_IO","live_OI"):
        check(type(gates["gates"][role]) is bool,"Optical panel is open")
    check(all(gates["gates"][k] is True for k in ("staged_IO","staged_OI")),"Missing prequalification")
    for out,role in zip(("motion-probe","contrast-blinded","context-predictions","projection-locked"),
                        TARGETS,strict=True):
        if out not in exists:
            return role
    return None


def invoke(name,*args):
    subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21."+name,*args],
                   cwd=ROOT,check=True)


def advance(single=False):
    """Run the independent probes serially. New use requires a new allocation."""
    cfg=load(PLAN)
    check(not cfg["confirmation"] and digest(DESIGN)==cfg["design"],"Changed permission")
    path=OUT/"development.lock"
    with path.open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(len(TARGETS)+1):
            done={p.stem for p in REPORT.glob("*.json")}
            if (OUT/"contrast_blind/panels.json").exists():
                done.add("contrast-blinded")
            role=choose(verdicts(),done)
            if role is None:
                print("Evidence probes sealed. No autonomous advancement beyond blinded review.")
                return
            physical=role in TARGETS[:2]
            allowance={"motion_probe":1200,"contrast_probe":2150,"context_predictions":240,
                       "projection_predictions":220}[role]
            if physical:
                check(not (REPORT/(role+"-authority.json")).exists(),"Cannot retry a bound study")
            check(seconds_left(cfg)>allowance,"Insufficient wall time for next stage")
            capacity(cfg)
            reserve=14000 if physical else 4600
            check(host_available()>=reserve,"Insufficient free host RAM")
            key=OUT/"receipts"/("start-"+role+".json")
            publish(key,dict(role=role,plan=digest(PLAN),program=digest(HERE/"pipeline.py"),time=time.time(),
                 host_mib=host_available(),remaining=seconds_left(cfg)))
            print("Admitted",role,flush=True)
            if role=="motion_probe":
                invoke("impulse_collect")
            elif role=="contrast_probe":
                invoke("contrast_collect")
            elif role=="context_predictions":
                invoke("context_shadow","lock")
            elif role=="projection_predictions":
                invoke("projection_probe","lock")
            if single:
                return


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("profile",choices=PROFILES)
    cli.add_argument("--one",action="store_true")
    cli.add_argument("--local",action="store_true")
    a=cli.parse_args()
    check(not a.local or a.profile=="audit","Local data audit only")
    check(not a.one or a.profile=="development","Single stage only in development")
    if a.profile=="inspect":
        print(json.dumps(dict(evidence=verdicts(),execution=progress()),sort_keys=True,indent=2))
    elif a.profile=="audit":
        subprocess.run([sys.executable,"-B","handoff/check_v21.py",*(["--local"] if a.local else [])],
                       cwd=ROOT,check=True)
    elif a.profile=="offline":
        subprocess.run([sys.executable,"-B","-m","pytest","-q",str(HERE/"tests"),"--tb=short"],
                       cwd=ROOT,check=True)
    elif a.profile=="development":
        advance(a.one)
    else:
        cli.error("No authority for "+a.profile+". The development build cannot open this role.")


if __name__=="__main__":
    main()
