"""Finite amendment runner. Training, prediction and external scoring have separate entry points."""
import argparse
from datetime import datetime
import subprocess
import sys
import time
from training.revision_v2.contracts import check,load,digest,ROOT
from .contracts import REPORT,OUT,HERE
from .journal import verify_authority,bind
from .recovery import host_available

A2=ROOT/"plans/revision-v21-inspector-matched.json"
STORE=OUT/"inspector/matched"
A2_STAGES=(
  (STORE/"initial.json","inspector_matched_teacher",()),
  (REPORT/"inspector-matched-freeze-authority.json","matched_fit",()),
  (REPORT/"inspector-matched-isolation.json","matched_lock",("smoke",)),
  (STORE/"inspector_challenge.json","inspector_collect",("inspector_challenge",)),
  (REPORT/"inspector_challenge-predictions.json","matched_lock",("inspector_challenge",)),
  (STORE/"inspector_execution.json","inspector_collect",("inspector_execution",)),
  (REPORT/"inspector_execution-predictions.json","matched_lock",("inspector_execution",)))
H2_STAGES=((OUT/"foreground/foreground_challenge.json","handoff_repair",()),
            (OUT/"foreground/foreground_cal/panels.json","foreground_study",("panels","foreground_cal")))


def invoke(mod,*args):
    print("Running",mod,*args,flush=True)
    subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21."+mod,*args],
                   cwd=ROOT,check=True)


def guarded():
    cfg=load(A2)
    check(not cfg["confirmation"],"Closed")
    return datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()


def run(stages):
    for receipt,mod,args in stages:
        if receipt.exists():
            continue
        reserve=300
        if mod=="inspector_collect":
            reserve=2650 if args[0]=="inspector_execution" else 650
        if mod=="handoff_repair":
            reserve=1550
        check(guarded()>reserve,"Insufficient time for registered study")
        if mod in ("handoff_repair","inspector_collect"):
            check(host_available()>12000,"Insufficient host memory")
        invoke(mod,*args)
        check(receipt.is_file(),"Stage produced no receipt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("matched","foreground","audit","check","chain"))
    mode=parser.parse_args().phase
    if mode=="check":
        for f,m,args in A2_STAGES+H2_STAGES:
            print(f.name,"closed" if f.exists() else "pending")
        return
    verify_authority("inspector-matched",digest(REPORT/"inspector-matched-authority.json"))
    if mode=="audit":
        for f,_,_ in A2_STAGES:
            check(f.is_file(),"Predictions not yet closed")
        for role in ("inspector_challenge","inspector_execution"):
            if not (REPORT/(role+"-external.json")).exists():
                invoke("matched_audit",role)
        return
    if mode=="chain":
        # Wait only for the running, explicitly charged collection. Do not
        # silently reopen any failed slot. No grade controls scheduling.
        while not (STORE/"inspector_fit.json").is_file():
            check(guarded()>3600,"Study window expired")
            time.sleep(5)
    if mode in ("matched","chain"):
        check((STORE/"inspector_fit.json").is_file(),"No closed fit study")
        run(A2_STAGES)
    if mode in ("foreground","chain"):
        verify_authority("foreground-acquisition",digest(REPORT/"foreground-acquisition-authority.json"))
        run(H2_STAGES)
    print("Predictions or calibration packets sealed. External grades stay closed.",flush=True)


if __name__=="__main__":
    main()
