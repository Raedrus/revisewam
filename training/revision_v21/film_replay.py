"""Reproduce each filmed motor dispatch in isolated sensor-only workers."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import sys
import cv2
import numpy as np
from training.revision_v2.contracts import check,load,digest
from .contracts import OUT,REPORT,HERE,PARENT,once
from .instrument import read
from .screen import check_motor
from .executor import isolated
from .journal import verify_authority,bind
from .carry_probe import create_actor
from .carry_fit import LEDGER,TEST,LOCK

AUTH="film-replay"
FIRST=REPORT/"inspector-matched-assignments.json"
SOURCE=REPORT/"inspector_execution-authority.json"
RECEIPT=REPORT/(AUTH+"-authority.json")


def register():
    bind(AUTH,[SOURCE,LEDGER,FIRST,REPORT/"carry-film-authority.json",REPORT/"inspector-video.json",
               HERE/"instrument.py",HERE/"screen.py",HERE/"executor.py",HERE/"motor_worker.py",
               HERE/"film_replay.py",PARENT/"bundle.json",OUT/"actors/bundle.json"],
         dict(roles=["inspector_execution",TEST],draw=0,n=[8,12],confirmation=False))


def verify_demo(name):
    cv2.setNumThreads(1)
    verify_authority(AUTH,digest(RECEIPT))
    old=name=="inspector"
    role="inspector_execution" if old else TEST
    key=digest(SOURCE if old else LOCK)
    ctx=verify_authority(role,key)
    selection=[r for r in load(FIRST if old else LEDGER)["rows"] if r["role"]==role and r["draw"]==0]
    check(len(selection)==(8 if old else 12) and all(r["native"] for r in selection),"Wrong demonstration")
    if old:
        check({r["slot"] for r in selection}=={i for g in load(REPORT/"inspector-video.json")["chapters"]
            if g["kind"]==role for i in g["slots"]},"Wrong film")
    else:
        check((REPORT/"carry-predictions.json").is_file(),"Open assessment")
    proof=[]
    counts=Counter()
    for variant in sorted({x.get("variant","parent") for x in selection}):
        with ExitStack() as stack:
            if old:
                tmp=Path(stack.enter_context(TemporaryDirectory(prefix="rw21-film-check-")))
                b=isolated(tmp,ctx["bundle"])
                stack.callback(b.close)
            else:
                b=create_actor(stack,variant,ctx)
            for r in selection:
                if r.get("variant","parent")!=variant:
                    continue
                path=OUT/"slots"/r["slot"]
                m,info,cmd,crops=read(r,key)
                check(info["actor"]==b.identity and not info["engineered_control"] and info["arm"]=="P1" and
                     (old or info["carry_bundle"]==ctx["bundles"][variant]),"Model identity")
                log=check_motor(path,m,info,cmd,crops,"P1",b)
                c={k:int(np.sum(log["stage"]==i)) for i,k in enumerate(("GRASP","CARRY","PLACE"))}
                check(sum(c.values())==len(log) and not np.any(log["override"]),"Unaccounted control")
                counts.update(c)
                proof.append(dict(slot=r["slot"],seal=digest(path/"seal.json"),treatment=variant,commands=c,
                                  wire=digest(path/"motor.bin"),native_index=digest(path/"exposures.json")))
                print(name,len(proof),sum(counts.values()),flush=True)
    once(REPORT/(name+"-film-replay.json"),dict(authority=digest(RECEIPT),scope=key,rows=proof,
          totals=dict(counts),exact_decisions=sum(counts.values()),overrides=0,
          meaning="Full raw actor vector exactly equal from the recorded sensor packet at each decision."))
    print("Closed",name,counts)


if __name__=="__main__":
    if sys.argv[1]=="register":
        register()
    elif sys.argv[1] in ("inspector","carry"):
        verify_demo(sys.argv[1])
    else:
        raise ValueError("Unknown film")
