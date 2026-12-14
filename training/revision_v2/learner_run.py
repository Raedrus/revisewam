"""Advance an already trained registry through selection and a single qualification sweep."""
import time
from .contracts import OUT,REPORT,check,digest,load,publish
from .registry import scheduled,MANIFEST,preflight
from .acquisition import candidates,select,assess
from .rounds import reserve
from .run import batch
from .qualify import study


def stop(state,reason):
    row=dict(state=state,reason=reason,registry=digest(MANIFEST))
    print(row,flush=True)
    path=REPORT/"acquisition-exit.json"
    if not path.exists():
        publish(path,row)
    check(load(path)==row,"Attempted reopening")
    return row


def advance():
    preflight()
    if (REPORT/"acquisition-exit.json").exists():
        return load(REPORT/"acquisition-exit.json")
    for i in (0,4,8):
        data=load(REPORT/f"actor_rollin_fit-{i}-{i+4}.json")
        check(data["registry"]==digest(MANIFEST) and len(data["rows"])==28,"Missing prior round")
    for i,model in enumerate(candidates()):
        lo,hi=4*i,4*i+4
        cohort=reserve("actor_valid",lo,hi,model["name"])
        batch("actor_valid",cohort,lo,hi,model["name"])
        study("actor_valid",lo,hi,True)
    selected=select()
    if not selected["name"]:
        return stop("CLOSE_LIMITED","No eligible policy on validation")
    cohort=reserve("actor_qualify",0,6,selected["name"])
    batch("actor_qualify",cohort,0,6,selected["name"])
    study("actor_qualify",0,6,True)
    if not assess():
        return stop("CLOSE_LIMITED","Registered actor screen failed")
    return stop("NEED_CONTROLS","Paired skill controls and replay still required")


if __name__=="__main__":
    advance()
