"""Allocate a bundle before starting new learner-controlled simulation slots."""
import argparse
import time
from .contracts import OUT,REPORT,HERE,ROOT,load,digest,publish,verify,check
from .registry import MANIFEST,preflight,scheduled
from .run import batch


def reserve(role,lo,hi,bundle):
    cfg=preflight()
    check(role in ("actor_rollin_fit","actor_valid","actor_qualify"),"Wrong role")
    check(0<=lo<hi<=cfg["draws"][role],"Out of budget")
    if role=="actor_rollin_fit":
        size=cfg["correction"]["max_draws_per_round"]
        check(lo//size==(hi-1)//size,"Excess round")
    if role=="actor_qualify":
        check(lo==0 and hi==cfg["draws"][role],"Qualification must run as a whole")
    model=OUT/"actors"/bundle
    verify(model,load(model/"bundle.json"))
    identity=digest(model/"bundle.json")
    schedule=scheduled()
    if role in ("actor_valid","actor_qualify"):
        from .acquisition import candidates
        options=candidates()
        if role=="actor_valid":
            check(lo in (0,4) and hi==lo+4 and options[lo//4]["bundle"]==identity,"Validation order")
        else:
            from .acquisition import select
            check(select()["bundle"]==identity,"Qualification selection")
    files=[HERE/k for k in ("policy.py","features.py","actuator.py","actors.py","executor.py","handoff.py",
                           "rgb.py","acquisition.py","run.py","replay.py","visual_judge.py",
                           "control_data.py","feedback.py","contracts.py","collect.py","qualify.py","rounds.py")]
    names=[r["slot"] for r in schedule if r["role"]==role and lo<=r["draw"]<hi]
    record=dict(role=role,lo=lo,hi=hi,slots=names,model=identity,manifest=digest(MANIFEST),
                programs={str(k.relative_to(ROOT)):digest(k) for k in files},
                feedback=digest(REPORT/"judge.json"))
    check(load(REPORT/"judge.json")["passed"],"Missing feedback")
    prefix=OUT/"allocations"
    for draw in range(lo,hi):
        path=prefix/(role+f"-{draw}.json")
        if path.exists():
            check(load(path)==record,"Attempted reallocation")
        else:
            publish(path,record)
    return schedule


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("role")
    p.add_argument("lo",type=int)
    p.add_argument("hi",type=int)
    p.add_argument("actor")
    args=p.parse_args()
    rows=reserve(args.role,args.lo,args.hi,args.actor)
    batch(args.role,rows,args.lo,args.hi,args.actor)
    from .qualify import study
    study(args.role,args.lo,args.hi,True)
