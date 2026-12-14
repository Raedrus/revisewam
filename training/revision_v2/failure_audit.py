"""Reporting sink after every K=0 decision has been sealed.

Isolate where an attempt stopped. No grades or diagnostics may be consumed
by a study, planner, correction routine, replay memory or prospective stream.
"""
from collections import Counter,defaultdict
import numpy as np
from .contracts import OUT,REPORT,load,check,digest
from .cohorts import receipt,locked
from .dataset import read
from .replay import unpack
from .skill_audit import opening_log
from .evaluate import physical


def reason(o,obs,verdict):
    if verdict["unaided"]:
        return "pass"
    if o["status"]!="withdrawn":
        return o["status"]
    if obs["open_command"] is None:
        return "withheld"
    if obs["measured"] is None:
        return "no_open_response"
    if obs["final_gap_mm"]<45:
        return "closed_again"
    return "other_terminal_miss"


def audit(r,label):
    f=OUT/"slots"/r["slot"]
    records=load(f/"seal.json")
    for k in ("motion.npz","outcome.json"):
        check(digest(f/k)==records[k],"Stale execution")
    obs=opening_log(unpack(f/"motion.npz"))
    out=load(f/"outcome.json")
    result=physical(r["slot"])
    check(out["source"]=="actor" and out["assistance"]==0,"Mixed controller")
    checks=result.get("checks",{})
    hidden=OUT/"audit_only"/(r["slot"]+".json")
    return dict(slot=r["slot"],role=r["role"],draw=r["draw"],layout=r["layout"],
                goal=r["goal"],origin=digest(f/"seal.json"),stage=out["status"],motion=obs,
                observed=label,grade=result["unaided"],status=result["status"],
                grade_sha=digest(hidden) if hidden.is_file() else None,
                failed_checks=[k for k,v in checks.items() if not v],
                reason=reason(out,obs,result),checks=checks)


def breakdown(rows):
    return dict(n=len(rows),sensor_positive=sum(r["observed"] is True for r in rows),
                unknown=sum(r["observed"] is None for r in rows),
                physical=sum(r["grade"] for r in rows),
                false_positive=sum(r["observed"] is True and not r["grade"] for r in rows),
                false_negative=sum(r["observed"] is False and r["grade"] for r in rows),
                held_open=sum(r["motion"]["held_open"] is True for r in rows),
                reason=dict(Counter(r["reason"] for r in rows)),
                checks=dict(Counter(k for r in rows for k in r["failed_checks"])))


def run():
    choice=load(REPORT/"choice.json")
    sa=load(REPORT/"audit_only/choice-analysis.json")
    check(sa["decisions"]==digest(REPORT/"choice.json"),"Decisions remain open")
    rows=[]
    for r in locked("archive")["rows"]:
        if r["role"].startswith("B_old_"):
            data=read("archive",r)
            u,s=data["outcome"].tolist()
            label=None if u<0 or (u and s<0) else bool(u and s)
            rows.append(audit(r,label))
    for r in choice["rows"]:
        rows.append(audit(r,r["task"]))
    keys=defaultdict(list)
    for x in rows:
        keys[x["role"]].append(x)
        keys[f'{x["role"]}/{x["layout"]}/{x["goal"][0]}'].append(x)
    check(len({r["slot"] for r in rows})==len(rows)==176,"Incomplete accounting")
    summary={k:breakdown(v) for k,v in sorted(keys.items())}
    receipt(REPORT/"audit_only/placement-failures.json",dict(choice=sa["decisions"],
            archive=digest(REPORT/"archive-summary.json"),summary=summary,rows=rows))
    for k,v in summary.items():
        print(k,v["n"],v["physical"],v["reason"])


if __name__=="__main__":
    run()
