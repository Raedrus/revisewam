"""Sensor-only evaluation of the learned policies. No access to physical grades."""
from collections import Counter,defaultdict
import argparse
import numpy as np
from scipy.stats import spearmanr
from .contracts import OUT,REPORT,check,digest,load,publish,GOALS,SKILLS,verify
from .registry import PLAN,MANIFEST,scheduled
from .feedback import feedback
from .visual_judge import restore,pair
from .replay import audit
from .sensors import tip_pose


def contact(m,loc):
    # First measured closure as the jaws pass 38 mm, before the breakaway slide.
    i=np.flatnonzero((m["stage"]==0)&(m["q"][1:,7:].sum(1)<=.038))
    if not len(i):
        return None
    tip=tip_pose(m["q"][i[0]+1])[0]
    return float(1000*(tip[:2]-np.asarray(loc["tab_xyz"][:2]))@np.asarray(loc["tab_axis"]))


def line(r,judge,verify_motion=True):
    f=OUT/"slots"/r["slot"]
    if verify_motion:
        m,cmd,info=audit(r,False)
    else:
        from .replay import unpack
        m=unpack(f/"motion.npz")
        cmd=load(f/"command.json")
        info=load(f/"outcome.json")
    check(info["source"]=="actor" and info["assistance"]==0,"Assisted attempt")
    visual,score=judge.predict(*pair(f)) if info["status"]=="withdrawn" else ("u",None)
    events=feedback(m,info,visual)
    event=events.pack()
    p=contact(m,cmd["local"])
    if info["status"]!="withdrawn":
        event["task"]=False
    n=len(m["targets"])
    nactor=int(np.sum(m["stage"]!=3))
    log=np.fromfile(f/"policy.bin",dtype=[("sha","u1",32),("ns","<u8"),("values","<f4",152)])
    check(len(log)==nactor+int(info["status"].startswith("abort_")),"Missing policy output")
    lat=(log["ns"]*1e-6)
    return dict(**event,slot=r["slot"],role=r["role"],group=r["group"],goal=r["goal"],
            layout=r["layout"],draw=r["draw"],trial_seal=digest(f/"seal.json"),bundle=info["actor"],
            status=info["status"],contact_mm=p,actor_ticks=nactor,
            stages=[int((m["stage"]==s).sum()) for s in range(3)],
            latency_ms=np.quantile(lat,[.5,.95]).tolist(),visual=visual,distance=score)


def summarize(rows):
    n=len(rows)
    check(n>0,"No rows")
    cfg=load(PLAN)["qualification"]
    per=defaultdict(list)
    for r in rows:
        per[r["group"]].append(r)
    contacts=[]
    complete=[]
    fractions=[]
    for k,items in per.items():
        if sorted(tuple(r["goal"]) for r in items)!=sorted(GOALS):
            continue
        complete.append(k)
        valid=[r for r in items if r["contact_mm"] is not None]
        if len(valid)>=5 and len({v["goal"][0] for v in valid})>=3:
            v=float(spearmanr([r["goal"][0] for r in valid],[r["contact_mm"] for r in valid]).statistic)
            if np.isfinite(v):
                contacts.append(v)
        fractions.append(sum(r["task"] is True for r in items)/len(items))
    valid=np.array(fractions)
    interval=None
    if len(valid):
        sample=np.random.default_rng(614).choice(valid,size=(10000,len(valid)))
        interval=np.quantile(sample.mean(1),[.025,.975]).tolist()
    def count(key):
        return sum(r[key] is True for r in rows)
    lifts,arrived,wins=count("lift"),count("arrival"),count("task")
    released=count("opening")
    unreviewed=sum(r["status"]=="withdrawn" and r["visual"]=="u" for r in rows)
    aborted=sum(r["status"].startswith(("abort_","timeout_","sensor_fault")) for r in rows)
    placed=sum(r["status"]=="withdrawn" for r in rows)
    checks=dict(draws=len(complete)>=cfg["min_complete_draws"],lift=lifts/n>=cfg["min_lift_rate"],
                arrival=arrived/max(lifts,1)>=cfg["min_arrival_given_lift"],
                placements=placed>=cfg["min_placements"],seat_rate=wins/n>=cfg["min_visual_seat_rate_per_start"],
                visual_coverage=1-unreviewed/max(1,placed)>=cfg["min_complete_visual_coverage"],
                goal_effect=sum(v>=cfg["min_spearman_contact"] for v in contacts)>=cfg["min_control_effect_draws"],
                abort=aborted/n<=cfg["max_abort_rate"])
    return dict(attempts=n,draws=len(complete),lift=lifts,arrived=arrived,placed=placed,released=released,
                visual_wins=wins,unknown=unreviewed,first_attempt=wins/n,
                by_status=dict(Counter(r["status"] for r in rows)),
                by_goal={str(a):[sum(v["task"] is True for v in rows if tuple(v["goal"])==a),
                       sum(tuple(v["goal"])==a for v in rows)] for a in GOALS},
                interval=interval,contacts=contacts,checks=checks,screen=all(checks.values()))


def study(role,lo,hi,strict):
    eligible=[r for r in scheduled() if r["role"]==role and lo<=r["draw"]<hi]
    judge=restore()
    rows=[line(r,judge,verify_motion=strict) for r in eligible if (OUT/"slots"/r["slot"]/"seal.json").exists()]
    summary=summarize(rows)
    print(summary,flush=True)
    if strict:
        check(len(rows)==len(eligible),"Unclosed records")
        bundles=set(r["bundle"] for r in rows)
        check(len(bundles)==1,"One actor bundle per report")
        identity=bundles.pop()
        if role=="actor_qualify":
            check(lo==0 and hi==load(PLAN)["draws"][role],"Incomplete qualification")
            check(load(OUT/"actor_selection.json")["bundle"]==identity,"Unregistered actor")
        report=dict(registry=digest(MANIFEST),actor=identity,judge=digest(REPORT/"judge.json"),
                    role=role,lo=lo,hi=hi,metrics=summary,rows=rows)
        path=REPORT/f"{role}-{lo}-{hi}.json"
        if not path.exists():
            publish(path,report)
        else:
            check(report==load(path),"Changed readback")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=["actor_rollin_fit","actor_valid","actor_qualify"])
    p.add_argument("lo",type=int)
    p.add_argument("hi",type=int)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    check(not (args.partial and args.role=="actor_qualify"),"No peeking")
    study(args.role,args.lo,args.hi,not args.partial)
