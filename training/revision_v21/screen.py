"""Locked validation analysis. No access to the physically scored sink.

The old reviewer is an explicitly labeled control on the free development
envelope. This module cannot promote a policy into the live revision loop.
"""
from collections import Counter
import numpy as np
import cv2
from training.revision_v2.contracts import digest, check, load, verify, ROOT
from training.revision_v2.policy import pack
from training.revision_v2.qualify import contact
from training.revision_v2.visual_judge import restore, pair
from training.revision_v2.sensors import pickup_frame
from training.revision_v2.replay import camera
from training.revision_v2.matching import compatible
from .contracts import OUT, REPORT, HERE, PLAN, once
from .instrument import read, packets
from .executor import LOG, guarded, LIMIT, ABORT
from .events import reduce_events, OpeningMemory
from .roles import schedule, config, ROLES
from .journal import verify_authority
from .actors import LEARNED
from .motor_worker import ARMS

RESULT=REPORT/"place-screen.json"


def check_motor(folder,m,info,cmd,crops,arm,broker=None):
    log=np.fromfile(folder/"motor.bin",dtype=LOG)
    n=0
    mem=OpeningMemory()
    stage=-1
    for p,pixel,applied in packets(folder,m,info,cmd,crops):
        row=log[n]
        raw=row["raw"]
        if p.stage!=stage:
            consecutive=0
            stage=p.stage
        elif stage==2:
            mem.step(p.q[-2,7:].sum(dtype=np.float64),p.previous[7:].sum(dtype=np.float64),
                     p.q[-1,7:].sum(dtype=np.float64))
        check(np.isfinite(raw).all() and stage==row["stage"] and raw[-1]==mem.opened_once,"Actor chronology")
        wire=bytes([ARMS.index(arm)])+pack(p,pixel)
        check(row["sha"].tobytes().hex()==digest(wire),"Sensor input mismatch")
        if broker is not None:
            replay,key=broker.predict(p,pixel,arm)
            check(key==digest(wire) and np.array_equal(raw,replay),"Replay mismatch")
        u,evt,reason,consecutive,override=guarded(p.q[-1],raw,stage,arm,consecutive)
        check(reason==row["reason"] and override==row["override"] and np.array_equal(u,row["target"]),
              "Guard mismatch")
        check(bool(reason & (LIMIT|ABORT)) != applied,"Veto not honored")
        if applied:
            check(np.array_equal(m["targets"][n],u),"Unexpected applied command")
            if "timeout" not in info["boundaries"] or evt==1:
                check((evt==1)==(n+1==info["boundaries"].get(("lift","arrival","withdrawal")[stage])),
                      "Unauthorized skill boundary")
        n+=1
    check(len(log)==n and n>0 and np.max(log["ns"])<=10**10,"Decision count or deadline")
    check(arm=="P5" or not log["override"].any(),"Assisted learner")
    return log


def trial(row,key,bundle,judge,matched_cfg):
    slot=row["slot"]
    folder=OUT/"slots"/slot
    m,info,cmd,crops=read(row,key)
    arm=row["arm"]
    check(info["actor"]==bundle and info["arm"]==arm and info["engineered_control"]==(arm=="P5"),"Actor identity")
    log=check_motor(folder,m,info,cmd,crops,arm)
    if info["status"]=="withdrawn":
        visual,dist=judge.predict(*pair(folder))
    else:
        visual,dist="u",None
    ev=reduce_events(m,info,visual)
    match=load(folder/"match.json")
    ref=OUT/"matched"/row["match"]
    verify(ref,load(ref/"seal.json"))
    check(match["reference"]==digest(ref/"seal.json"),"Reset lineage")
    def views(d,prefix):
        return [camera(d/(prefix+k+".png")) for k in ("workspace","wrist")]
    fresh=views(folder,"fresh-")
    common=views(ref,"")
    from training.revision_v2.replay import unpack
    result=compatible(fresh,common,m["q"][0],unpack(ref/"joints.npz")["q"],matched_cfg)
    check(result=={k:match[k] for k in result},"Incompatible comparison")
    expected=common if result["eligible"] else fresh
    check(all(np.array_equal(a,b) for a,b in zip(views(folder,"start-"),expected)), "Substituted reset")
    out={k:row[k] for k in ("slot","draw","match","layout","arm","goal","group")}
    out.update({k:getattr(ev,k).value for k in "LCADOHWSY"})
    return dict(out,seal=digest(folder/"seal.json"),status=info["status"],matched=match["eligible"],
                raw_visual=visual,distance=dist,reasons=ev.pack(),contact_mm=contact(m,cmd["local"]),
                overrides=int(log["override"].sum()),decisions=len(log),
                arm_clamps=int(np.count_nonzero(log["reason"]&1)),jaw_clamps=int(np.count_nonzero(log["reason"]&2)),
                premature_carry_open=int(((m["stage"]==1)&(m["targets"][:,7:].sum(1)>=.045)).sum()),
                latency_ms=np.quantile(log["ns"]/1e6,[.5,.95,.99]).tolist())


def counts(rows):
    def yes(k):
        return sum(x[k] is True for x in rows)
    opened=[x for x in rows if x["O"] is True]
    failed=sum(x["W"] is False for x in opened)
    return dict(n=len(rows),**{k:yes(k) for k in "LCADOHWSY"},
                failure_after_open=failed, unknown_withdrawal=sum(x["W"] is None for x in opened),
                failure_rate=failed/len(opened) if opened else None,
                dips=sum(x["H"] is False for x in opened),
                final_reclosures=sum(x["reasons"]["W"]["reason"]=="reclosed" for x in opened),
                limit_after_open=sum(x["status"]=="abort_limit_withdrawal" for x in opened),
                visible_miss_clear=sum(x["S"] is False for x in rows),
                unknown=sum(x["Y"] is None for x in rows), raw_seats=sum(x["raw_visual"]=="s" for x in rows),
                settled=sum(x["status"]=="withdrawn" for x in rows), matched=sum(x["matched"] for x in rows),
                statuses=dict(Counter(x["status"] for x in rows)),
                by_layout={l:[sum(r["Y"] is True for r in rows if r["layout"]==l),
                              sum(r["layout"]==l for r in rows)] for l in ("IO","OI")})


def pairs(left,right):
    a={r["match"]:r for r in left}
    b={r["match"]:r for r in right}
    check(a.keys()==b.keys() and len(left)==len(right)==len(a),"Unpaired starts")
    return [(a[k],b[k]) for k in sorted(a)]


def contrast(left,right):
    both=pairs(left,right)
    def stats(paired):
        n=len(paired)
        if not n:
            return dict(n=0)
        draw_ids=sorted(set(a["group"] for a,b in paired))
        arr=np.array([[sum((a["Y"] is True)-(b["Y"] is True) for a,b in paired if a["group"]==g),
                       sum(a["group"]==g for a,b in paired)] for g in draw_ids])
        ids=np.random.default_rng(2121).integers(len(arr),size=(10000,len(arr)))
        boot=arr[ids].sum(1)
        return dict(n=n,groups=len(arr),gain=sum(a["Y"] is True and b["Y"] is not True for a,b in paired),
                    loss=sum(b["Y"] is True and a["Y"] is not True for a,b in paired),
                    lower=sum((a["Y"] is True)-(b["Y"] is not False) for a,b in paired)/n,
                    upper=sum((a["Y"] is not False)-(b["Y"] is True) for a,b in paired)/n,
                    difference=float(arr[:,0].sum()/n),draw_differences=arr.tolist(),
                    descriptive_95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist())
    return dict(all=stats(both),matched=stats([(a,b) for a,b in both if a["matched"] and b["matched"]]))


def eligibility(left,right,cfg):
    common=[(a,b) for a,b in pairs(left,right) if a["matched"] and b["matched"]]
    def check_pair(a,b):
        x,y=counts(a),counts(b)
        return dict(openings=min(x["O"],y["O"])>=cfg["minimum_confirmed_per_arm"] and x["O"]>=y["O"],
                    both=all(x["by_layout"][k][0]>0 for k in ("IO","OI")),
                    completion=x["Y"]>=y["Y"],known=x["unknown_withdrawal"]==y["unknown_withdrawal"]==0,
                    post_failure=bool(x["O"] and y["O"] and x["failure_rate"]<y["failure_rate"]),
                    transport=all(r["premature_carry_open"]==0 for r in a))
    tests=dict(sample=len(common)>=cfg["minimum_matched_per_arm"] and
               len({a["group"] for a,b in common})>=cfg["minimum_draws"])
    for key,inputs in (("matched",([a for a,b in common],[b for a,b in common])),("all",(left,right))):
        tests.update({key+"_"+k:v for k,v in check_pair(*inputs).items()})
    return dict(passed=all(tests.values()),checks=tests)


def decide(rows,cfg):
    by={arm:[r for r in rows if r["arm"]==arm] for arm in ARMS}
    check(all(len(v)==24 for v in by.values()),"Partial panel")
    totals={k:counts(v) for k,v in by.items()}
    comparisons=[("P2","P1"),("P3","P2"),("P4","P3"),("P5","P3")]+[(a,"P0") for a in ARMS[1:]]
    effects={a+"-"+b:contrast(by[a],by[b]) for a,b in comparisons}
    gates={a:eligibility(by[a],by["P0"],cfg) for a in LEARNED}
    def rank(k):
        v=totals[k]
        return (-v["Y"],-v["W"],v["failure_rate"],k)
    eligible=[a for a in LEARNED if gates[a]["passed"]]
    best=min(eligible,key=rank) if eligible else None
    return dict(totals=totals,contrasts=effects,gates=gates,candidate=best,
                disposition="independent_qualification_required" if best else "retain_without_promotion")


def main():
    cv2.setNumThreads(1)
    cfg=config()
    role=ROLES[1]
    key=digest(REPORT/(role+"-authority.json"))
    bundle=verify_authority(role,key)["bundle"]
    judge=restore()
    rows=schedule(role)
    check(all((OUT/"slots"/r["slot"]/"seal.json").exists() for r in rows),"Incomplete. Never score a partial screen")
    trials=[trial(r,key,bundle,judge,cfg["matching"]) for r in rows]
    decision=decide(trials,cfg["screen"])
    once(RESULT,dict(authority=key,source=digest(HERE/"screen.py"),plan=digest(PLAN),bundle=bundle,
                     judge=digest(ROOT/"outputs/revision-v2-20261214/review/judge.sha256.json"),
                     decision=decision,rows=trials))
    print(decision,flush=True)


if __name__=="__main__":
    main()
