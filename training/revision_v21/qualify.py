"""Close sensor-only decisions. The scoring sink is a separate executable."""
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import random
import sys
import numpy as np
import cv2
from training.revision_v2.contracts import SKILLS,load,digest,check,verify,ROOT
from training.revision_v2.qualify import summarize,contact
from training.revision_v2.skill_controls import summarize as control_totals
from training.revision_v2.replay import unpack,camera
from training.revision_v2.visual_judge import restore,pair
from training.revision_v2.handoff import arrival
from training.revision_v2.sensors import tip_pose,Q_MIN,Q_MAX
from .events import reduce_events
from .contracts import OUT,REPORT,HERE,once
from .journal import verify_authority,consumed
from .instrument import read,packets
from .executor import LOG,isolated
from .screen import check_motor
from .qualification_collect import BASE,ROLES,LEDGER,Masked
from .review_fit import metrics
from .review_isolation import isolated as isolated_review, PROOF
from .review_labels import inputs,make_panels,annotate

LIVE=OUT/"live_review"
PRED=REPORT/"live-review-locked.json"


def probe(path,evidence,arm,broker,donor):
    m,info,cmd,crops=evidence
    original=np.fromfile(path/"motor.bin",dtype=LOG)
    effects={}
    for stage in range(3):
        masked=Masked(broker,donor,stage)
        d=[]
        for i,(p,px,applied) in enumerate(packets(path,m,info,cmd,crops)):
            if p.stage>stage:
                break
            changed,_=masked.predict(p,px,arm)
            if p.stage==stage:
                d.append(float(np.max(np.abs(changed[:8]-original["raw"][i,:8]))))
        check(d,"Unobserved skill")
        effects[SKILLS[stage]]=dict(n=len(d),max=max(d),mean=sum(d)/len(d))
    return effects


def line(r,auth,ctx,judge,replay=None):
    f=OUT/"slots"/r["slot"]
    check(consumed(f,r,auth),"Missing assignment")
    name=r["arm"]
    m=unpack(f/"motion.npz")
    info=load(f/"outcome.json")
    cmd=load(f/"command.json")
    status=info["status"]
    check(cmd["goal"]==r["goal"],"Changed public goal")
    issued=np.fromfile(f/"issued.bin",dtype=[("s","i1"),("u","<f4",9)])
    check(np.array_equal(m["stage"],issued["s"]) and np.array_equal(m["targets"],issued["u"]),"Command mismatch")
    if "arrival" in info["boundaries"]:
        q=m["q"][info["boundaries"]["arrival"]]
        check(info["arrived"]==arrival(camera(f/"arrival-wrist.png"),q),"Sensor mismatch")
    act=info["source"]=="actor"
    check(act==(name not in ("teacher","time_replay")) and not info.get("assistance",0),"Assistance")
    detail={}
    if name=="selected":
        ev=read(r,auth)
        check(info["actor"]==ctx["bundle"] and info["arm"]==ctx["candidate"] and
              not info["engineered_control"],"Unassigned policy")
        log=check_motor(f,*ev,ctx["candidate"],broker=replay)
        detail=dict(max_ns=int(log["ns"].max()),decisions=len(log),
                    overrides=int(log["override"].sum()),latency_ms=np.quantile(log["ns"]/1e6,[.5,.95,.99]).tolist())
    visual=judge.predict(*pair(f))[0] if status=="withdrawn" else "u"
    event=reduce_events(m,info,visual)
    u=m["targets"]
    withdrawal=info["boundaries"].get("withdrawal")
    out={k:r[k] for k in ("slot","layout","goal","draw","group","arm")}
    out.update({k:getattr(event,k).value for k in "LCADOHWSY"})
    return dict(**out,**detail,source=info["source"],status=status,visual=visual,seal=digest(f/"seal.json"),
          opening=event.O.value,arrival=event.A.value,lift=event.L.value,task=event.Y.value,record=dict(event.pack(),dips=list(event.dips)),
          withdrawal_mm=None if withdrawal is None else float(tip_pose(m["q"][withdrawal])[0][2]*1e3),
          unsafe=int(((u[:,:7]<Q_MIN-1e-6)|(u[:,:7]>Q_MAX+1e-6)).any(1).sum()),
          early=int(((m["stage"]==1)&(u[:,7:].sum(1)>=.045)).sum()),
          contact_mm=contact(m,cmd["local"]) if "tab_xyz" in cmd["local"] else None)


def gates(rows,responses):
    check(len(rows)==42 and len({r["slot"] for r in rows})==42,"Single complete panel only")
    old=summarize(rows)
    cfg=load(BASE)["individual"]
    n=old["arrived"]
    known=sum(r["O"] is True and r["Y"] is not None for r in rows)
    withdrew=sum(r["status"]=="withdrawn" and r["withdrawal_mm"]>=90 for r in rows)
    tests=dict(registered_screen=old["screen"],arrival=n>=cfg["min_handoffs"],
        withdrawal=withdrew>=n*cfg["min_withdrawal_rate_given_arrival"],
        release=old["released"]>=cfg["min_opening_events"],
        precision=known>0 and old["visual_wins"]>=known*cfg["min_release_precision_known"],
        carry=sum(r["early"] for r in rows)<=cfg["max_early_opening_during_transport"],
        limits=sum(r["unsafe"] for r in rows)<=cfg["max_unsafe_accepted_commands"],
        no_override=not any(r["overrides"] for r in rows),
        latency=max(r["max_ns"] for r in rows)<=cfg["max_inference_ns"])
    for side in ("IO","OI"):
        group=[r for r in rows if r["layout"]==side]
        tests[side+"_floor"]=sum(r["A"] is True for r in group)>=cfg["min_prepared_arrivals_per_layout"]
        tests[side+"_execution"]=any(r["Y"] is True for r in group)
        for k in SKILLS:
            tests[side+"_"+k]=side in responses and responses[side]["effects"][k]["max"]>cfg["min_closed_loop_command_response"]
    return dict(summary=old,individual=tests,known_after_open=known,withdrawal_height_ok=withdrew,
                events={k:sum(r[k] is True for r in rows) for k in "LCADOHWSY"},passed=all(tests.values()))


def nominal(rows,auth,ctx,judge):
    result=[]
    responses={}
    with TemporaryDirectory(prefix="rw21-isolated-") as tmp:
        broker=isolated(Path(tmp),ctx["bundle"])
        try:
            for r in rows:
                row=line(r,auth,ctx,judge,broker)
                result.append(row)
                if row["status"]=="withdrawn" and row["layout"] not in responses:
                    effects=probe(OUT/"slots"/r["slot"],read(r,auth),ctx["candidate"],broker,load(LEDGER)["donors"]["fixed"])
                    responses[r["layout"]]=dict(slot=r["slot"],effects=effects)
        finally:
            broker.close()
    return dict(rows=result,responses=responses,**gates(result,responses))


def read_live(item):
    return inputs(item,OUT/"slots"/item["id"])


def live_panel(rows,auth):
    check(len(rows)==96 and not (LIVE/"primary.json").exists(),"Wrong live role")
    items=[dict(id=r["slot"],seal=r["seal"]) for r in rows if r["status"]=="withdrawn"]
    random.Random(37115).shuffle(items)
    calls=[]
    with isolated_review() as judge:
        for item in items:
            call,prob=judge(read_live(item))
            calls.append(dict(**item,call=call,prob=prob))
    # All rows still carry their legacy sensor calls. Preserve them under
    # an explicit key and reapply the single reducer to the locked new calls.
    labels={c["id"]:c["call"] for c in calls}
    for r in rows:
        r["incumbent"]={k:r[k] for k in ("visual","S","Y","task","record")}
        path=OUT/"slots"/r["slot"]
        visual=labels.get(r["slot"],"u")
        e=reduce_events(unpack(path/"motion.npz"),load(path/"outcome.json"),visual)
        check(all(getattr(e,k).value==r[k] for k in "LCADOHW"),"Review changed execution")
        r.update(visual=visual,S=e.S.value,Y=e.Y.value,task=e.Y.value,record=dict(e.pack(),dips=list(e.dips)))
    once(PRED,dict(authority=auth,calibration=digest(REPORT/"review-calibration.json"),
                  isolation=digest(PROOF),predictions=calls,rows=rows))
    make_panels(items,LIVE,read_live)
    print("Sealed live reviewer",len(items),"blind decisions")


def live_grade(votes):
    d=load(PRED)
    role=ROLES[2]
    verify_authority(role,d["authority"])
    check(d["calibration"]==digest(REPORT/"review-calibration.json") and d["isolation"]==digest(PROOF),
          "Threshold or model change")
    items=[dict(id=v["id"],seal=v["seal"]) for v in d["predictions"]]
    annotate(items,LIVE,votes,read_live)
    annotations=load(LIVE/"consensus.json")["rows"]
    calls={v["id"]:v["call"] for v in d["predictions"]}
    refs={v["id"]:v["consensus"] for v in annotations}
    cfg=load(ROOT/"plans/revision-v21-review.json")["challenge"]
    fam={}
    for layout in ("IO","OI"):
        cohort=[r for r in d["rows"] if r["layout"]==layout]
        eligible=[r for r in cohort if r["W"] is True and r["O"] is True]
        names=[v["slot"] for v in eligible]
        m=metrics([calls[k] for k in names],[refs[k] for k in names],cfg) if names else dict(passed=False)
        groups=len({r["group"] for r in eligible})
        settled=[r for r in cohort if r["slot"] in refs]
        accepted=sum(calls[r["slot"]]!="u" for r in settled)
        fam[layout]=dict(starts=len(cohort),settled=len(settled),accepted=accepted,
             accepted_eligible=sum(calls[k]!="u" for k in names),
             reference_positive=sum(refs[k]=="s" for k in names),
             reference_negative=sum(refs[k]=="m" for k in names),
             predicted_seats=sum(r["Y"] is True for r in cohort),
             unknown_eligible=sum(r["Y"] is None for r in eligible),
             eligible=len(names),eligible_groups=groups,quality=m,
             passed=m["passed"] and groups>=cfg["minimum_parents"])
    once(REPORT/(role+".json"),dict(authority=d["authority"],source=digest(PRED),
         reference=digest(LIVE/"consensus.json"),families=fam,passed=all(v["passed"] for v in fam.values())))


def close(role):
    cv2.setNumThreads(1)
    check(role in ROLES,"No confirmation")
    auth=digest(REPORT/(role+"-authority.json"))
    ctx=verify_authority(role,auth)
    rows=[r for r in load(LEDGER)["rows"] if r["role"]==role]
    check(ctx["n"]==len(rows) and all((OUT/"slots"/r["slot"]/"seal.json").exists() for r in rows),
          "No partially scored panel")
    judge=restore()
    if role==ROLES[0]:
        result=nominal(rows,auth,ctx,judge)
    else:
        trials=[line(r,auth,ctx,judge) for r in rows]
        if role==ROLES[2]:
            return live_panel(trials,auth)
        scores=control_totals(trials)
        chosen=[r for r in trials if r["arm"]=="selected"]
        passed=all(any(r["Y"] is True and r["layout"]==k for r in chosen) for k in ("IO","OI"))
        result=dict(rows=trials,scores=scores,passed=passed,
                    scope="Descriptive controls. No selection or retraining, no claim on tied effects.")
    once(REPORT/(role+".json"),dict(authority=auth,code=digest(HERE/"qualify.py"),**result))
    print({k:v for k,v in result.items() if k not in ("rows","responses")})


if __name__=="__main__":
    if sys.argv[1]=="annotate":
        live_grade(sys.argv[2])
    else:
        close(sys.argv[1])
