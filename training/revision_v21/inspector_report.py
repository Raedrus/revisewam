"""Post-lock auditor. No training, dispatch or promotion authority."""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import load,digest,check
from .contracts import HERE,OUT,REPORT,once
from .journal import verify_authority
from .inspector_lock import OLD,SOURCE,SMOKE,LOCK,AUTH,FIT,DIR
from .inspector_teacher import object_measure,disjoint

NAMES=("baseline","visual","inspector")
RESULT=REPORT/"inspector-external.json"


def summarize(rows,arm):
    cases=[x for x in rows if x["graded"]]
    geometric=[x for x in cases if x["eligible"]]
    def matrix(block):
        tab=Counter(("s" if x["seat"] else "m")+x["calls"][arm] for x in block)
        return dict(n=len(block),accepted=sum(x["calls"][arm]!="u" for x in block),
            seats=tab["ss"]+tab["sm"]+tab["su"],misses=tab["ms"]+tab["mm"]+tab["mu"],
            found=tab["ss"],missed=tab["sm"],unknown_seats=tab["su"],false_seats=tab["ms"],
            correct_rejections=tab["mm"],unknown_misses=tab["mu"],
            slight=sum(x["slight"] for x in block),false_slight=sum(x["slight"] and x["calls"][arm]=="s" for x in block))
    return dict(starts=len(rows),settled=matrix(cases),eligible=matrix(geometric),
        groups=len({r["group"] for r in rows}),
        groups_with_clear_miss=len({r["group"] for r in geometric if not r["seat"]}),
        physical=sum(x["physical"] for x in rows),credited=sum(x["credit"][arm] for x in rows),
        false_credit=sum(x["credit"][arm] and not x["physical"] for x in rows),
        lost_credit=sum(not x["credit"][arm] and x["physical"] for x in rows))


def compare(rows,old,new):
    eligible=[r for r in rows if r["eligible"]]
    pos=[r for r in eligible if r["seat"]]
    neg=[r for r in eligible if not r["seat"]]
    def changes(part):
        gain=[r for r in part if r["calls"][new]=="s" and r["calls"][old]!="s"]
        loss=[r for r in part if r["calls"][new]!="s" and r["calls"][old]=="s"]
        return dict(n=len(part),gained_calls=len(gain),lost_calls=len(loss),
            gain_groups=len({x["group"] for x in gain}),loss_groups=len({x["group"] for x in loss}))
    return dict(true_seats=changes(pos),true_misses=changes(neg),
        changed=sum(r["calls"][new]!=r["calls"][old] for r in eligible))


def verified():
    p=load(LOCK)
    verify_authority("inspector-freeze",p["freeze"])
    verify_authority("inspector-plan",load(FIT)["plan"])
    check(p["freeze"]==digest(AUTH) and p["source"]==digest(SOURCE) and p["original"]==digest(OLD)
        and p["smoke"]==digest(SMOKE) and load(SMOKE)["code"]==digest(HERE/"inspector_lock.py"),"Unbound forecasts")
    seen={r["id"]:r for r in p["rows"]}
    check(len(p["rows"])==len(seen)==len(load(SOURCE)["items"])==len(load(OLD)["rows"]),"Denominator drift")
    for tok,b in zip(load(SOURCE)["items"],load(OLD)["rows"],strict=True):
        z=seen[tok["id"]]
        check(tok["seal"]==z["seal"]==b["seal"] and tok["id"]==b["id"] and
            z["baseline"]==b["calls"]["baseline"],"Inconsistent pair")
    check(load(FIT)["frozen_ns"]<p["locked_ns"]<(DIR/"primary.json").stat().st_mtime_ns,"Late prediction")
    return seen


def main():
    seen=verified()
    sen=REPORT/"contrast-sensor.json"
    ext=REPORT/"contrast-external.json"
    src=load(sen)
    verify_authority("contrast_probe",src["authority"])
    check(load(ext)["sensor"]==digest(sen) and src["proof"]==digest(DIR/"consensus.json") and
          src["reference"]==digest(SOURCE) and ext.stat().st_mtime_ns>LOCK.stat().st_mtime_ns,"Sensor or grade drift")
    ids=load(REPORT/"contrast-assignments.json")["rows"]
    disjoint([r for r in load(REPORT/"review-assignments.json")["rows"] if r["role"]=="judge_fit"],ids)
    physical={r["slot"]:r for r in load(ext)["rows"]}
    check(len(physical)==len(src["rows"])==len({r["slot"] for r in src["rows"]})==128 and
          set(physical)=={r["slot"] for r in ids},"Trial loss")
    check(set(seen)=={r["slot"] for r in src["rows"] if r["status"]=="withdrawn"},"Unpaired execution")
    rows=[]
    for s in src["rows"]:
        i=s["slot"]
        g=physical[i]
        obs=dict(slot=i,group=s["group"],regime=s["mode"]+"-"+s["layout"],graded=i in seen,
                 eligible=s["O"] is True and s["W"] is True,physical=g["success"])
        if i not in seen:
            check(not g["scored"] and not obs["eligible"],"Unscored settlement")
            rows.append(dict(**obs,credit=dict.fromkeys(NAMES,False)))
            continue
        z=seen[i]
        path=OUT/"audit_only"/(i+".json")
        check(g["source"]==digest(path) and z["seal"]==s["seal"]==load(path)["seal"],"Detached settlement")
        obj=object_measure(load(path))
        check(obj["seat"]==g["object_only"] and obj["physical"]==g["success"],"Changed score")
        calls={k:z[k]["call"] for k in NAMES}
        prefix=all(s[k] is True for k in "LCAOW")
        check((s["Y"] is True)==(prefix and s["S"] is True),"Wrong credit rule")
        rows.append(dict(**obs,seat=obj["seat"],slight=obj["slight"] and obj["clear"],
             clearance=obj["mm"],predicted=z["inspector"].get("predicted_mm"),
             calls=calls,credit={k:prefix and v=="s" for k,v in calls.items()}))
    use=[r for r in rows if r["eligible"] and r.get("predicted") is not None]
    mae=np.mean([np.abs(np.subtract(r["clearance"],r["predicted"])) for r in use],axis=0).tolist() if use else None
    summary={a:summarize(rows,a) for a in NAMES}
    by={k:{a:summarize([r for r in rows if r["regime"]==k],a) for a in NAMES}
        for k in sorted({r["regime"] for r in rows})}
    paired={k:compare(rows,k,"inspector") for k in NAMES[:-1]}
    once(RESULT,dict(lock=digest(LOCK),external=digest(ext),sensor=digest(sen),source=digest(HERE/"inspector_report.py"),
        summary=summary,by_regime=by,paired=paired,rows=rows,clearance_mae_mm=mae,clearance_known=len(use),
        note="Shadow only. Risk estimates unsupported without eligible hard negatives. Parents are the units."))
    print(summary,paired)


if __name__=="__main__":
    main()
