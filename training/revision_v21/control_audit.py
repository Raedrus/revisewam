"""Close controls description after both the primary result and diagnostic calls."""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import check,digest,load
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.fixture_seat_evaluation.terminal import score_terminal
from .contracts import HERE,REPORT,OUT,once


def flush(r):
    slot=r["slot"]
    p=OUT/"audit_only"/(slot+".json")
    check(digest(p)==r["source"],"Different settlement")
    a=load(p)
    check(a["seal"]==digest(OUT/"slots"/slot/"seal.json"),"Detached state")
    q=np.asarray(a["q"],np.float32)
    result=score_terminal(a["state"],envelope(a["boxes"]),
                          tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
    check(result["status"]==r["status"] and result["success"]==r["success"],"Score drift")
    fields=("min_bottom_clearance_mm","max_bottom_clearance_mm","bottom_height_spread_mm","status")
    return {k:result[k] for k in fields}


def main():
    keys=("controls","controls-external","control-review","review-intervention","review-context")
    files={k:digest(REPORT/(k+".json")) for k in keys}
    sensor,external,review,intervention,context=[load(REPORT/(k+".json")) for k in keys]
    check(files["controls"]==external["decision"]==review["source"] and
          files["control-review"]==intervention["source"] and
          files["review-intervention"]==context["source"],"Ablation changed")
    results={x["slot"]:x for x in external["rows"]}
    details={x["id"]:x for x in review["rows"]}
    optical={x["id"]:x["live"]["tests"] for x in context["rows"]}
    def key(r):
        return (r["group"],r["layout"],tuple(r["goal"]))
    ref={key(r):r for r in sensor["rows"] if r["arm"]=="selected"}
    check(len(ref)==16 and len(details)==len(results)==128,"Lost match")
    arms={}
    for arm in sorted({r["arm"] for r in sensor["rows"]}):
        cohort=[r for r in sensor["rows"] if r["arm"]==arm]
        check(len(cohort)==16 and {key(r) for r in cohort}==set(ref),"Missing condition")
        pairs=Counter((results[ref[key(r)]["slot"]]["success"],results[r["slot"]]["success"]) for r in cohort)
        results_arm=[results[r["slot"]] for r in cohort]
        arms[arm]=dict(n=len(cohort),parents=len({r["group"] for r in cohort}),
            seats=sum(t["success"] for t in results_arm),gains=pairs[True,False],losses=pairs[False,True],
            both=pairs[True,True],neither=pairs[False,False],
            unknown=sum(r["Y"] is None for r in cohort),opened=sum(r["O"] is True for r in cohort),
            denied=sum(r["O"] is False for r in cohort),aborts=dict(Counter(r["status"] for r in cohort)),
            unearned=[dict(slot=r["slot"],**flush(r)) for r in results_arm if r["Y"] is True and not r["success"]])
    calls={}
    for variant in ("original","clean_near_8","clean_top_8","clean_both_8","clean_both_24"):
        rows=[(results[k]["success"],v[variant]["call"]) for k,v in optical.items()]
        calls[variant]=dict(n=len(rows),positive=sum(a for a,b in rows),negative=sum(not a for a,b in rows),
             accepted=sum(b!="u" for a,b in rows),false_seats=rows.count((False,"s")),
             false_misses=rows.count((True,"m")),called_seats=sum(b=="s" for a,b in rows),
             unresolved=sum(b=="u" for a,b in rows))
    tg=[r for r in details.values() if r["arm"]=="teacher" and r["crossed"]]
    teacher=dict(reanchored=sum(r["reanchored"] for r in tg),stable=sum(r["stable"] for r in tg),
        held=sum(r["held"] for r in tg),last_gap_min_mm=min(r["min_gap_mm"] for r in tg),
        max_change_mrad=max(r["max_target_change_mrad"] for r in tg))
    once(REPORT/"controls-diagnosis.json",dict(sources=files,code=digest(HERE/"control_audit.py"),
       by_arm=arms,appearance_only=calls,teacher=teacher,
       scope="Post hoc scoring only. Context interventions use controls seen during diagnosis."))
    print(arms["time_replay"],teacher,calls["original"],calls["clean_both_8"])


if __name__=="__main__":
    main()
