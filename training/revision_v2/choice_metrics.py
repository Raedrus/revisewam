"""Selection-only summary. Scores and support are already sealed before the grade join."""
from collections import Counter
from statistics import mean
import numpy as np
from .contracts import REPORT,GOALS,check,digest,load
from .cohorts import receipt
from .choice import issued
from .calibrate import summarize


def paired(panels,method,nseeds):
    outcomes=[]
    for p in panels:
        d=p["decisions"][method]
        idx=d["index"]
        scores=d.get("values")
        if scores is not None:
            check(len(scores)==3 and idx==int(np.argmax(scores)),"Changed ensemble")
        winners=[i for i,y in enumerate(p["y"]) if y]
        outcomes.append(dict(draw=p["draw"],layout=p["layout"],index=idx,
            selected=int(p["y"][idx]),best=int(bool(winners)),winners=winners,
            utility=scores[idx] if scores is not None else None,score=scores,
            per_seed=[int(np.argmax(x)) for x in d.get("per_seed",[])]))
    counts=[sum(r["index"]==i for r in outcomes) for i in range(3)]
    n=len(outcomes)
    wins=sum(r["selected"] for r in outcomes)
    result=dict(n=n,selected=wins,coverage=n,counts=counts,
                conditional_denominator=sum(r["best"] for r in outcomes),
                avoidable=sum(r["best"]-r["selected"] for r in outcomes))
    result["by_layout"]={k:dict(n=sum(r["layout"]==k for r in outcomes),
        pass_count=sum(r["selected"] for r in outcomes if r["layout"]==k),
        counts=[sum(r["index"]==i and r["layout"]==k for r in outcomes) for i in range(3)])
        for k in ("IO","OI")}
    if outcomes[0]["score"] is not None:
        result["all_action_calibration"]=summarize(
            [x for r in outcomes for x in r["score"]],[int(y) for p in panels for y in p["y"]])
        result["selected_calibration"]=summarize([r["utility"] for r in outcomes],[r["selected"] for r in outcomes])
        result["seed_wins"]=[sum(int(p["y"][r["per_seed"][i]]) for p,r in zip(panels,outcomes))
                              for i in range(nseeds)]
        result["seed_disagreements"]=sum(len(set(r["per_seed"]))>1 for r in outcomes)
    return result


def run():
    decision=load(REPORT/"choice.json")
    audit=load(REPORT/"audit_only/choice-analysis.json")
    check(audit["decisions"]==digest(REPORT/"choice.json"),"Decision mismatch")
    reg={r["slot"]:r for r in decision["rows"]}
    valid=set(audit["matched_draws"])
    scores=[]
    for panel in audit["panels"]:
        if panel["draw"] not in valid:
            continue
        file=issued(reg[panel["slots"][0]])
        check(digest(file)==panel["decision"],"Wrong decision")
        raw=load(file)
        scores.append(dict(draw=panel["draw"],layout=panel["layout"],y=panel["y"],
                    decisions=raw["decisions"]))
    arms={}
    if scores:
        for key in scores[0]["decisions"]:
            r=paired(scores,key,3)
            ref=audit["metrics"][key]
            check(r["selected"]==ref["success"] and r["avoidable"]==ref["avoidable_misses"],
                  "Wrong selected outcome")
            arms[key]=r
            print(key,r["counts"],r["selected"],r.get("seed_wins"))
    counts=Counter(tuple(i for i,v in enumerate(p["y"]) if v) for p in scores)
    patterns=[dict(winners=[GOALS[i][0] for i in mask],n=n) for mask,n in sorted(counts.items())]
    receipt(REPORT/"audit_only/selection-scores.json",dict(methods=arms,patterns=patterns,
                 planned=len(decision["panels"]),retained=len(scores),excluded=len(decision["panels"])-len(scores),
                 source=digest(REPORT/"audit_only/choice-analysis.json")))


if __name__=="__main__":
    run()
