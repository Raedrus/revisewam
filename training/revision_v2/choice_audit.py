"""Frozen grade joins and draw-paired analysis for the development menu."""
from collections import defaultdict
import numpy as np
from .contracts import OUT,REPORT,GOALS,digest,load,check
from .cohorts import receipt,locked,path
from .grade import score
from .dataset import RECORD
from .replay import unpack
from .choice import NAME,issued
from .effects import ARCHIVE


def pair_report(panels):
    check(len(panels)>0 and all(r["indices"].keys()==panels[0]["indices"].keys() for r in panels),
          "Unmatched planner arms")
    result={}
    for name in panels[0]["indices"]:
        comparisons=[]
        for p in panels:
            i=p["indices"]["core"]
            j=p["indices"][name]
            y=p["y"]
            comparisons.append((p["draw"],i!=j,int(y[i]),int(y[j]),int(max(y))))
        clustered=defaultdict(list)
        for draw,changed,a,b,_ in comparisons:
            clustered[draw].append(a-b)
        differences=[float(np.mean(clustered[k])) for k in sorted(clustered)]
        draws=np.random.default_rng(2145904).choice(differences,(10000,len(differences)))
        lo,hi=np.quantile(draws.mean(1),[.025,.975])
        result[name]=dict(n=len(comparisons),groups=len(clustered),
             success=sum(b for _,_,a,b,w in comparisons),
             gains=sum(a>b for _,_,a,b,w in comparisons),losses=sum(b>a for _,_,a,b,w in comparisons),
             equal=sum(a==b for _,_,a,b,w in comparisons),changes=sum(x[1] for x in comparisons),
             draw_gain=float(np.mean(differences)),draw_interval=[float(lo),float(hi)],
             avoidable_misses=sum(w-b for _,_,a,b,w in comparisons),
             by_draw=differences)
    return result


def reversal(rows):
    by=defaultdict(dict)
    for p in rows:
        by[p["draw"]][p["layout"]]=set(i for i,x in enumerate(p["y"]) if x)
    complete=[d for d,m in by.items() if len(m)==2]
    opposite=[d for d in complete if all(by[d].values()) and not by[d]["IO"]&by[d]["OI"]]
    return dict(matched_draws=sorted(complete),reversals=sorted(opposite),
                no_winner=sum(not any(r["y"]) for r in rows))


def audit_first(p,registry):
    plan=load(issued(registry[p["slots"][0]]))
    check(all(k in plan["decisions"] and v==plan["decisions"][k]["index"]
                   for k,v in p["indices"].items()),"Choice mismatch")
    err=[]
    for i,slot in enumerate(p["slots"]):
        folder=OUT/"slots"/slot
        info=load(folder/"outcome.json")
        check(info["decision"]==p["decision"]==digest(issued(registry[slot])) and
              info["finished"]>plan["issued"],"Uncommitted decision")
        act=np.fromfile(folder/"issued.bin",count=1,dtype=[("s","i1"),("u","<f4",9)])
        check(len(act)==1 and act["s"][0]==0,"No physical dispatch")
        for y in plan["trace"]:
            predicted=np.array(y["core"]["base"]["grasp"]["applied"][i][0])
            e=abs(predicted-act["u"][0])
            err.append((float(e[:7].max()),float(e[7:].max())))
    return np.max(err,axis=0).tolist()


def close():
    dossier=load(REPORT/"choice.json")
    data=locked(NAME)
    cfg=load(ARCHIVE)
    check(len(dossier["rows"])==cfg["selection"]["attempts"] and
          dossier["cohort"]==digest(path(NAME)),"Selection not closed")
    t=score("choice.json")
    truth={r["slot"]:r["unaided"] for r in t["rows"]}
    registry={r["slot"]:r for r in data["rows"]}
    matched=[]
    errors={}
    for p in dossier["panels"]:
        e=audit_first(p,registry)
        errors[p["decision"]]=e
        if p["matched"]:
            check(all(v<=bound for v,bound in zip(e,cfg["train"]["match_tolerance"])),"First command")
            matched.append(p|dict(visual=p["y"],y=[truth[k] for k in p["slots"]]))
    r=reversal(matched)
    complete=set(r["matched_draws"])
    aligned=[p for p in matched if p["draw"] in complete]
    result=dict(decisions=digest(REPORT/"choice.json"),physical=digest(REPORT/"audit_only/choice.json"),
       full_n=len(dossier["panels"]),planned_attempts=len(registry),matched=len(matched),
       first_errors=errors,**r,metrics=pair_report(aligned) if aligned else None,panels=matched,
       adequate=len(complete)>=6 and len(r["reversals"])>0)
    receipt(REPORT/"audit_only/choice-analysis.json",result)
    print("Comparability",r,"adequate",result["adequate"],flush=True)
    if result["metrics"]:
        print({k:v["success"] for k,v in result["metrics"].items()},flush=True)


if __name__=="__main__":
    close()
