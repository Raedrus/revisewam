"""Development-only gates. No acceptance writes to the live registry."""
from collections import defaultdict
from statistics import fmean
import math
import numpy as np
from scipy.special import expit
from .data import OUT, REPORT, checked_save, json, read, require, table, verify
from .models import ARMS,CANDIDATES
from .forecast import verify_fit
from training.revision_study.registry import SEEDS


def block_loss(ids,logits,records):
    require(len(ids)==len(set(ids))==len(logits)>0,"Missing or duplicate predictions")
    groups=defaultdict(list)
    for tid,z in zip(ids,logits,strict=True):
        require(math.isfinite(z),"Invalid logit")
        groups[records[tid]["session"]].append((expit(z)-records[tid]["y"])**2)
    return fmean(fmean(v) for v in groups.values())


def better(values,baselines,margin=.005):
    a=np.asarray(values)
    b=np.asarray(baselines)
    require(a.shape==(3,) and b.ndim==2 and b.shape[1]==3 and len(b)>0
            and np.isfinite(a).all() and np.isfinite(b).all(),"Need complete seed panels")
    return bool(all(fmean(ref)-fmean(a)>=margin and sum(a<ref)>=2 for ref in b))


def choose(losses,drift,transfer):
    decisions={}
    for arm in CANDIDATES:
        rivals=("keep","old","old_plus","generic_"+arm[-1])
        placement={split:better(scores[arm],[scores[x] for x in rivals]) for split,scores in losses.items()}
        require(set(placement)=={"folds","development"},"Missing separate development")
        stable=max(drift[arm])<.25
        scores=transfer[arm]
        require(len(scores)==3 and all(np.isfinite(list(x.values())).all() for x in scores),"Incomplete transfer")
        test=[x["forecast"] for x in scores]
        checks={k:bool(fmean(x[k] for x in scores)>1e-8 and fmean(test)<=.95*fmean(x[k] for x in scores)
                       and sum(x["forecast"]<x[k] for x in scores)>=2) for k in ("mean","command_goal","sensor")}
        decisions[arm]=dict(placement=placement,stable=stable,transfer=checks,
                           qualified=stable and all(placement.values()) and all(checks.values()))
    valid=[k for k,v in decisions.items() if v["qualified"]]
    shortlist=sorted(valid,key=lambda k:(int(k[-1]),k.startswith("joint"),fmean(losses["development"][k]),k))
    old=[k for k in ("old","old_plus") if all(better(z[k],[z["keep"]]) for z in losses.values())]
    return dict(checks=decisions,shortlist=shortlist,old_state=old)


def recommend(screen,*,coverage,avoidable,forecast_supported,confirmed=None,retention_cap=0.,
              tolerance=0.,penalty=1.,cost_weight=0.):
    """Keep cheap options first. Missing tests never become automatic passes."""
    allowed=["keep"]
    if screen["old_state"]:
        allowed+=["scorer"]
    if forecast_supported:
        allowed+=["forecast"]
    if screen["shortlist"]:
        allowed+=["new_target"]
    reason=("coverage_incident" if not avoidable else "insufficient_physical_contrast" if not coverage
            else "comparison_required" if len(allowed)>1 else "unresolved")
    if not coverage or not avoidable or not confirmed:
        return dict(action="keep",reason=reason,eligible=allowed)
    require(min(retention_cap,tolerance,penalty,cost_weight)>=0,"Invalid cost settings")
    require("keep" in confirmed,"Missing incumbent")
    def risk(v):
        require(all(math.isfinite(v[x]) and v[x]>=0 for x in ("loss","old_loss","cost"))
                and max(v["loss"],v["old_loss"])<=1,"Invalid comparison")
        excess=max(0,v["old_loss"]-confirmed["keep"]["old_loss"]-tolerance)
        return v["loss"]+penalty*excess+cost_weight*v["cost"]
    best,score="keep",risk(confirmed["keep"])
    for arm in allowed[1:]:
        if arm not in confirmed:
            continue
        row=confirmed[arm]
        if (not row.get("fresh_paired_gain") or not row.get("beats_direct")
            or row["old_loss"]>confirmed["keep"]["old_loss"]+retention_cap):
            continue
        if arm=="new_target" and not (row.get("removal_hurts") and row.get("beats_old_repairs")
                                      and row.get("target")==screen["shortlist"][0]):
            continue
        value=risk(row)
        if value<score-1e-9:
            best,score=arm,value
    return dict(action=best,reason="comparison",risk=score,eligible=allowed)


def summarize():
    from .data import PILOT, ROOT
    protocol=verify_fit()
    verify(OUT,read(OUT/"transfer.json"))
    info=read(PILOT/"inventory.json")["records"]["nests"]
    records={i:dict(session=t["session"],y=int(read(ROOT/"outputs"/t["source"]/"trials"/i/"labels.json")["visual_seat"]=="seated"))
             for i,t in info.items()}
    losses={split:defaultdict(list) for split in ("folds","development")}
    transfer=defaultdict(list)
    drift=defaultdict(list)
    ledger,forecasts=[],[]
    oof={}
    for s in SEEDS:
        root=OUT/f"seed-{s}"
        for split,folders in (("folds",[f"fold-{i}" for i in range(4)]),("development",["refit"])):
            parts=[read(root/k/"predictions.json") for k in folders]
            ids=[v for part in parts for v in part["held"]]
            require(sorted(ids)==sorted(protocol["train" if split=="folds" else split]),"Held inventory")
            for k,p in zip(folders,parts,strict=True):
                require(p["seed"]==s and p["fold"]==k and set(p["train"])==set(protocol["train"])-set(p["held"])
                    and not {records[i]["session"] for i in p["train"]}&{records[i]["session"] for i in p["held"]},
                    "Fold mismatch")
            for arm in ("keep","old",*ARMS):
                logits=[v for p in parts for v in p["logits"][arm]]
                if split=="folds":
                    oof[s,arm]=dict(zip(ids,logits,strict=True))
                brier=block_loss(ids,logits,records)
                losses[split][arm].append(brier)
                instability=max((p["drift"].get(arm,0.) for p in parts))
                drift[arm].append(instability)
                ledger.append(dict(split=split,arm=arm,seed=s,n=len(ids),sessions=len({records[i]["session"] for i in ids}),
                                    brier=brier,max_drift=instability))
        scores=read(OUT/f"transfer/seed-{s}.json")["results"]
        for arm,r in scores.items():
            transfer[arm].append(r["mse"])
            for cmd,metric in [("all",r["mse"]),*r["within"].items()]:
                forecasts.append(dict(seed=s,arm=arm,command=cmd,**metric,
                    term_mse=r["effect"]["term_mse"] if cmd=="all" else "",
                    removed_mse=r["effect"]["removed_mse"] if cmd=="all" else ""))
    table("placement.csv",ledger)
    table("transfer.csv",forecasts)
    result=choose(losses,drift,transfer)
    result["means"]={k:{a:fmean(v) for a,v in x.items()} for k,x in losses.items()}
    result["mse"]={a:{k:fmean(x[k] for x in v) for k in v[0]} for a,v in transfer.items()}
    checked_save(REPORT/"screen.json",(json.dumps(result,indent=2,sort_keys=True)+"\n").encode())
    return result,oof


if __name__=="__main__":
    print(json.dumps(summarize()[0],indent=2))
