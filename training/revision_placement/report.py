"""Join locked scores with physical verdicts, retaining each reset and each seed."""
from collections import Counter
import csv
import io
import json
import math
from statistics import fmean

import torch
from training.revision_discovery.data import checked_save, inventory, reviewed
from training.revision_discovery.forecast import verify_fit
from training.revision_study.contracts import COMMANDS
from .collect import OUT, ROOT, REPORT, PARENT, HOLDS, read, require, digest, verify, load
from .fit import configure, data_for_fit, frozen, load_panel, review_labels

ARMS = ("v3", "scorer", "capacity", "joint", "generic", "constant", "removed")


def table(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/name, stream.getvalue().encode())


def prob(x):
    return 1 / (1 + math.exp(-x))


def pair(y, scores):
    if sum(y) != 1:
        return "none" if not sum(y) else "both"
    if scores[0] == scores[1]:
        return "tie"
    return "hit" if y[int(scores[1] > scores[0])] else "miss"


def held_out(seed, train):
    sessions = {r["trial"]:r["session"] for r in train}
    result = {}
    for k in range(3):
        log = read(OUT/f"models/seed-{seed}-fold-{k}.json")
        ids = log["held"]
        require(log["seed"]==int(seed) and log["fold"]==k and not result.keys() & set(ids)
                and not {sessions[i] for i in ids} & {sessions[i] for i in log["fit"]}
                and len({sessions[i] for i in ids})==2, "Fold drift")
        for i,tid in enumerate(ids):
            result[tid] = {a:log["held_logits"][a][i] for a in ARMS}
    require(set(result)==set(read(OUT/"fit-plan.json")["practice"]), "Incomplete folds")
    return result


def prepared(rows, logits, labels, arm, seed, source, comparisons):
    groups = {}
    for r in rows:
        tid = r["trial"]
        if tid in logits:
            val = logits[tid]
            require(val["removed"]==val["scorer"], "Removal drift")
            groups.setdefault((r["fixture"],r["reset"]),{})[r["hold"]] = labels[tid],val[arm]
    losses = []
    for (fixture,b), items in sorted(groups.items()):
        require(set(items)==set(HOLDS), "Incomplete preparation block")
        y,z = zip(*(items[h] for h in HOLDS),strict=True)
        p = list(map(prob,z))
        best = z.index(max(z))
        loss = [(a-b)**2 for a,b in zip(p,y,strict=True)]
        losses.extend(loss)
        comparisons.append(dict(source=source,seed=seed,arm=arm,fixture=fixture,reset=b,
            target=pair(y[:2],z[:2]),familiar=pair(y[2:],z[2:]),gap=z[0]-z[1],
            choice=HOLDS[best],seat=y[best],brier=fmean(loss),target_brier=fmean(loss[:2]),
            **{f"p_{h}":a for h,a in zip(HOLDS,p,strict=True)}))
    return fmean(losses)


def slide(jobs, scores, seed, arm):
    rows = []
    for j in jobs:
        obs = j["observed"][seed]
        vals = [scores[j["branches"][str(h)]] for h in COMMANDS]
        z = torch.tensor([r["logits"][arm] for r in vals])
        p = z.sigmoid()
        weighted = p*torch.tensor(obs["transport"])
        best = int(weighted.argmax())
        if arm=="v3":
            torch.testing.assert_close(z,torch.tensor(obs["logits"]),atol=2e-5,rtol=0)
            torch.testing.assert_close(torch.tensor([r["code"] for r in vals]),torch.tensor(obs["code"]),
                                       atol=1e-5,rtol=0)
            require(COMMANDS[best]==obs["choices"]["weighted"],"Different v3 choice")
        y = [int(t=="seated") for t in j["status"]]
        rows.append(dict(seed=seed,arm=arm,layout=j["layout"],reset=j["reset"],scene=j["scene_id"],
            available=sum(y),raw=COMMANDS[int(p.argmax())],weighted=COMMANDS[best],seat=y[best],
            margin=float(weighted[0]-weighted[1]),brier=float((p-torch.tensor(y)).square().mean()),
            **{f"p_{h}":float(val) for h,val in zip(COMMANDS,p,strict=True)}))
    return rows


def coverage(jobs, train):
    """Post hoc descriptive distances. No geometry enters the fit or decisions."""
    w,f,n,_,_,new=data_for_fit()
    index={r["trial"]:r for r in train}
    rows=[]
    for seed,e in load_panel().items():
        c,_,_ = frozen(e.teacher,w,f,n)
        for j in jobs:
            if j["layout"]!="near":
                continue
            for k,h in enumerate(COMMANDS[:2]):
                ev=j["outcomes"][k]
                hand=torch.tensor(j["observed"][str(seed)]["code"][k])
                dist=(c.double()-hand.double()).norm(dim=1)
                ids=[i for i,(job,cmd,*_) in enumerate(new,224) if job["fixture"]=="B" and cmd==HOLDS[k]]
                nearest=min(ids,key=lambda i:float(dist[i]))
                sample=index[new[nearest-224][2]]
                rows.append(dict(seed=seed,reset=j["reset"],command=h,offset=ev["held_offset"],
                    depth=ev["depth_mm"],old=float(dist[:224].min()),new=float(dist[224:].min()),
                    matched_B=float(dist[nearest]),neighbor=sample["trial"],matched_offset=sample["offset"],
                    matched_depth=sample["depth"]))
        e.assert_frozen()
    return rows


def run():
    configure("cpu")
    load("development")
    verify(OUT,read(OUT/"score-lock.json"))
    scores=read(OUT/"scores.json")
    verify(ROOT,scores["inputs"])
    require(scores["fit"]==digest(OUT/"fit.json"),"Wrong model")
    verify(PARENT,{"evaluated.sha256.json":read(PARENT/"closed.json")["evaluation"]})
    verify(PARENT,read(PARENT/"evaluated.sha256.json"))
    jobs=sorted(read(PARENT/"results/rows.json"),key=lambda j:(j["reset"],j["layout"]))
    grades={}
    for phase in ("qualify","train","development"):
        verify(OUT/phase,read(OUT/phase/"closed.json"))
        grades[phase]=read(OUT/phase/"grade.json")["records"]
    train,dev=grades["train"],grades["development"]
    labels=review_labels()
    require(labels==read(OUT/"fit-plan.json")["labels"],"Training label drift")
    physical={r["trial"]:int(r["status"]=="seated") for group in grades.values() for r in group}
    require(len(physical)==96 and len(labels)==48,"Missing attempts")
    table("executions.csv",[dict(phase=phase,**r,visual=labels.get(r["trial"])) for phase,g in grades.items() for r in g])
    inv=inventory()
    hist=[inv.nests[k] for k in verify_fit()["development"]]
    y,_,_=reviewed(hist)
    sessions=sorted({r.session for r in hist})
    require(len(hist)==96 and all(r.split=="development" for r in hist),"Historical cohort")
    results,comparisons,transfers=[],[],[]
    for seed,panel in sorted(scores["forecasts"].items()):
        require(Counter(r["source"] for r in panel.values())==dict(sliding=36,development=24,historical=96),
                "Score counts")
        test={tid:r["logits"] for tid,r in panel.items() if r["source"]=="development"}
        folds=held_out(seed,train)
        for arm in ARMS:
            cv=prepared(train,folds,labels,arm,seed,"folds",comparisons)
            fresh=prepared(dev,test,physical,arm,seed,"dev",comparisons)
            group=comparisons[-6:]
            target=[r for r in group if r["fixture"]=="B"]
            require([r["reset"] for r in target]==[0,1,2],"B reset order")
            err=[(prob(panel[r.trial_id]["logits"][arm])-float(t))**2 for r,t in zip(hist,y,strict=True)]
            old=fmean(fmean(z for z,r in zip(err,hist,strict=True) if r.session==s) for s in sessions)
            transfer=slide(jobs,panel,seed,arm)
            transfers.extend(transfer)
            results.append(dict(seed=seed,arm=arm,folds=cv,dev=fresh,historical=old,
                B_target=fmean(t["target_brier"] for t in target),B_hits=sum(t["target"]=="hit" for t in target),
                B_last=target[-1]["target"],all_choices=sum(t["seat"] for t in group),
                slide=sum(t["seat"] for t in transfer),guide=sum(t["seat"] for t in transfer if t["layout"] in ("IO","OI")),
                near=sum(t["seat"] for t in transfer if t["layout"]=="near")))
    table("prepared.csv",comparisons)
    table("sliding.csv",transfers)
    table("metrics.csv",results)
    table("coverage.csv",coverage(jobs,train))
    means={arm:{k:fmean(t[k] for t in results if t["arm"]==arm)
                for k in ("folds","dev","historical","B_target")} for arm in ARMS}
    summary=dict(means=means,visual_disagreements=sum(v!=physical[i] for i,v in labels.items() if v is not None),
                 unknown=sum(v is None for v in labels.values()),historical_sessions=len(sessions))
    checked_save(REPORT/"results.json",(json.dumps(summary,indent=2,sort_keys=True)+"\n").encode())
    print(summary)


if __name__=="__main__":
    run()
