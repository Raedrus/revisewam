"""Score pre-issued choices and hindsight substitutions in separate tables."""
import csv
import io
import json
from statistics import fmean
import torch
from training.revision_discovery.data import checked_save,inventory,reviewed
from training.revision_discovery.forecast import verify_fit
from training.revision_placement.collect import PARENT
from training.revision_placement.report import ARMS,prob,slide
from .review import labels
from .study import BASE,ROOT,REPORT,PHASES,COMMANDS,Sliding,read,require,verify, digest

FULL=ARMS+tuple("straight_"+a for a in ARMS if a!="v3")


def save(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/(name+".csv"),buf.getvalue().encode())


def read_jobs(phase):
    st=Sliding(phase)
    st.choices(st.plan())
    root=st.out
    verify(root,{"evaluated.sha256.json":read(root/"closed.json")["evaluation"]})
    verify(root,read(root/"evaluated.sha256.json"))
    return sorted(read(root/"results/rows.json"),key=lambda j:j["reset"])


def out_of_fold(seed,train):
    plan=read(BASE/"fit-plan.json")
    ids=set(plan["ids"])
    reset={tid:j["reset"] for j in train for tid in j["branches"].values()}
    result={}
    for fold in range(3):
        log=read(BASE/f"models/seed-{seed}-fold-{fold}.json")
        fit,held=set(log["fit"]),set(log["held"])
        require(log["fold"]==fold and fit|held==ids and not fit & held and not held & result.keys()
                and held=={tid for tid in ids if reset[tid]//4==fold},"Fold leakage")
        for k,tid in enumerate(log["held"]):
            result[tid]={a:log["held_logits"][a][k] for a in ARMS}
    require(set(result)==ids,"Incomplete folds")
    return result


def count(scores,y):
    winner=scores.index(max(scores))
    return dict(choice=COMMANDS[winner],hit=int(y[winner]),tied=scores.count(max(scores))>1)


def score_triplet(seed,arm,phase,j,z,y):
    weights=j["seeds"][seed]["incumbent"]["transport"]
    p=torch.tensor(z).sigmoid()
    weighted=(p*torch.tensor(weights)).tolist()
    return dict(phase=phase,seed=seed,arm=arm,reset=j["reset"],wins=sum(y),
                **count(weighted,y),raw=count(p.tolist(),y)["choice"],gap=weighted[0]-weighted[1],
                brier=fmean((v-t)**2 for v,t in zip(p.tolist(),y,strict=True)),
                **{f"p_{h}":v for h,v in zip(COMMANDS,p.tolist(),strict=True)})


def choice_rows(seed,dev,issued):
    data=[]
    for j in dev:
        y=[int(t=="seated") for t in j["status"]]
        record=issued[j["scene_id"]]
        base=record["panel"][seed]["incumbent"]
        require(base==j["seeds"][seed]["incumbent"],"Legacy mismatch")
        for arm,r in ({"v3":base}|record["corrected"][seed]).items():
            row=count(r["weighted"],y)
            require(row["choice"]==r["choices"]["weighted"],"Changed first decision")
            data.append(dict(seed=seed,arm=arm,reset=j["reset"],wins=sum(y),**row,
                             fixed_minus12=y[0],departed=row["choice"]!=base["choices"]["weighted"],
                             **{f"w_{h}":v for h,v in zip(COMMANDS,r["weighted"],strict=True)}))
    return data


def gates(metrics,supported):
    index={(m["seed"],m["arm"]):m for m in metrics}
    def retain(arm):
        return (fmean(index[s,arm]["history"]-index[s,"v3"]["history"] for s in "012")<=.005
                and all(index[s,arm]["guides"]==6 for s in "012"))
    decisions={}
    for arm in ("scorer","capacity","joint"):
        passed=[]
        for s in "012":
            m=index[s,arm]
            if arm=="joint":
                ok=all(index[s,a][k]-m[k]>=.005 for a in ("scorer","capacity","generic") for k in ("folds","dev"))
                ok=ok and all(m[k]>index[s,"removed"][k] for k in ("fold_hits","dev_hits"))
            else:
                ref=index[s,"v3"]
                ok=(all(m[k]<ref[k] for k in ("folds","dev")) and
                    all(m[k]>ref[k] for k in ("fold_hits","dev_hits")))
            if ok:
                passed.append(s)
        decisions[arm]=dict(seeds=passed,retention=retain(arm),
                            placement_only=bool(supported and len(passed)>=2 and retain(arm)))
    return decisions


def run():
    verify(BASE,read(BASE/"scores-lock.json"))
    verify(BASE,read(BASE/"fit.json"))
    scores=read(BASE/"scores.json")
    verify(ROOT,scores["inputs"])
    jobs={p:read_jobs(p) for p in PHASES}
    train,dev=jobs["train"],jobs["development"]
    visual=labels()
    require(visual==read(BASE/"fit-plan.json")["labels"],"Visual labels changed")
    require(len({tuple(j["reset_jitter"]) for group in jobs.values() for j in group})==24,"Overlapping resets")
    physical=[]
    for phase,group in jobs.items():
        for j in group:
            for c,t,ev,tr in zip(COMMANDS,j["status"],j["outcomes"],j["traces"],strict=True):
                tid=j["branches"][str(c)]
                physical.append(dict(phase=phase,reset=j["reset"],cmd=c,trial=tid,status=t,
                    visual=visual.get(tid),arrived=ev["arrived"],stop=tr.get("stop_type"),
                    released=tr.get("released"),steps=tr.get("total_commands",0),error=tr.get("max_command_abs_error",0)))
    require(len({r["trial"] for r in physical})==72,"Missing execution")
    save("executions",physical)
    issued=read(BASE/"development/sensor-decisions.json")
    verify(PARENT,{"evaluated.sha256.json":read(PARENT/"closed.json")["evaluation"]})
    verify(PARENT,read(PARENT/"evaluated.sha256.json"))
    guides=[j for j in read(PARENT/"results/rows.json") if j["layout"] in ("IO","OI")]
    inv=inventory()
    old=[inv.nests[i] for i in verify_fit()["development"]]
    yhist,_,_=reviewed(old)
    sessions=sorted({r.session for r in old})
    pre,details,metrics,checks=[],[],[],[]
    for s,panel in sorted(scores["predictions"].items()):
        pre.extend(choice_rows(s,dev,issued))
        folds=out_of_fold(s,train)
        for a in FULL:
            for phase,group in (("folds",train),("dev",dev)):
                if phase=="folds" and a not in ARMS:
                    continue
                for j in group:
                    ids=[j["branches"][str(c)] for c in COMMANDS]
                    if phase=="folds":
                        if not all(t in folds for t in ids):
                            continue
                        z=[folds[t][a] for t in ids]
                        y=[visual[t] for t in ids]
                    else:
                        if not j["observed"]:
                            continue
                        z=[panel[t]["logits"][a] for t in ids]
                        if a=="v3":
                            torch.testing.assert_close(torch.tensor(z),torch.tensor(j["observed"][s]["logits"]),
                                                       rtol=0,atol=2e-5)
                        y=[int(t=="seated") for t in j["status"]]
                    details.append(score_triplet(s,a,phase,j,z,y))
            d=[r for r in details if r["arm"]==a and r["seed"]==s and r["phase"]=="dev"]
            f=[r for r in details if r["arm"]==a and r["seed"]==s and r["phase"]=="folds"]
            err=[(prob(panel[r.trial_id]["logits"][a])-float(t))**2 for r,t in zip(old,yhist,strict=True)]
            hist=fmean(fmean(x for x,r in zip(err,old,strict=True) if r.session==k) for k in sessions)
            guide=slide(guides,panel,s,a)
            checks.extend(guide)
            metrics.append(dict(seed=s,arm=a,folds=fmean(t["brier"] for t in f) if f else None,
                fold_hits=sum(t["hit"] for t in f) if f else None,fold_n=len(f),
                dev=fmean(t["brier"] for t in d) if d else None,dev_hits=sum(t["hit"] for t in d),dev_n=len(d),
                history=hist,guides=sum(t["seat"] for t in guide)))
    save("before-pickup",pre)
    save("measured-hands",details)
    save("retention-guides",checks)
    save("metrics",metrics)
    supported=read(BASE/"development/closed.json")["gate"]["passed"] and all(t["dev_n"]==6 for t in metrics)
    summary=dict(support=supported,checks=gates(metrics,supported) if all(t["dev_n"] for t in metrics) else {},
                 disagreements=sum(r["visual"]!=int(r["status"]=="seated") for r in physical if r["visual"] is not None),
                 unknown=sum(v is None for v in visual.values()),steps=sum(t["steps"] for t in physical),
                 max_error=max(t["error"] for t in physical),
                 physical={phase:read(BASE/phase/"closed.json")["counts"] for phase in PHASES},
                 pre={a:[sum(t["hit"] for t in pre if t["arm"]==a and t["seed"]==s) for s in "012"]
                      for a in ("v3","scorer","capacity")})
    checked_save(REPORT/"results.json",(json.dumps(summary,indent=2,sort_keys=True)+"\n").encode())
    print(summary)


if __name__=="__main__":
    run()
