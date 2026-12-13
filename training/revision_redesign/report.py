"""Read only sealed, scored pilots. No optimizer or policy selection."""
import csv,json
from collections import Counter
from statistics import fmean
import numpy as np
from training.revision_discovery.data import checked_save
from .common import ROOT,OUT,REPORT,PRIOR,COMMANDS,verify,digest,read,require,load
from .collect import checked
from .evaluate import table
from .learn import screen


def audit():
    verify(ROOT,read(OUT/"cache.json")["files"])
    verify(ROOT,read(OUT/"ablations.json"))
    verify(ROOT,read(OUT/"dev/continuation.json")["files"])
    for phase in ("A","B","checks"):
        r=OUT/phase
        verify(r,read(r/"seal.json"))
        verify(ROOT,read(r/("protocol.json" if phase=="checks" else "lock.json"))["sources"])
    prior=read(PRIOR/"shadow-lock.json")
    require(prior["exact"] and prior["starts"]==46 and digest(PRIOR/"shadow-rankings.json")==prior["rankings"],
            "Baseline parity")
    trials=set()
    banks={}
    info={}
    for stage in ("diag","train","dev"):
        r=OUT/stage
        m=checked(stage)
        verify(ROOT,read(r/"evaluated.json"))
        verify(r,read(r/"decisions.sha256.json"))
        with open(REPORT/(stage+"-attempts.csv")) as f:
            rows={x["trial"]:x for x in csv.DictReader(f)}
        ids=[j["branches"][str(c)] for j in m["scenes"] for c in j["order"]]
        require(set(ids)==set(rows) and len(rows)==m["count"] and not trials.intersection(ids),"Attempt population")
        trials.update(ids)
        info[stage]=dict(attempts=len(rows),outcomes=dict(Counter(x["status"] for x in rows.values())),
                         traced=sum(bool(x["steps"]) for x in rows.values()),
                         commands=sum(int(x["steps"] or 0) for x in rows.values()))
        if stage=="diag":
            continue
        verify(ROOT,read(r/"lock.json")["files"])
        verify(r,read(r/"blind.json"))
        review=read(r/"review.json")
        require(review["panels"]==digest(r/"blind.json") and set(review["labels"])==set(ids),"Review coverage")
        before=read(r/"readback.json")["verified_ns"]
        if stage=="dev":
            before=max(before,(OUT/"ablations.json").stat().st_mtime_ns)
        starts=[read(p)["started_ns"] for p in (r/"audit/attempts").glob("*/receipt.json")]
        require(before<min(starts) and (r/"review.json").stat().st_mtime_ns<(r/"evaluated.json").stat().st_mtime_ns,
                "Timing")
        grade={t:-1 if x["status"]=="unknown" else int(x["status"]=="seated") for t,x in rows.items()}
        known=[t for t,y in grade.items() if y>=0 and review["labels"][t]>=0]
        info[stage].update(reviewed=len(known),agree=sum(grade[t]==review["labels"][t] for t in known))
        banks[stage]=m["scenes"],rows,grade
    require((OUT/"train/review.json").stat().st_mtime_ns<(OUT/"B/lock.json").stat().st_mtime_ns
            <(OUT/"B/seal.json").stat().st_mtime_ns<(OUT/"train/evaluated.json").stat().st_mtime_ns,"Feedback timing")
    require(not set(tuple(j["reset_jitter"]) for j in banks["train"][0]).intersection(
        tuple(j["reset_jitter"]) for j in banks["dev"][0]),"Shared conditions")
    return banks,dict(phases=info,prior=prior,replay=read(REPORT/"replay.json"))


def screens():
    metrics,summary,errors,cost=[],[],[],[]
    a=load(OUT/"cache.pt")["archive"]
    for t,folder in (("A","A"),("B","checks")):
        for arm in ("hybrid","dino"):
            rec=[]
            for seed in range(3):
                root=OUT/f"{t}/seed-{seed}"
                d=(read(root/"results.json")["metrics"][arm] if t=="A" else
                   read(OUT/f"checks/seed-{seed}/{arm}/summary.json"))
                rec.append(d)
                logs=read(root/arm/"-1.json")["logs"]
                feedback=logs.pop("feedback",{})
                for k,v in (logs|feedback).items():
                    if not v:
                        continue
                    require(len(v["trace"])==120,"Update budget")
                    cost.append(dict(track=t,arm=arm,seed=seed,head=k,parameters=v["count"],updates=len(v["trace"]),
                         initial_loss=v["trace"][0][0],final_loss=v["trace"][-1][0],
                         mean_gradient_norm=fmean(u[1] for u in v["trace"])))
                for k,val in d["development"].items():
                    metrics.append(dict(track=t,arm=arm,seed=seed,head=k,grouped=d["folds"][k],development=val,
                                        drift=d["drift"].get(k),gain=d["transfer"].get(k,{}).get("gain")))
                for k,v in d["transfer"].items():
                    for i in range(6):
                        errors.append(dict(track=t,arm=arm,seed=seed,head=k,station=("left","right")[i//3],
                            offset_mm=COMMANDS[i%3],train=int((a["cell"][:144]==i).sum()),
                            dev=int((a["cell"][144:]==i).sum()),**{key:x[i] for key,x in v["within"].items()}))
            check=screen(rec)
            require(check==read(OUT/folder/"screen.json")[arm],"Qualification mismatch")
            for k,x in check.items():
                summary.append(dict(track=t,arm=arm,head=k,archive_gain=fmean(x["gain"]),archive=x["archive"],
                        grouped_gain=fmean(x["gaps"]["folds"]),development_gain=fmean(x["gaps"]["development"]),
                        max_drift=x["drift"],placement=x["placement"],eligible=x["eligible"]))
    table("fit.csv",metrics)
    table("screens.csv",summary)
    table("cells.csv",errors)
    table("budget.csv",cost)
    return summary


def choices(bank):
    jobs,rows,grade=bank
    scenes=read(OUT/"dev/decisions.json")["scenes"]
    scores={k:np.array([scenes[j["scene_id"]][k] for j in jobs]) for k in next(iter(scenes.values()))}
    scores.update({k:np.array(z) for k,z in read(OUT/"ablation-scores.json").items()})
    require(all(v.shape==(24,3) and np.isfinite(v).all() for v in scores.values()),"Score mismatch")
    action={k:v.argmax(1) for k,v in scores.items()}
    for i,c in enumerate(COMMANDS):
        action[f"fixed/{c}"]=np.full(len(jobs),i)
    ids=np.array([[j["branches"][str(c)] for c in COMMANDS] for j in jobs])
    y=np.array([[grade[t] for t in row] for row in ids])
    full=(y>=0).all(1)
    traced=np.array([all(rows[t]["steps"] for t in row) for row in ids])
    require(full.sum()==22 and traced.sum()==21,"Missingness")
    details,policies,menus=[],[],[]
    win=(y==1).sum(1)
    for i,j in enumerate(jobs):
        menus.append(dict(condition=j["reset"],layout=j["layout"],pickup=j["pickup_condition"],repeat=j["replica"],
                scene=j["scene_id"],order=" ".join(map(str,j["order"])),complete=int(full[i]),traced=int(traced[i]),
                **{str(c):rows[tid]["status"] for c,tid in zip(COMMANDS,ids[i],strict=True)}))
    take=lambda a:y[np.arange(len(jobs)),a]
    for key,act in sorted(action.items()):
        ref=action["v3/"+key[-1]] if not key.startswith("fixed") else action["v3/0"]
        outcome,prior=take(act),take(ref)
        gains=(outcome>prior)&full
        losses=(outcome<prior)&full
        n=int((outcome==1).sum())
        unknown=int((outcome<0).sum())
        policies.append(dict(policy=key,seats_22=int(outcome[full].sum()),seats_21=int(outcome[traced].sum()),
                seats_min_24=n,seats_max_24=n+unknown,missing=unknown,switches_24=int((act!=ref).sum()),
                gains_22=int(gains.sum()),losses_22=int(losses.sum()),
                **{"choose_"+str(c):int((act==i).sum()) for i,c in enumerate(COMMANDS)}))
        for i,j in enumerate(jobs):
            details.append(dict(policy=key,condition=j["reset"],repeat=j["replica"],scene=j["scene_id"],
                command=COMMANDS[act[i]],outcome=rows[ids[i,act[i]]]["status"],v3=COMMANDS[ref[i]],
                complete=int(full[i]),traced=int(traced[i]),**{f"score_{c}":scores[key][i,k] if key in scores else None
                                                      for k,c in enumerate(COMMANDS)}))
    diagnostics=[]
    for key,z in sorted(scores.items()):
        a=action[key]
        outcome=take(a)
        known=y>=0
        valid=outcome>=0
        selected=z[np.arange(len(a)),a]
        selected_ok=selected[valid]
        target=outcome[valid]
        empty=(win==0)&full
        diagnostics.append(dict(policy=key,known_branches=int(known.sum()),raw_mse=float(((z[known]-y[known])**2).mean()),
                 empty_raw_mse=float((z[empty]**2).mean()),known_chosen=int(valid.sum()),
                 chosen_mean=float(selected_ok.mean()),chosen_rate=float(target.mean()),
                 chosen_raw_mse=float(((selected_ok-target)**2).mean()),
                 false_positive=int(((z>=.5)&(y==0)).sum()),negative_count=int((y==0).sum()),
                 false_negative=int(((z<.5)&(y==1)).sum()),positive_count=int((y==1).sum()),
                 regret_count_22=int(((win>0)&full&(outcome==0)).sum()),
                 equal_condition_rate_22=fmean(outcome[(np.arange(24)//4==i)&full].mean() for i in range(6))))
    table("scores.csv",diagnostics)
    contrasts=[]
    for key,act in sorted(action.items()):
        if "/coupled" not in key:
            continue
        tr,arm,name,seed=key.split("/")
        controls=["old","baseline","sequential"+name[-1],"detached"+name[-1],"direct","direct_aux"]
        if tr=="B":
            controls+=["outcome","outcome_aux","no_archive","no_task"+name[-1],"no_pair"+name[-1]]
        refs=[f"{tr}/{arm}/{control}/{seed}" for control in controls]+["v3/"+seed]+[f"fixed/{c}" for c in COMMANDS]
        if tr=="B":
            refs.append("A/"+key[2:])
        for ref in refs:
            u,v=take(act),take(action[ref])
            dif=(u-v)[full]
            groups=[(u-v)[full&(np.arange(24)//4==i)].mean() for i in range(6)]
            contrasts.append(dict(policy=key,control=ref,switches_24=int((act!=action[ref]).sum()),
                gains_22=int((dif>0).sum()),losses_22=int((dif<0).sum()),condition_mean=fmean(groups),
                paired_sd=float(np.std(groups,ddof=1)),**{f"delta_{i}":v for i,v in enumerate(groups)}))
    table("menus.csv",menus)
    table("choices.csv",details)
    table("policies.csv",policies)
    table("paired.csv",contrasts)
    return dict(complete=int(full.sum()),traced=int(traced.sum()),zero=int((win[full]==0).sum()),
        single=int((win[full]==1).sum()),multiple=int((win[full]>1).sum()),policies=len(policies),
        conditions=len(set(j["reset"] for j in jobs)))


def main():
    banks,result=audit()
    gates=screens()
    require(not any(x["eligible"] for x in gates),"Needs independent study")
    result.update(gates=gates,menus=choices(banks["dev"]),decision="retain v3",confirmation=False)
    checked_save(REPORT/"verification.json",(json.dumps(result,indent=2,sort_keys=True)+"\n").encode())
    print(result["phases"],result["menus"])


if __name__=="__main__":
    main()
