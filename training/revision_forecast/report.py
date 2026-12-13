"""First choices from locked observations. Hindsight is always reported separately."""
import csv
import json
import sys
from statistics import fmean
from itertools import combinations
import torch
from training.revision_discovery.data import checked_save
from training.revision_study.decide import rank
from training.revision_sliding.sensors import load
from .study import OUT,BASE,REPORT,COMMANDS,Forecast,read,verify,digest,require
from .archive import save
from .predict import models,predict_folders

SEEDS=("0","1","2")


def difference_error(actual,pred):
    return fmean(((pred[i]-pred[j])-(actual[i]-actual[j]))**2 for i,j in combinations(range(3),2))


def cohort(old):
    root=BASE/"development" if old else OUT
    verify(root,{"evaluated.sha256.json":read(root/"closed.json")["evaluation"]})
    verify(root,read(root/"evaluated.sha256.json"))
    jobs=sorted(read(root/"results/rows.json"),key=lambda j:(j["reset"],j["layout"],j["pickup_condition"]))
    if old:
        issued=predict_folders([(j["scene_id"],root/"starts"/j["scene_id"]) for j in jobs])
    else:
        st=Forecast()
        st.choices(st.plan())
        issued=read(root/"issued.json")
        require(read(root/"replayed.json")["hash"]==digest(root/"issued.json"),"Replay seal")
    require(len(jobs)==len(issued)==(6 if old else 15),"Wrong scene count")
    return root,jobs,issued


@torch.no_grad()
def evaluate(old):
    root,jobs,issued=cohort(old)
    bundle=models()
    rows,actions,events=[],[],[]
    for j in jobs:
        sid=j["scene_id"]
        record=issued[sid]
        require(record["panel"]==j["seeds"],"Original decisions differ")
        y=[int(t=="seated") for t in j["status"]]
        meta=dict(scene=sid,reset=j["reset"],layout=j["layout"],pickup=j["pickup_condition"],
                  winners=" ".join(str(c) for c,hit in zip(COMMANDS,y) if hit))
        for c,t,ev,tr in zip(COMMANDS,j["status"],j["outcomes"],j["traces"],strict=True):
            events.append(dict(**meta,command=c,trial=ev["trial_id"],status=t,arrived=ev["arrived"],
                               stop=tr.get("stop_type"),released=tr.get("released"),steps=tr.get("total_commands",0),
                               replay_error=tr.get("max_command_abs_error",0)))
        nest=load(root/"starts"/sid).nest_crop.expand(3,-1,-1,-1)
        for s in SEEDS:
            e,head,_=bundle[int(s)]
            ref=record["panel"][s]["incumbent"]
            methods=record["forecasts"][s]|record["panel"][s]
            observed=None
            if j["observed"]:
                actual=j["observed"][s]
                c=torch.tensor(actual["code"])
                observed=rank(COMMANDS,torch.tensor(ref["transport"]),head(c,e.teacher.head.fixture(nest)))
                methods["measured"]=observed|dict(code=actual["code"])
            choices={a:r["choices"]["weighted"] for a,r in methods.items()}
            choices.update({f"fixed_{h}":h for h in COMMANDS})
            choices.update({a:j["references"][a] for a in ("rigid","gap_aware")})
            baseline=choices["incumbent"]
            for arm,h in choices.items():
                r=methods.get(arm)
                hit=y[COMMANDS.index(h)]
                prior=y[COMMANDS.index(baseline)]
                error=drift=brier=margin=None
                if r:
                    require(r["transport"]==ref["transport"],"Unequal transport")
                    brier=fmean((a-b)**2 for a,b in zip(r["seat"],y,strict=True))
                    if sum(y) in (1,2):
                        pos,neg=[[p for p,v in zip(r["weighted"],y) if v==x] for x in (1,0)]
                        margin=max(pos)-max(neg)
                    if observed:
                        if arm in record["forecasts"][s] and arm!="dino_v3" or arm=="measured":
                            error=difference_error(observed["seat"],r["seat"])
                        if "code" in r:
                            drift=float((torch.tensor(r["code"])-c).square().mean())
                    for k,cmd in enumerate(COMMANDS):
                        actions.append(dict(**meta,seed=s,arm=arm,command=cmd,seat=r["seat"][k],
                                            weighted=r["weighted"][k],truth=y[k],
                                            observed_corrected=observed["seat"][k] if observed else None))
                rows.append(dict(**meta,seed=s,arm=arm,choice=h,hit=hit,depart=int(h!=baseline),
                    gained=int(hit>prior),lost=int(hit<prior),pair_mse=error,code_mse=drift,brier=brier,margin=margin))
    return rows,actions,events


def summarize(rows):
    metrics=[]
    for s in SEEDS:
        for arm in sorted({r["arm"] for r in rows}):
            subset=[r for r in rows if (r["seed"],r["arm"])==(s,arm)]
            def mean(key):
                vals=[r[key] for r in subset if r[key] is not None]
                return fmean(vals) if vals else None
            metrics.append(dict(seed=s,arm=arm,n=len(subset),hits=sum(r["hit"] for r in subset),
                left=sum(r["hit"] for r in subset if r["layout"]=="near"),
                free_right=sum(r["hit"] for r in subset if r["layout"]!="near" and r["pickup"]=="free"),
                close_right=sum(r["hit"] for r in subset if r["pickup"]=="close"),
                departures=sum(r["depart"] for r in subset),gains=sum(r["gained"] for r in subset),
                losses=sum(r["lost"] for r in subset),pair_mse=mean("pair_mse"),code_mse=mean("code_mse"),
                brier=mean("brier"),margin=mean("margin")))
    return metrics


def decide(metrics,archive,qualified):
    m={(r["seed"],r["arm"]):r for r in metrics}
    trained={(r["seed"],r["arm"]):float(r["mse"]) for r in archive}
    forecast,utility=[],[]
    for s in SEEDS:
        a=m[s,"aware"]
        if (all(trained[s,"aware"]<trained[s,k] for k in ("lookup","shuffled"))
            and a["pair_mse"] is not None and all(a["pair_mse"]<m[s,k]["pair_mse"] for k in ("original","code"))):
            forecast.append(s)
        if all(a["hits"]>m[s,k]["hits"] for k in ("incumbent","code",*[f"fixed_{h}" for h in COMMANDS])):
            utility.append(s)
    return dict(forecast_seeds=forecast,choice_seeds=utility,contrast=qualified,transfer=len(forecast)>=2,
                useful=qualified and len(set(utility)&set(forecast))>=2 and all(not m[s,"aware"]["losses"] for s in SEEDS))


def run(old):
    rows,actions,events=evaluate(old)
    tag="prior-" if old else ""
    metrics=summarize(rows)
    for name,data in (("choices",rows),("actions",actions),("executions",events),("metrics",metrics)):
        save(tag+name,data)
    if not old:
        with (REPORT/"archive.csv").open() as stream:
            result=decide(metrics,list(csv.DictReader(stream)),read(OUT/"closed.json")["gate"]["passed"])
        result.update(steps=sum(r["steps"] for r in events),max_error=max(r["replay_error"] for r in events),
                      counts=read(OUT/"closed.json")["counts"])
        checked_save(REPORT/"results.json",(json.dumps(result,indent=2,sort_keys=True)+"\n").encode())
        print(result)


if __name__=="__main__":
    run("prior" in sys.argv)
