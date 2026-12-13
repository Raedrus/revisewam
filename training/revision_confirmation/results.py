"""Grade every locked choice on the same alternatives. All losses remain in the data."""
import csv
from collections import Counter
import numpy as np
from training.revision_adaptation.results import aggregate,features,difference
from .protocol import (OUT,ROOT,REPORT,CANDIDATE as K,COMMANDS,REGIMES,ARMS,COUNT,PROTECT,
                       checked,verify,read,require)
from .sensors import table,store
from .gates import decide

METHODS=(*ARMS,"observed")


def rows(name):
    with (REPORT/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def metrics(rec,base,hand,y,regime):
    if not rec or "weighted" not in rec or "code" in rec:
        return features(rec,base,hand,y,regime)
    scores=np.array(rec["weighted"])
    ordered=np.sort(scores)
    gap=difference(scores,regime)
    return dict(margin=ordered[-1]-ordered[-2],pair=gap,
        margin_mae=abs(gap-difference(hand["weighted"],regime)) if hand else None,
        brier=float(np.mean((scores-y)**2)),saturated=int(((scores<=.01)|(scores>=.99)).sum()),
        norm=None,drift=None,mse=None)


def reduce(j,attempts,pred,swaps):
    sid=j["scene_id"]
    tr={(int(x["rep"]),int(x["command"])):x for x in attempts if x["scene"]==sid}
    require(len(tr)==9 and len(swaps)==3,"Missing menu")
    outcomes=[{c:int(tr[rep,c]["seated"]) for c in COMMANDS} for rep in range(3)]
    info=dict(scene=sid,draw=j["block"]+1,condition=j["reset"]+1,regime=j["regime"],
              protected=j["regime"] in PROTECT,**pred["routing"])
    cells,events=[],[]
    for s in range(3):
        tag=str(s)
        arms=pred["arms"][tag]
        require(set(arms)==set(ARMS),"Missing scores")
        actions={k:x["choices"]["weighted"] for k,x in arms.items()}
        a,b,h=actions["v3"],actions[K],actions["matched_knn"]
        require(b==(h if info["accepted"] else a),"Changed candidate")
        cells.append(info|dict(seed=s,before=a,chosen=b,lookup=h,
             gain=sum(y[b]>y[a] for y in outcomes),loss=sum(y[b]<y[a] for y in outcomes),
             exposed=sum(y[h]<y[a] for y in outcomes),saved=sum(y[b]==y[a]>y[h] for y in outcomes),
             possible=sum(max(y.values()) for y in outcomes),
             **{k:sum(y[c] for y in outcomes) for k,c in actions.items()},
             **{f"hits{c}":sum(y[c] for y in outcomes) for c in COMMANDS}))
        for rep,y in enumerate(outcomes):
            hand=swaps[rep][tag] if swaps[rep] else None
            for k in METHODS:
                rec=hand if k=="observed" else arms[k]
                c=rec["choices"]["weighted"] if rec else None
                x=tr[rep,c] if rec else None
                hit=y[c] if rec else None
                events.append(info|dict(seed=s,rep=rep,arm=k,choice=c,trial=x["trial"] if x else None,
                    hit=hit,v3=a,v3_hit=y[a],candidate=b,candidate_hit=y[b],lookup=h,lookup_hit=y[h],
                    best=max(y.values()),wins=sum(y.values()),regret=max(y.values())-hit if rec else None,
                    net=hit-y[a] if rec else None,observed_available=bool(hand),
                    transport=arms["v3"]["transport"][COMMANDS.index(c)] if rec else None,
                    withheld=int(x["arrived"]) and not int(x["released"]) if x else None,
                    partial=x["status"]=="partial_seat" if x else None,
                    **{f"win{cmd}":value for cmd,value in y.items()},
                    **metrics(rec,arms["v3"],hand,list(y.values()),j["regime"])))
    return cells,events


def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=rows("attempts")
    require(len(attempts)==len(set(x["trial"] for x in attempts))==COUNT,"Incomplete trial stream")
    pred=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    cells,events=[],[]
    for j in spec["scenes"]:
        sid=j["scene_id"]
        x,y=reduce(j,attempts,pred[sid],swaps[sid])
        cells.extend(x)
        events.extend(y)
    require(len(events)==648*3*len(METHODS),"Incomplete events")
    verdict=decide(cells)
    totals,contrasts,draws=[],[],[]
    for s in range(3):
        part=[x for x in events if x["seed"]==s]
        for name in (*REGIMES,"all"):
            group=[x for x in part if name in ("all",x["regime"])]
            for k in METHODS:
                arm=[x for x in group if x["arm"]==k]
                require(len(arm)==(648 if name=="all" else 108),"Condition coverage")
                totals.append(aggregate(name,k,s,arm))
                valid=[x for x in arm if x["hit"] is not None]
                delta=Counter(x["candidate_hit"]-x["hit"] for x in valid)
                contrasts.append(dict(seed=s,regime=name,reference=k,gains=delta[1],losses=delta[-1],
                    ties=delta[0],paired=len(valid),net=delta[1]-delta[-1],
                    disagreements=sum(x["candidate"]!=x["choice"] for x in valid)))
        for d in range(1,37):
            g=[x for x in cells if x["seed"]==s and x["draw"]==d]
            seats={k:sum(x[k] for x in g) for k in ARMS}
            draws.append(dict(seed=s,draw=d,**seats,net=seats[K]-seats["v3"],effect=(seats[K]-seats["v3"])/18,
                gain=sum(x["gain"] for x in g),loss=sum(x["loss"] for x in g),possible=sum(x["possible"] for x in g)))
    verdict.update(attempts=len(attempts),statuses=dict(Counter(x["status"] for x in attempts)),
        counts={k:sum(int(x[k]) for x in attempts) for k in ("grasp_steps","carry_steps","place_steps","lifted","arrived","released","seated")})
    for name,items in (("menus",events),("conditions",cells),("totals",totals),("contrasts",contrasts),("draws",draws)):
        table(name+".csv",items)
    store(REPORT/"summary.json",verdict)
    print(verdict["gates"],verdict["paired"]["mean"])


if __name__=="__main__":
    main()
