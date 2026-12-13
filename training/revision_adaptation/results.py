"""After grading only. Join sealed actions to all paired counterfactual branches."""
import csv
from collections import Counter
import numpy as np
from .protocol import (ROOT,OUT,REPORT,ARMS,FIXED,REGIMES,COMMANDS,checked,read,
                       verify,require)
from .sensors import store,table
from .gates import decide

TARGET={"IO_16":(32,12),"OI_16":(12,-12)}


def rows(file):
    with (REPORT/file).open() as f:
        return list(csv.DictReader(f))


def avg(data):
    vals=[v for v in data if v is not None]
    return float(np.mean(vals)) if vals else None


def difference(weights,regime):
    i=1 if regime.startswith("IO") else 0
    return weights[i]-weights[i+1]


def features(record,base,hand,y,regime):
    """Descriptive errors. Average over all commands, never just the winner."""
    fields=("margin","pair","margin_mae","brier","saturated","norm","drift","mse")
    if not record or "weighted" not in record:
        return dict.fromkeys(fields)
    scores=np.array(record["weighted"])
    codes=np.array(record["code"])
    pair=difference(scores,regime)
    gap=sorted(scores)
    return dict(margin=gap[2]-gap[1],pair=pair,
        margin_mae=abs(pair-difference(hand["weighted"],regime)) if hand else None,
        brier=float(np.mean((scores-y)**2)),saturated=int(((scores<=.01)|(scores>=.99)).sum()),
        norm=float(np.linalg.norm(codes,axis=1).mean()),
        drift=float(np.linalg.norm(codes-base["code"],axis=1).mean()),
        mse=float(np.mean((codes-hand["code"])**2)) if hand else None)


def collect(spec,attempts,ranks,swaps):
    cells=[]
    events=[]
    draws=[]
    for j in spec["scenes"]:
        sid=j["scene_id"]
        info=dict(draw=j["block"]+1,regime=j["regime"],scene=sid,condition=j["reset"]+1)
        trials={(int(r["rep"]),int(r["command"])):r for r in attempts if r["scene"]==sid}
        require(set(trials)=={(i,c) for i in range(3) for c in COMMANDS},"Incomplete menu")
        wins={c:sum(int(trials[r,c]["seated"]) for r in range(3)) for c in COMMANDS}
        sole=next((c for c in COMMANDS if wins[c]==3 and sum(wins.values())==3),None)
        cell=info|dict(sole=sole,mixed=sum(n in (1,2) for n in wins.values()),
            minus12=wins[-12],plus12=wins[12],plus32=wins[32],
            released=sum(int(x["released"]) for x in trials.values()),
            partial=sum(x["status"]=="partial_seat" for x in trials.values()))
        cells.append(cell)
        for s in range(3):
            arms=ranks[sid]["arms"][str(s)]
            base=arms["v3"]
            prior=base["choices"]["weighted"]
            chosen=arms["primary"]["choices"]["weighted"]
            delta=wins[chosen]-wins[prior]
            expected=TARGET.get(j["regime"])==(prior,chosen)
            draws.append(cell|dict(seed=s,v3=prior,primary=chosen,net=delta,
                changed=prior!=chosen,expected=expected,benefit=expected and delta>0,
                **{k:v["choices"]["weighted"] for k,v in arms.items() if k not in ("primary","v3")}))
            for rep,sub in enumerate(swaps[sid]):
                hand=sub[str(s)] if sub else None
                y=[int(trials[rep,c]["seated"]) for c in COMMANDS]
                for name in (*ARMS,"observed"):
                    rec=hand if name=="observed" else arms[name]
                    c=rec["choices"]["weighted"] if rec else None
                    ref=y[COMMANDS.index(prior)]
                    a=trials[rep,c] if rec else None
                    hit=int(a["seated"]) if rec else None
                    events.append(info|dict(seed=s,rep=rep,arm=name,choice=c,
                        trial=a["trial"] if a else None,hit=hit,v3=prior,v3_hit=ref,
                        net=hit-ref if rec else None,best=max(y),wins=sum(y),
                        regret=max(y)-hit if rec else None,observed_available=bool(hand),
                        transport=base["transport"][COMMANDS.index(c)] if rec else None,
                        withheld=int(a["arrived"]) and not int(a["released"]) if a else None,
                        partial=a["status"]=="partial_seat" if a else None,
                        **{f"win{cmd}":v for cmd,v in zip(COMMANDS,y)},
                        **features(rec,base,hand,y,j["regime"])))
    return cells,draws,events


def aggregate(group,arm,s,events):
    avail=[r for r in events if r["choice"] is not None]
    counts=Counter(r["choice"] for r in avail)
    def total(k):
        return sum(x[k] for x in avail)
    def mean(k):
        return avg(x[k] for x in avail)
    grades=Counter(x["net"] for x in avail)
    possible=total("best")
    return dict(seed=s,regime=group,arm=arm,menus=len(events),available=len(avail),
        hits=total("hit"),possible=possible,no_win=len(avail)-possible,
        regret=total("regret"),miss_fraction=total("regret")/possible if possible else None,
        gains=grades[1],losses=grades[-1],ties=grades[0],net=total("net"),
        changes=sum(r["choice"]!=r["v3"] for r in avail),minus12=counts[-12],
        plus12=counts[12],plus32=counts[32],withheld=total("withheld"),partial=total("partial"),
        common_menus=total("observed_available"),
        **{k:mean(k) for k in ("transport","margin","brier","pair","mse","margin_mae","drift","norm")},
        saturated=total("saturated") if arm not in FIXED else None)


def main():
    spec=checked()
    for file in ("measurements","evaluated"):
        verify(ROOT,read(OUT/(file+".json")))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=rows("attempts.csv")
    require(len(attempts)==len(set(r["trial"] for r in attempts))==432,"Attempt coverage")
    ranks=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    cells,changes,events=collect(spec,attempts,ranks,swaps)
    require(len(events)==3*144*13 and len(changes)==144,"Event coverage")
    totals=[]
    contrasts=[]
    decisions=[]
    reversals=[]
    for d in range(1,9):
        sole={r["regime"]:r["sole"] for r in cells if r["draw"]==d}
        a,b=sole["IO_16"],sole["OI_16"]
        reversals.append(dict(draw=d,**sole,strict=a is not None and b is not None and a!=b))
    for s in range(3):
        sub=[x for x in events if x["seed"]==s]
        data={}
        for regime in (*REGIMES,"all"):
            data[regime]={}
            for arm in (*ARMS,"observed"):
                vals=[x for x in sub if x["arm"]==arm and regime in (x["regime"],"all")]
                require(len(vals)==(144 if regime=="all" else 24),"Unbalanced group")
                r=aggregate(regime,arm,s,vals)
                data[regime][arm]=r
                totals.append(r)
        net={k:[] for k in ARMS}
        for d in range(1,9):
            subset=[x for x in sub if x["draw"]==d]
            seats={k:sum(x["hit"] for x in subset if x["arm"]==k) for k in ARMS}
            for k in ARMS:
                net[k].append(seats["primary"]-seats[k])
            contrasts.append(dict(seed=s,draw=d,**seats,net=net["v3"][-1],
                      delta=net["v3"][-1]/18,vs_matched=net["matched_knn"][-1]))
        by={r:{k:x["hits"] for k,x in z.items()} for r,z in data.items()}
        errors={(r,k):data[r][k] for r in TARGET for k in ARMS}
        helpful={r:[x["draw"] for x in changes if x["seed"]==s and x["regime"]==r and x["benefit"]]
                 for r in TARGET}
        losses=sum(data[r]["primary"]["losses"] for r in ("IO_free","OI_free"))
        passed=decide(by["all"],by,errors,net,{k:len(v) for k,v in helpful.items()},losses)
        decisions.append(dict(seed=s,hits=by["all"],observed_n=data["all"]["observed"]["available"],
            possible=data["all"]["v3"]["possible"],free_losses=losses,benefits=helpful,net=net["v3"],
            vs_matched=net["matched_knn"],gates=passed))
    checks={k:all(x["gates"][k] for x in decisions) for k in decisions[0]["gates"]}
    result=dict(attempts=len(attempts),seeds=decisions,gates=checks,strict=[r["draw"] for r in reversals if r["strict"]],
        useful=all(checks[k] for k in ("utility","retention","both_switches")),
        statuses=dict(Counter(x["status"] for x in attempts)),
        **{k:sum(int(x[k]) for x in attempts) for k in ("grasp_steps","carry_steps","place_steps","arrived","lifted","released","seated")})
    for name,items in (("conditions",cells),("changes",changes),("menus",events),("totals",totals),
                       ("draws",contrasts),("reversals",reversals)):
        table(name+".csv",items)
    store(REPORT/"summary.json",result)
    print(result)


if __name__=="__main__":
    main()
