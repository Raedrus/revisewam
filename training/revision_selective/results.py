"""Join frozen roles to paired terminal results after grade seal only."""
from collections import Counter
import csv
from training.revision_adaptation.results import aggregate,features
from .protocol import (ROOT,OUT,CAL,RUN,REPORT,REGIMES,CORE,EXPERTS,PROTECT,ROUTES,ARMS,COMMANDS,
                       checked,require,read,verify)
from .gates import checks,exclusive
from .sensors import table,store

METHODS=(*ARMS,"observed")
GROUPS={**{r:[r] for r in REGIMES},"matched":CORE,"all":REGIMES}


def rows(name):
    with (REPORT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def reduce_scene(j,attempts,issue,swaps):
    sid=j["scene_id"]
    base=dict(scene=sid,draw=j["block"]+1,condition=j["reset"]+1,regime=j["regime"])
    menu={(int(x["rep"]),int(x["command"])):x for x in attempts if x["scene"]==sid}
    require(len(menu)==9 and len(swaps)==3,"Incomplete menu")
    observed=[{c:int(menu[i,c]["seated"]) for c in COMMANDS} for i in range(3)]
    route=issue["routing"]
    trials=[]
    cells=[]
    for s in range(3):
        tag=str(s)
        arms=issue["arms"][tag]
        prior=arms["v3"]
        picks={k:v["choices"]["weighted"] for k,v in arms.items()}
        selected=route["seeds"][tag]
        before=picks["v3"]
        active=picks["selector"]
        lookup=picks["matched_knn"]
        decision=selected["routes"]["selector"]
        require(all(arms[k]==arms[v] for k,v in selected["routes"].items()),"Selection error")
        wins={k:sum(y[c] for y in observed) for k,c in picks.items()}
        diag=base|dict(seed=s,accepted=route["accepted"],route=decision,practice=route["practice"],
            archive=route["archive"],before=before,chosen=active,lookup=lookup,adapted=picks["primary"],
            **{f"risk_{k}":v for k,v in zip(EXPERTS,selected["loss"])})
        cells.append(diag|dict(**wins,**{f"hits{c}":sum(y[c] for y in observed) for c in COMMANDS},
            loss=sum(y[before]>y[active] for y in observed),
            gain=sum(y[before]<y[active] for y in observed),
            saved=sum(y[before] and y[active] and not y[lookup] for y in observed),
            exposed=sum(y[before]>y[lookup] for y in observed),
            possible=sum(max(y.values()) for y in observed)))
        for rep,y in enumerate(observed):
            hand=swaps[rep][tag] if swaps[rep] else None
            for k in METHODS:
                rec=hand if k=="observed" else arms[k]
                c=rec["choices"]["weighted"] if rec else None
                a=menu[rep,c] if rec else None
                hit=y[c] if rec else None
                trials.append(diag|dict(arm=k,rep=rep,choice=c,trial=a["trial"] if a else None,
                    hit=hit,v3=before,v3_hit=y[before],wins=sum(y.values()),best=max(y.values()),
                    regret=max(y.values())-hit if rec else None,net=hit-y[before] if rec else None,
                    observed_available=bool(hand),transport=prior["transport"][COMMANDS.index(c)] if rec else None,
                    withheld=int(a["arrived"]) and not int(a["released"]) if a else None,
                    partial=a["status"]=="partial_seat" if a else None,
                    **{f"win{cmd}":value for cmd,value in y.items()},
                    **features(rec,prior,hand,list(y.values()),j["regime"])))
    return cells,trials


def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=rows("attempts")
    ranks=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    require(len(attempts)==len({x["trial"] for x in attempts})==504,"Missing grades")
    cells=[]
    records=[]
    for j in spec["scenes"]:
        sid=j["scene_id"]
        group,events=reduce_scene(j,attempts,ranks[sid],swaps[sid])
        cells.extend(group)
        records.extend(events)
    require(len(records)==168*3*len(METHODS),"Missing comparison")
    totals=[]
    contrasts=[]
    verdicts=[]
    draws=[]
    for s in range(3):
        items=[x for x in records if x["seed"]==s]
        outcomes=[x for x in cells if x["seed"]==s]
        main_panel=[x for x in outcomes if x["regime"] in CORE]
        rule=checks(main_panel)
        rule.update(seed=s,full_exclusive=exclusive(outcomes),
            extra=sum(x["selector"]-x["v3"] for x in outcomes if x["regime"]=="IO_10"),
            routes=dict(Counter(x["route"] for x in main_panel)),novel=sum(x["accepted"] for x in main_panel),
            exposed=sum(x["exposed"] for x in main_panel if x["regime"] in PROTECT))
        verdicts.append(rule)
        for name,subset in GROUPS.items():
            menu=[x for x in items if x["regime"] in subset]
            lookup={(x["scene"],x["rep"]):x for x in menu if x["arm"]=="selector"}
            for k in METHODS:
                events=[x for x in menu if x["arm"]==k]
                require(len(events)==len(subset)*24,"Population mismatch")
                totals.append(aggregate(name,k,s,events))
                diffs=Counter(lookup[x["scene"],x["rep"]]["hit"]-x["hit"] for x in events if x["hit"] is not None)
                contrasts.append(dict(seed=s,regime=name,reference=k,gains=diffs[1],losses=diffs[-1],
                    ties=diffs[0],net=diffs[1]-diffs[-1],
                    disagreements=sum(lookup[x["scene"],x["rep"]]["choice"]!=x["choice"] for x in events if x["choice"] is not None)))
        for d in range(1,9):
            rr=[x for x in main_panel if x["draw"]==d]
            extra=next(x for x in outcomes if x["draw"]==d and x["regime"]=="IO_10")
            seats={k:sum(x[k] for x in rr) for k in ARMS}
            draws.append(dict(seed=s,draw=d,**seats,net=seats["selector"]-seats["v3"],
                vs_retrieval=seats["selector"]-seats["matched_knn"],vs_G=seats["selector"]-seats["primary"],
                challenge=extra["selector"]-extra["v3"],gains=sum(x["gain"] for x in rr),losses=sum(x["loss"] for x in rr)))
    summary=dict(seeds=verdicts,gates={k:all(x["gates"][k] for x in verdicts) for k in verdicts[0]["gates"]},
        counts={k:sum(int(x[k]) for x in attempts) for k in ("grasp_steps","carry_steps","place_steps","lifted","arrived","released","seated")},
        attempts=len(attempts),statuses=dict(Counter(x["status"] for x in attempts)),
        broad_no_regression=all(x["extra"]>=0 for x in verdicts),promotion=False)
    for name,data in (("menus",records),("routes",cells),("totals",totals),("contrasts",contrasts),("draws",draws)):
        table(name+".csv",data)
    store(REPORT/"summary.json",summary)
    print(summary["gates"],summary["counts"])


if __name__=="__main__":
    main()
