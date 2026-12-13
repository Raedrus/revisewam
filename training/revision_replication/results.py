"""Full denominators, reset-level wins, per-command repeatability and paired attribution."""
import csv
from collections import Counter
from .protocol import OUT,REPORT,ROOT,COMMANDS,checked,verify,read,require
from .sensors import store,table


from training.revision_attribution.results import classify,robust
from .gates import exact_case,paired,decision


def read_csv(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=read_csv("attempts.csv")
    require(len(attempts)==144 and len({r["trial"] for r in attempts})==144,"Incomplete trials")
    choices=read(OUT/"decisions.json")["scenes"]
    substitutions=read(OUT/"substitutions.json")
    conditions=[]
    events=[]
    cases=[]
    panel={}
    for j in spec["scenes"]:
        sid=j["scene_id"]
        meta=dict(condition=j["reset"]+1,block=j["block"]+1,gap=j["stop_gap_mm"],support=j["support"],scene=sid)
        records=[r for r in attempts if r["scene"]==sid]
        y={(int(r["rep"]),int(r["command"])):int(r["seated"]) for r in records}
        require(len(y)==len(records)==9,"Menu coverage")
        win=[[c for c in COMMANDS if y[i,c]] for i in range(3)]
        hits={c:sum(y[i,c] for i in range(3)) for c in COMMANDS}
        stable=[c for c,n in hits.items() if n==3]
        mixed=[c for c,n in hits.items() if 0<n<3]
        cs=[]
        swaps=[]
        for k in ("0","1","2"):
            before=choices[sid]["details"][k]
            c=choices[sid]["choices"][k]
            require(before["choices"]["weighted"]==c,"Unsealed pick")
            after=[]
            for i,sub in enumerate(substitutions[sid]):
                a=sub[k]["choices"]["weighted"] if sub else None
                after.append(a)
                chosen=y[i,c]
                alt=None if a is None else y[i,a]
                events.append(meta|dict(rep=i,seed=k,winners=" ".join(map(str,win[i])) or "none",
                    nwin=len(win[i]),choice=c,hit=chosen,observed_choice=a,observed_hit=alt,
                    gain=int(alt==1 and chosen==0),loss=int(alt==0 and chosen==1),
                    solvable_miss=int(chosen==0 and bool(win[i])),no_win=int(not win[i])))
            cases.append(meta|dict(seed=k,choice=c,seats=hits[c],substituted=" ".join(map(str,after)),
                                   **classify(hits,c,after)))
            cs.append(c)
            swaps.append(after)
        miss,fix=robust(hits,cs,swaps)
        target,recovered=exact_case(hits,cs,swaps)
        panel[meta["block"],meta["gap"]]=dict(choices=cs,hits=hits,miss=target,fix=recovered)
        exclusive=stable[0] if len(stable)==1 and sum(hits.values())==3 else None
        conditions.append(meta|dict(target=target,recovered=recovered,exclusive=exclusive,minus12=hits[-12],plus12=hits[12],plus32=hits[32],
                       stable=" ".join(map(str,stable)) or "none",mixed=len(mixed),
                       choices=" ".join(map(str,cs)),missed=miss,corrected=fix,
                       fixed_alternative=swaps[0][0] if fix else None,empty=sum(map(len,win))==0))
    pairs=paired(panel)
    totals=[]
    for g in (4,16,None):
        local=[x for x in conditions if g is None or x["gap"]==g]
        subset=[x for x in events if g is None or x["gap"]==g]
        fixed={c:sum(panel[x["block"],x["gap"]]["hits"][c] for x in local) for c in COMMANDS}
        best=max(fixed.values())
        for s in ("0","1","2"):
            ev=[x for x in subset if x["seed"]==s]
            ca=[x for x in cases if x["seed"]==s and (g is None or g==x["gap"])]
            require(len(ev)==len(local)*3 and len(ca)==len(local),"Seed denominator")
            hits=sum(r["hit"] for r in ev)
            available=sum(r["observed_hit"] is not None for r in ev)
            sub=sum(r["observed_hit"] or 0 for r in ev) if available==len(ev) else None
            totals.append(dict(gap=g or "all",seed=s,menus=len(ev),minus12=fixed[-12],plus12=fixed[12],
                 plus32=fixed[32],best_fixed=best,hits=hits,sub_hits=sub,sub_available=available,
                 gains=sum(x["gain"] for x in ev),losses=sum(x["loss"] for x in ev),
                 solvable_misses=sum(x["solvable_miss"] for x in ev),no_win=sum(x["no_win"] for x in ev),
                 possible=sum(x["nwin"]>0 for x in ev),stable=sum(x["stable"]!="none" for x in local),
                 choices=" ".join(str(sum(x["choice"]==c for x in ca)) for c in COMMANDS),
                 misses=sum(r["missed"] for r in ca),corrected=sum(r["corrected"] for r in ca)))
    seeds=[x for x in totals if x["gap"]=="all"]
    outcome=decision(pairs,fixed,[x["sub_hits"] for x in seeds],[x["hits"] for x in seeds])
    counts={k:sum(int(r[k]) for r in attempts) for k in ("lifted","arrived","released","seated",
                                                           "grasp_steps","carry_steps","place_steps")}
    summary=dict(attempts=len(attempts),**counts,menus=dict(Counter(x["nwin"] for x in events if x["seed"]=="0")),
                 empty_conditions=sum(r["empty"] for r in conditions),mixed_groups=sum(r["mixed"] for r in conditions),
                 stable_available=sum(r["stable"]!="none" for r in conditions),seeds=seeds,
                 robust_miss=[r["condition"] for r in conditions if r["missed"]],
                 corrected=[r["condition"] for r in conditions if r["corrected"]],
                 exclusive={str(c):[x["condition"] for x in conditions if x["exclusive"]==c] for c in COMMANDS},
                 comparison_draws=[x["block"] for x in pairs if x["corrected4"]],**outcome)
    for name,rows in (("menus",events),("conditions",conditions),("seeds",cases),("pairs",pairs),("totals",totals)):
        table(name+".csv",rows)
    store(REPORT/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    main()
