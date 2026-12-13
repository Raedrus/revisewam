"""Grade all regimes with no resampling or removal of no-win menus."""
import csv
from collections import Counter
from .protocol import OUT,ROOT,REPORT,REGIMES,N,COMMANDS,read,checked,verify,require
from .sensors import store,table
from .gates import classify,decide


def rows(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def aggregate(regime,events):
    counts=Counter(x["choice"] for x in events)
    fixed=[sum(x[f"win{c}"] for x in events) for c in COMMANDS]
    available=[x for x in events if x["after"] is not None]
    chosen=sum(x["hit"] for x in events)
    after=sum(x["sub_hit"] for x in available) if len(available)==len(events) else None
    return dict(regime=regime,seed=events[0]["seed"],menus=len(events),
                minus12=fixed[0],plus12=fixed[1],plus32=fixed[2],best_fixed=max(fixed),
                choices=" ".join(str(counts[c]) for c in COMMANDS),
                chosen=chosen,sub_hits=after,sub_available=len(available),
                gains=sum(x["sub_hit"]>x["hit"] for x in available),
                losses=sum(x["sub_hit"]<x["hit"] for x in available),
                policy_vs_fixed=chosen-max(fixed),
                sub_vs_fixed=after-max(fixed) if after is not None else None,
                possible=sum(x["wins"]>0 for x in events),no_win=sum(x["wins"]==0 for x in events),
                solvable_misses=sum(x["wins"]>0 and not x["hit"] for x in events))


def main():
    m=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    ranks=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    attempts=rows("attempts.csv")
    require(len(attempts)==len({r["trial"] for r in attempts})==m["count"],"Coverage")
    cells,events,conditions={},[],[]
    for j in m["scenes"]:
        sid=j["scene_id"]
        cell=dict(draw=j["block"]+1,regime=j["regime"],condition=j["reset"]+1,scene=sid)
        rr=[r for r in attempts if r["scene"]==sid]
        wins={(int(x["rep"]),int(x["command"])):int(x["seated"]) for x in rr}
        require(len(rr)==len(wins)==9,"Missing or duplicate branches")
        hits={c:sum(wins[r,c] for r in range(3)) for c in COMMANDS}
        picks,subs=[],[]
        for s in ("0","1","2"):
            pred=ranks[sid]["details"][s]
            pick=pred["choices"]["weighted"]
            require(pick==ranks[sid]["choices"][s],"Choice mismatch")
            picks.append(pick)
            replay=[]
            for rep,sub in enumerate(swaps[sid]):
                after=sub[s]["choices"]["weighted"] if sub else None
                replay.append(after)
                y=[wins[rep,c] for c in COMMANDS]
                events.append(cell|dict(seed=s,rep=rep,choice=pick,hit=wins[rep,pick],after=after,
                    sub_hit=wins[rep,after] if sub else None,wins=sum(y),
                    **{f"win{c}":wins[rep,c] for c in COMMANDS}))
            subs.append(replay)
        rule=classify(hits,picks,subs)
        cells[cell["draw"],cell["regime"]]=rule|dict(hits=hits)
        conditions.append(cell|dict(minus12=hits[-12],plus12=hits[12],plus32=hits[32],
            mixed=sum(0<v<3 for v in hits.values()),picks=" ".join(map(str,picks)),
            released=sum(int(x["released"]) for x in rr),
            partial=sum(x["status"]=="partial_seat" for x in rr),**rule))
    checks,gates=decide(cells)
    totals=[]
    for name in (*REGIMES,"without_IO_4","all"):
        for s in ("0","1","2"):
            subset=[x for x in events if x["seed"]==s and
                    (name=="all" or name==x["regime"] or (name=="without_IO_4" and x["regime"]!="IO_4"))]
            require(len(subset)==3*N*({"all":6,"without_IO_4":5}.get(name,1)),"Totals coverage")
            totals.append(aggregate(name,subset))
    coverage=[]
    for k in REGIMES:
        rc=[r for r in conditions if r["regime"]==k]
        coverage.append(dict(regime=k,**{field:sum(r[field] for r in rc) for field in
            ("stable","empty","miss","corrected","mixed","released","partial")},
            sole_minus12=sum(r["sole"]==-12 for r in rc),sole_plus12=sum(r["sole"]==12 for r in rc),
            sole_plus32=sum(r["sole"]==32 for r in rc)))
    for name,data in (("conditions",conditions),("menus",events),("draws",checks),("totals",totals),("coverage",coverage)):
        table(name+".csv",data)
    counts={k:sum(int(x[k]) for x in attempts) for k in ("grasp_steps","carry_steps","place_steps",
                                                          "lifted","arrived","released","seated")}
    result=dict(attempts=len(attempts),statuses=dict(Counter(x["status"] for x in attempts)),
        **counts,gates=gates,seeds=[x for x in totals if x["regime"]=="all"],
        solved_misses=[x["condition"] for x in conditions if x["corrected"]],
        unresolved_misses=[x["condition"] for x in conditions if x["miss"] and not x["corrected"]])
    store(REPORT/"summary.json",result)
    print(result)


if __name__=="__main__":
    main()
