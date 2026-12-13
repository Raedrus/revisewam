"""Descriptive checks only. No new model or action rule."""
from collections import Counter
from .protocol import ROOT,OUT,REPORT,COMMANDS,verify,read,require
from .results import read_csv
from .sensors import table


def main():
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    attempts=read_csv("attempts.csv")
    events=read_csv("menus.csv")
    cond=read_csv("conditions.csv")
    scores=read(OUT/"decisions.json")["scenes"]
    replay=read(OUT/"substitutions.json")
    outcome={(r["scene"],int(r["rep"]),int(r["command"])):int(r["seated"]) for r in attempts}
    rows=[]
    for g in (4,16):
        for c in COMMANDS:
            group=[r for r in attempts if int(r["stop_gap"])==g and int(r["command"])==c]
            require(len(group)==24,"Wrong command count")
            release=sum(int(r["released"]) for r in group)
            hits=sum(int(r["seated"]) for r in group)
            rows.append(dict(gap=g,command=c,attempts=len(group),withheld=24-release,
                released_miss=release-hits,seated=hits,vertical_stall=sum(r["stop"]=="vertical_stall" for r in group)))
    table("execution.csv",rows)
    margins=[]
    for r in cond:
        sid=r["scene"]
        def difference(rec):
            return rec["weighted"][1]-rec["weighted"][2]
        pre=[difference(x) for x in scores[sid]["details"].values()]
        later=[difference(x) for group in replay[sid] if group for x in group.values()]
        misses=[x for x in attempts if x["scene"]==sid and int(x["command"])==32 and not int(x["seated"])]
        margins.append(dict(block=r["block"],gap=r["gap"],condition=r["condition"],
             recovered=r["recovered"],pred_min=min(pre),pred_max=max(pre),available=len(later),
             observed_min=min(later,default=None),observed_max=max(later,default=None),
             withheld32=sum(not int(x["released"]) for x in misses),
             released_miss32=sum(int(x["released"]) for x in misses)))
    table("margins.csv",margins)
    comparisons=[]
    for k in ("0","1","2"):
        for g in (4,16,"all"):
            data=[x for x in events if x["seed"]==k and (g=="all" or int(x["gap"])==g)]
            for key in ("hit","observed_hit"):
                valid=[x for x in data if x[key]!=""]
                for c in COMMANDS:
                    delta=[int(x[key])-outcome[x["scene"],int(x["rep"]),c] for x in valid]
                    draws=Counter()
                    for x,d in zip(valid,delta):
                        draws[x["block"]]+=d
                    comparisons.append(dict(seed=k,gap=g,source=key,fixed=c,n=len(valid),
                         wins=delta.count(1),losses=delta.count(-1),net=sum(delta),
                         positive_draws=sum(v>0 for v in draws.values()),negative_draws=sum(v<0 for v in draws.values())))
    table("fixed-comparison.csv",comparisons)


if __name__=="__main__":
    main()
