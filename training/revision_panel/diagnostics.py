"""Read-only comparisons to distinguish action availability, ranking and release failure."""
from collections import Counter
from .protocol import COMMANDS,REGIMES,ROOT,OUT,REPORT,checked,read,verify,require
from .results import rows
from .sensors import table


def main():
    spec=checked()
    verify(ROOT,read(OUT/"measurements.json"))
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    events=rows("menus.csv")
    attempts=rows("attempts.csv")
    regimes={j["scene_id"]:j["regime"] for j in spec["scenes"]}
    execution=[]
    by_seed=[]
    compare=[]
    for name in REGIMES:
        for c in COMMANDS:
            branch=[x for x in attempts if regimes[x["scene"]]==name and int(x["command"])==c]
            require(len(branch)==18,"Wrong command count")
            release=sum(int(x["released"]) for x in branch)
            seats=sum(int(x["seated"]) for x in branch)
            execution.append(dict(regime=name,command=c,attempts=len(branch),
                withheld=len(branch)-release,released_miss=release-seats,seated=seats,
                partial=sum(x["status"]=="partial_seat" for x in branch),
                vertical_stall=sum(x["stop"]=="vertical_stall" for x in branch)))
        for s in ("0","1","2"):
            subset=[x for x in events if x["regime"]==name and x["seed"]==s]
            pre=Counter(x["choice"] for x in subset)
            post=Counter(x["after"] for x in subset)
            by_seed.append(dict(regime=name,seed=s,
                **{f"picked{c}":pre[str(c)] for c in COMMANDS},
                **{f"replay{c}":post[str(c)] for c in COMMANDS},unavailable=post[""]))
    for s in ("0","1","2"):
        for name in (*REGIMES,"without_IO_4","all"):
            data=[x for x in events if x["seed"]==s and (name==x["regime"] or name=="all" or
                  (name=="without_IO_4" and x["regime"]!="IO_4"))]
            for target,ref in [("hit",f"win{c}") for c in COMMANDS]+[("sub_hit","hit")]:
                valid=[x for x in data if x[target]!=""]
                diff=[int(x[target])-int(x[ref]) for x in valid]
                delta=Counter()
                for x,d in zip(valid,diff):
                    delta[x["draw"]]+=d
                compare.append(dict(regime=name,seed=s,method=target,reference=ref,
                        n=len(valid),wins=diff.count(1),losses=diff.count(-1),net=sum(diff),
                        positive_draws=sum(d>0 for d in delta.values()),negative_draws=sum(d<0 for d in delta.values())))
    table("execution.csv",execution)
    table("choices.csv",by_seed)
    table("comparisons.csv",compare)


if __name__=="__main__":
    main()
