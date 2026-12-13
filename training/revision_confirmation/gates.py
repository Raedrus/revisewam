"""Prospective promotion criteria. Never compare alternate policies for promotion."""
from collections import Counter
from statistics import mean,stdev
from math import sqrt
from scipy.stats import t
from .protocol import require,CANDIDATE,REGIMES,PROTECT,FIXED,DRAWS

TARGETS={"IO_16":(32,12),"OI_16":(12,-12)}


def per_seed(cells):
    require(len(cells)==216 and {(r["draw"],r["regime"]) for r in cells}==
            {(i,k) for i in range(1,37) for k in REGIMES},"Missing draw or regime")
    count=lambda k:sum(r[k] for r in cells)
    diffs=[sum(r[CANDIDATE]-r["v3"] for r in cells if r["draw"]==i) for i in range(1,37)]
    protected=[x for x in cells if x["regime"] in PROTECT]
    protected_wins=sum(x["v3"] for x in protected)
    losses=sum(x["loss"] for x in protected)
    avoided=sum(x["saved"] for x in protected)
    exposed=sum(x["exposed"] for x in protected)
    targets={}
    for regime,(first,last) in TARGETS.items():
        group=[x for x in cells if x["regime"]==regime]
        targets[regime]=dict(net=sum(x[CANDIDATE]-x["v3"] for x in group),
            beneficial=sorted(x["draw"] for x in group if x["before"]==first and x["chosen"]==last
                              and x[CANDIDATE]>x["v3"]))
    best=max(count(k) for k in FIXED)
    positive=sum(d>0 for d in diffs)
    flags=dict(gain=sum(diffs)>=36,fixed=count(CANDIDATE)>best,consistency=positive>=23,
        retention=losses==0,restraint=avoided>=1,
        **{k:x["net"]>0 and len(x["beneficial"])>=9 for k,x in targets.items()})
    require(count("gain")-count("loss")==sum(diffs) and 0<=avoided<=exposed<=protected_wins,
            "Pair accounting")
    return dict(seed=cells[0]["seed"],candidate=count(CANDIDATE),v3=count("v3"),best_fixed=best,
        net=sum(diffs),draw_net=diffs,positive=positive,gains=count("gain"),losses=count("loss"),
        ties=648-count("gain")-count("loss"),protected_wins=protected_wins,protected_losses=losses,
        protected_exposed=exposed,protected_saved=avoided,targets=targets,flags=flags)


def decide(cells):
    require(Counter(x["seed"] for x in cells)=={0:216,1:216,2:216},"Seed coverage")
    seeds=[per_seed([x for x in cells if x["seed"]==s]) for s in range(3)]
    values=[mean(v)/18 for v in zip(*(x["draw_net"] for x in seeds),strict=True)]
    delta=mean(values)
    se=stdev(values)/sqrt(DRAWS)
    critical=float(t.ppf(.975,DRAWS-1))
    lower,upper=delta-critical*se,delta+critical*se
    gates={k:all(x["flags"][k] for x in seeds) for k in seeds[0]["flags"]}
    gates["positive_interval"]=lower>0
    return dict(seeds=seeds,paired=dict(draws=values,mean=delta,se=se,critical=critical,lower=lower,upper=upper),
                gates=gates,statistical_and_engineering_pass=all(gates.values()))
