"""Descriptive check against just knowing which candidate was tried."""
import csv
from statistics import fmean
from .study import REPORT, COMMANDS, require
from .report import save


def run():
    def rows(name):
        with (REPORT/f"{name}.csv").open() as f:
            return list(csv.DictReader(f))
    trials=rows("executions")
    measurements=rows("measured-hands")
    result=[]
    for phase in ("folds","dev"):
        truth={(int(r["reset"]),int(r["cmd"])):int(r["visual"]) if phase=="folds" else int(r["status"]=="seated")
               for r in trials if r["phase"]==("train" if phase=="folds" else "development")}
        for c in COMMANDS:
            outcomes={b:y for (b,h),y in truth.items() if c==h}
            base={b:fmean(int(t["visual"]) for t in trials if t["phase"]=="train" and int(t["cmd"])==c
                          and (phase=="dev" or int(t["reset"])//4!=b//4)) for b in outcomes}
            for a in ("command_rate","v3","scorer","capacity","joint","generic"):
                for s in (["shared"] if a=="command_rate" else ["0","1","2"]):
                    p=base if s=="shared" else {int(r["reset"]):float(r[f"p_{c}"]) for r in measurements
                                               if r["phase"]==phase and r["seed"]==s and r["arm"]==a}
                    require(set(p)==set(outcomes),"Conditional check needs complete triplets")
                    wins=[p[b] for b,y in outcomes.items() if y]
                    losses=[p[b] for b,y in outcomes.items() if not y]
                    result.append(dict(phase=phase,cmd=c,arm=a,seed=s,n=len(p),seats=sum(outcomes.values()),
                        brier=fmean((p[b]-y)**2 for b,y in outcomes.items()),seat_mean=fmean(wins) if wins else None,
                        miss_mean=fmean(losses) if losses else None,
                        auc=fmean(int(x>z)+.5*int(x==z) for x in wins for z in losses) if wins and losses else None))
    save("within-command",result)


if __name__=="__main__":
    run()
