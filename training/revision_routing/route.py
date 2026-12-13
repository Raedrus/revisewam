"""Development recommendations. Deployment still needs the independent gate."""
from statistics import fmean


def propose(blocks):
    """Takes anonymized block results, not which intervention was applied."""
    if not blocks:
        return dict(route="unresolved",reason="missing")
    names=("keep","scorer","forecast","hand","observed","remove","available")
    if any(set(b)!=set(names) or any(len(b[k])!=3 or any(not 0<=x<=1 for x in b[k])
                                      for k in names) for b in blocks):
        raise ValueError("Incomplete score matrix")
    def change(a,b="keep"):
        per_seed=[fmean(row[a][i]-row[b][i] for row in blocks) for i in range(3)]
        count=sum(fmean(row[a])>fmean(row[b]) for row in blocks)
        return dict(net=fmean(per_seed),by_seed=per_seed,blocks=count,
                    repeat=count>=2 and min(per_seed)>=0 and sum(x>0 for x in per_seed)>=2)
    if not any(max(row["available"])>0 for row in blocks):
        return dict(route="coverage",reason="no seated command")
    if all(row["keep"]==row["available"] for row in blocks):
        return dict(route="keep",reason="at available ceiling")
    tests={a:change(a) for a in ("scorer","forecast","hand","observed")}
    candidates=[]
    if tests["scorer"]["repeat"]:
        candidates.append("scorer")
    if tests["forecast"]["repeat"] and tests["observed"]["repeat"]:
        candidates.append("forecast")
    if tests["hand"]["repeat"] and all(change("hand",a)["repeat"] for a in ("scorer","forecast","remove")):
        candidates.append("hand")
    if not candidates:
        return dict(route="unresolved",reason="no repeatable repair",tests=tests)
    return dict(route=max(candidates,key=lambda a:tests[a]["net"]),reason="development priority",tests=tests)
