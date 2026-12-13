"""Prospective decision rules, per seed. Inputs are retrospective scoring summaries."""
from .protocol import LIMITS,RETRIEVE,require


def decide(counts,by_regime,errors,net,benefits,free_losses):
    require(len(net["v3"])==len(net["matched_knn"])==8,"Missing draw")
    primary=counts["primary"]
    extra=primary-counts["v3"]
    positive=sum(x>0 for x in net["v3"])
    best=max(counts[k] for k in ("fixed_-12","fixed_12","fixed_32"))
    targets=("IO_16","OI_16")
    utility=extra>=LIMITS["extra"] and positive>=LIMITS["draws"] and primary>best
    retention=not free_losses and all(by_regime[r]["primary"]>=by_regime[r]["v3"] for r in ("IO_close","IO_4"))
    both=all(by_regime[r]["primary"]>by_regime[r]["v3"] and benefits[r]>=LIMITS["switches"] for r in targets)
    def values(arm,m):
        return [errors[r,arm][m] for r in targets]
    def lower(m):
        return all(x is not None and y is not None and x<y for x,y in zip(values("primary",m),values("v3",m)))
    mechanism=lower("mse") and lower("margin_mae")
    a,b=values("primary","mse"),values("archive_only","mse")
    new=primary>counts["archive_only"] and None not in a+b and sum(a)<sum(b)
    competitive=all(primary>counts[k] for k in (*RETRIEVE,"bias")) and sum(x>0 for x in net["matched_knn"])>=5
    return dict(utility=bool(utility),retention=bool(retention),both_switches=bool(both),mechanism=bool(mechanism),
                new_practice=bool(new),learned_over_reuse=bool(competitive))
