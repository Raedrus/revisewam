"""Bounded repair competition. Only observable evidence can be admitted here."""
from dataclasses import dataclass
import numpy as np
from .contracts import check

OPTION_NAMES=("KEEP","SCORE","FIXTURE","FORECAST","EXTEND","DYNAMICS","POLICY")


@dataclass(frozen=True,slots=True)
class Observation:
    group: str
    case: str
    protected: bool
    visual_success: bool | None


@dataclass(frozen=True,slots=True)
class Attempt:
    parent: str
    version: str
    kind: str
    cost: int
    parameters: int
    eligible: bool
    rows: tuple[Observation,...]


@dataclass(frozen=True,slots=True)
class Limits:
    min_draws: int
    min_coverage: float
    min_gain: float
    max_losses: float
    max_cost: int
    alpha: float
    resamples: int
    seed: int


def table(rows):
    check(all(type(r) is Observation and type(r.protected) is bool and
          (r.visual_success is None or type(r.visual_success) is bool) for r in rows),"Invalid feedback")
    d={(r.group,r.case):r for r in rows}
    check(len(rows)==len(d)>0,"Missing or duplicated starts")
    return d


def compare(base,candidate,limits):
    check(base.kind=="KEEP" and base.parent==base.version==candidate.parent,"Different parents")
    p,q=table(base.rows),table(candidate.rows)
    check(p.keys()==q.keys() and all(p[k].protected==q[k].protected for k in p),"Unmatched starts")
    paired=[(p[k],q[k]) for k in sorted(p)]
    coverage=min(sum(a.visual_success is not None and b.visual_success is not None
                     for a,b in paired if a.protected==flag)/
                 max(1,sum(a.protected==flag for a,b in paired)) for flag in (True,False))
    differences={}
    losses=wins=0
    for a,b in paired:
        # Worst case for the candidate. No unknown is turned into a training label.
        old=int(a.visual_success is not False)
        new=int(b.visual_success is True)
        if a.protected:
            losses+=old*(1-new)
            wins+=old
        else:
            differences.setdefault(a.group,[]).append(new-old)
    protected_groups={r.group for r in base.rows if r.protected}
    check(protected_groups.isdisjoint(differences),"Protected split overlap")
    gains=np.asarray([np.mean(items) for items in differences.values()])
    check(0<limits.alpha<1 and limits.resamples>0,"Invalid registered bound")
    lo=None
    if len(gains)>=limits.min_draws and len(protected_groups)>=limits.min_draws:
        draws=np.random.default_rng(limits.seed).choice(gains,(limits.resamples,len(gains)))
        lo=float(np.quantile(draws.mean(1),limits.alpha))
    ok=bool(lo is not None and lo>limits.min_gain and candidate.eligible and wins and
            coverage>=limits.min_coverage and losses/wins<=limits.max_losses and
            0<=candidate.cost<=limits.max_cost and candidate.parameters>=0)
    return dict(pass_gate=ok,lower=lo,wins=wins,lost=losses,coverage=coverage)


def choose(base,alternatives,limits,allow_policy=False):
    check(len({a.version for a in [base,*alternatives]})==len(alternatives)+1,"Repeated bundle")
    eligible=[]
    evidence={}
    for i,a in enumerate(alternatives):
        check(a.kind in OPTION_NAMES[1:] and (allow_policy or a.kind!="POLICY"),"Forbidden update")
        stats=compare(base,a,limits)
        evidence[a.version]=stats
        if stats["pass_gate"]:
            eligible.append((-stats["lower"],a.parameters,a.cost,i))
    return (alternatives[min(eligible)[3]] if eligible else base),evidence
