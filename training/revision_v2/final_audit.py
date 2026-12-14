"""One-way analysis of sealed comparisons. No model imports, fitting or launch rights.

This is an analysis library for a future registered suite. It cannot enroll
this development campaign, satisfy a research gate, or open a simulator.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
from collections import defaultdict
from statistics import mean
import math
import numpy as np
from .contracts import check,load,publish,digest,serial


@dataclass(frozen=True)
class Design:
    suite: str
    controls: tuple[str,...]
    target: str
    unit: str
    minimum_units: int
    alpha: float
    draws: int
    seed: int
    margin: float
    max_protected_loss: float
    power_receipt: str
    registry: str
    versions: tuple[tuple[str,str],...]

    def __post_init__(self):
        check(self.suite in ("A","B","C1","C2") and self.unit==
              ("stream" if self.suite.startswith("C") else "draw"),"Independent unit")
        check(self.controls and self.target not in self.controls and len(set(self.controls))==len(self.controls)
              and len(self.versions)==len(self.controls)+1 and
              set(dict(self.versions))=={*self.controls,self.target},"Incomplete intervention family")
        check(self.minimum_units>=2 and 0<self.alpha<1 and self.draws*self.alpha>=2*len(self.controls)
              and 0<=self.margin<1 and 0<=self.max_protected_loss<=1,"Unregistered comparison limits")
        check(self.registry and self.power_receipt and all(v for _,v in self.versions),"Missing preregistration")


@dataclass(frozen=True)
class Committed:
    key: str
    group: str
    case: str
    arm: str
    version: str
    role: str
    protected: bool
    initial: str
    actor: str
    authority: str
    decision: str
    attempt: str
    interaction_budget: int
    charge: int
    issued: int
    reached: int


@dataclass(frozen=True)
class Terminal:
    key: str
    decision: str
    attempt: str
    grade_digest: str
    available: int
    complete_evidence: bool
    physically_seated: bool
    withdrew: bool
    unaided: bool

    @property
    def result(self):
        return int(self.complete_evidence and self.physically_seated and self.withdrew and self.unaided)


def validate(design,rows,roster,forbidden):
    check(rows and len(rows)==len(roster)==len({x.key for x in rows}),"Missing or repeated confirmation")
    arms=dict(design.versions)
    grouped=defaultdict(dict)
    ownership={}
    for r in rows:
        check(type(r) is Committed and r.role=="confirm" and r.group not in forbidden and
              r.arm in arms and r.version==arms[r.arm],"Unregistered or stale evaluation record")
        check(r.key in roster and tuple(roster[r.key])==(r.group,r.case,r.arm,r.protected)
              and type(r.protected) is bool,"Changed design")
        check(0<=r.charge<=r.interaction_budget and r.issued<r.reached and
              r.initial and r.authority and r.actor and r.decision and r.attempt,"Missing precommit")
        panel=grouped[(r.group,r.case,r.protected)]
        check(r.arm not in panel,"Repeated comparison unit")
        panel[r.arm]=r
        # A whole stream can contain both protected and new cases. Fixed studies
        # use disjoint draw families for the two populations.
        if design.unit=="draw":
            check(ownership.setdefault(r.group,r.protected)==r.protected,"Overlapping populations")
    for items in grouped.values():
        check(set(items)==set(arms),"Missing control arm")
        for k in ("initial","authority","interaction_budget"):
            check(len({getattr(x,k) for x in items.values()})==1,"Unmatched "+k)
        if design.suite!="C2":
            check(len({x.actor for x in items.values()})==1,"Different motor authority")
    for p in (False,True):
        check(len({g for g,k,y in grouped if y==p})>=design.minimum_units,"Underpowered family")
    return grouped


def compare(design,grouped,terminal):
    result={}
    for control in design.controls:
        rows=defaultdict(list)
        for (g,case,protected),p in grouped.items():
            a=terminal[p[design.target].key]
            b=terminal[p[control].key]
            rows[g,protected].append((a.result,b.result,a.complete_evidence and b.complete_evidence))
        groups=sorted(g for g,p in rows if not p)
        new=[v for g in groups for v in rows[g,False]]
        old=[v for (g,p),vs in rows.items() if p for v in vs]
        diff=np.asarray([mean(x-y for x,y,ok in rows[g,False]) for g in groups])
        rng=np.random.default_rng(design.seed)
        # Draw IDs are shared by all contrasts. Each contrast keeps within-unit pairing.
        samples=[]
        for n in range(0,design.draws,2048):
            ii=rng.integers(0,len(groups),size=(min(2048,design.draws-n),len(groups)))
            samples.append(diff[ii].mean(1))
        tail=design.alpha/(2*len(design.controls))
        lower,upper=np.quantile(np.concatenate(samples),[tail,1-tail])
        lost=sum(y and not x for x,y,ok in old)
        previous=sum(y for x,y,ok in old)
        rate=lost/previous if previous else None
        faults=sum(not ok for x,y,ok in new+old)
        by_arm=lambda u:dict(n=len(u),target=sum(x for x,y,ok in u),comparator=sum(y for x,y,ok in u),
            gain=sum(x>y for x,y,ok in u),loss=sum(x<y for x,y,ok in u),tie=sum(x==y for x,y,ok in u))
        result[control]=dict(new=by_arm(new),protected=by_arm(old),independent_units=len(groups),
           paired_change=float(diff.mean()),interval=[float(lower),float(upper)],old_wins_lost=lost,
           protected_loss_fraction=rate,missing_pairs=faults,
           meets_numerical_rule=bool(not faults and rate is not None and rate<=design.max_protected_loss
                                      and lower>design.margin))
    return result


def audit_once(destination,design,committed,roster,forbidden,grade_loader):
    """Lock the analysis before reading grades. A fault remains spent at this path."""
    dest=Path(destination)
    cells=validate(design,committed,roster,forbidden)
    header=dict(design=asdict(design),roster=digest(serial(roster)),
                decisions=digest(serial([asdict(r) for r in committed])))
    publish(dest/"opened.json",header)
    grades=tuple(grade_loader())
    by_key={x.key:x for x in grades}
    check(len(grades)==len(by_key)==len(committed) and set(by_key)==set(roster),"Incomplete grading ledger")
    for r in committed:
        t=by_key[r.key]
        check(type(t) is Terminal and t.available>=r.reached and t.grade_digest and
            (r.decision,r.attempt)==(t.decision,t.attempt) and all(type(x) is bool for x in
            (t.complete_evidence,t.physically_seated,t.withdrew,t.unaided)),"Grade or issue mismatch")
        check(t.complete_evidence or not t.physically_seated,"A missing terminal cannot pass")
    comparisons=compare(design,cells,by_key)
    summary=dict(opened=digest(dest/"opened.json"),grades=digest(serial([asdict(t) for t in grades])),
               family="Bonferroni-adjusted paired percentile bootstrap",unit=design.unit,
               controls=comparisons,numerical_only=True)
    publish(dest/"closed.json",summary)
    return summary


@dataclass(frozen=True)
class Opportunity:
    stream: str
    clock: int
    change: int | None
    alarm: int | None
    choice: str
    committed: str
    fractions: dict
    interactions: int


def retrospective(rows):
    """Report opportunity regret on an evaluator-only bank. Never route on the hidden shift."""
    check(rows and len({r.stream for r in rows})==len(rows),"One summary per independent stream")
    per_stream=[]
    for r in rows:
        check(type(r) is Opportunity and r.clock>0 and r.interactions>=0 and
              all(t is None or 0<=t<=r.clock for t in (r.alarm,r.change)),"Stream clock")
        check({"KEEP",r.choice,r.committed}<=set(r.fractions) and r.committed in ("KEEP",r.choice)
              and all(0<=x<=1 for x in r.fractions.values()),"Invalid hindsight family")
        best=max(r.fractions.values())
        baseline=r.fractions["KEEP"]
        valid=r.change is not None and r.alarm is not None and r.alarm>=r.change
        per_stream.append(dict(stream=r.stream,clean=r.change is None,
            alarm_before_shift=r.alarm is not None and (r.change is None or r.alarm<r.change),
            detected=valid,delay=r.alarm-r.change if valid else None,
            censored_at=r.clock-r.change if not valid and r.change is not None else None,
            keep_optimal=best==baseline,regret=best-r.fractions[r.choice],
            committed_regret=best-r.fractions[r.committed],
            missed_useful_change=r.committed=="KEEP" and best>baseline,
            unnecessary_commit=r.committed!="KEEP" and r.fractions[r.committed]<=baseline,
            recovered=r.fractions[r.committed]-baseline,interactions=r.interactions))
    clean=[v for v in per_stream if v["clean"]]
    return dict(streams=per_stream,clean_count=len(clean),
           clean_false_alarms=sum(v["alarm_before_shift"] for v in clean),
           average_regret=mean(v["regret"] for v in per_stream),
           interactions=sum(v["interactions"] for v in per_stream))

