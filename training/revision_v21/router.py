"""Consequence-based choice and single-dispatch attempt ledger.

The deployment adapter must supply a calibrated model of successors and a
sealed ability check for each proposed invocation. No ordered skill fallback.
"""
from dataclasses import dataclass,replace,asdict
import time
import math
import numpy as np
from training.revision_v2.contracts import TICKS,PickupV2,check,digest,serial,publish,array
from training.revision_v2.actuator import dispatch,event

SKILLS=("GRASP","CARRY","PLACE")


@dataclass(frozen=True,slots=True)
class Option:
    skill: str
    intent: tuple | None=None
    resume: bool=False

    def __post_init__(self):
        check(self.skill in SKILLS and (self.intent is not None)==(self.skill=="GRASP"),"Invalid option")
        if self.intent is not None:
            PickupV2(*self.intent)

    @property
    def index(self):
        return SKILLS.index(self.skill)


@dataclass(frozen=True,slots=True)
class Attempt:
    decisions: int
    active: Option | None=None
    issued: tuple=(0,0,0)
    released: bool=False
    failed: bool=False
    terminal: bool=False
    consecutive: int=0

    def permits(self,o):
        check(type(o) is Option,"Unrecognized policy")
        i=o.index
        if self.failed or self.terminal or self.decisions<=0 or self.issued[i]>=TICKS[i]:
            return False
        if o.resume:
            return self.active is not None and (self.active.skill,self.active.intent)==(o.skill,o.intent)
        # Continue PLACE withdrawal if already open. Starting a new attempt
        # after release, or re-entering an abandoned skill, is forbidden.
        return not self.issued[i] and not self.released


@dataclass(frozen=True,slots=True)
class Future:
    """Transition branches must be exclusive, with PLACE already marginalized."""
    p_fail: float
    p_place: float
    p_continue: float
    seat: float
    successor: object
    uncertainty: float=0.
    cost: float=0.

    def __post_init__(self):
        ps=(self.p_fail,self.p_place,self.p_continue)
        check(min(ps)>=0 and abs(sum(ps)-1.)<=1e-6 and 0<=self.seat<=1 and
              all(math.isfinite(v) and v>=0 for v in (self.uncertainty,self.cost)),"Invalid predicted consequences")
        check(self.successor is not None or self.p_continue==0,"Missing continuation")


@dataclass(frozen=True,slots=True)
class Decision21:
    observation: str
    actor_bundle: str
    attempt: Attempt
    options: tuple
    available: tuple
    reasons: tuple
    scores: tuple
    branches: tuple
    pick: int | None
    outcome: str
    tick_ns: int


def evaluate(futures,continuation,risk=0.,price=0.):
    check(futures and min(risk,price)>=0 and len(continuation)==len(futures),"Missing outcomes")
    values=[]
    for f,v in zip(futures,continuation,strict=True):
        check(type(f) is Future and 0<=v<=1,"Invalid continuation value")
        values.append(f.p_place*f.seat+f.p_continue*v-risk*f.uncertainty-price*f.cost)
    return float(np.mean(values))


def decide(belief,attempt,options,support,imagine,value,observation,bundle,risk=0.,price=0.):
    """Callbacks see the same causal evidence. Only successor belief enters value."""
    check(len(options)==len(set(options)) and len(observation)==len(bundle)==64,"Missing decision context")
    reason=[]
    scores=[]
    branches=[]
    for o in options:
        refused=None if attempt.permits(o) else "attempt_limit"
        if refused is None:
            refused=support(belief,o)
            check(refused is None or isinstance(refused,str) and refused,"Invalid veto")
        reason.append(refused)
        if refused is not None:
            scores.append(None)
            branches.append(None)
            continue
        forecasts=imagine(belief,o)
        remaining=attempt.decisions-1
        future=[float(value(f.successor,remaining)) if remaining and f.p_continue>0 else 0. for f in forecasts]
        scores.append(evaluate(forecasts,future,risk,price))
        branches.append([dict(p_fail=f.p_fail,p_place=f.p_place,p_continue=f.p_continue,seat=f.seat,
                              cost=f.cost,uncertainty=f.uncertainty,value=v) for f,v in zip(forecasts,future)])
    usable=[k for k,v in enumerate(scores) if v is not None and v>0.]
    pick=max(usable,key=lambda k:scores[k]) if usable else None
    outcome=("STOP" if attempt.terminal or attempt.failed or attempt.decisions<=0 else
             "ABSTAIN" if pick is None else options[pick].skill)
    return Decision21(observation,bundle,attempt,tuple(options),tuple(r is None for r in reason),
                      tuple(reason),tuple(scores),tuple(branches),pick,outcome,time.monotonic_ns())


class Dispatcher:
    """The arbiter can veto a model choice. It cannot supply another actor."""
    def __init__(self,folder,bundle,attempt):
        self.folder=folder
        self.attempt=attempt
        self.bundle=bundle
        self.index=0
        self.memory=None
        self.waiting=False
        self.closed=False

    def issue(self,decision,observed_digest,q,actor_step):
        check(not self.closed and not self.waiting and decision.attempt==self.attempt and
              decision.observation==observed_digest and decision.actor_bundle==self.bundle,"Stale decision")
        array(q,(9,))
        # Publish before any motor invocation. Opening an occupied record fails.
        publish(self.folder/f"{self.index:04d}-decision.json",asdict(decision))
        self.closed=True
        if decision.pick is None:
            check(decision.outcome in ("STOP","ABSTAIN"),"No action")
            return None
        k=decision.pick
        option=decision.options[k]
        check(self.attempt.permits(option) and decision.available[k] and option.skill==decision.outcome and
              k==max((j for j,v in enumerate(decision.scores) if v is not None and v>0),
                     key=lambda j:decision.scores[j]),"Dispatch outside sealed decision")
        initial=self.memory if option.resume else None
        if option.resume:
            check(initial is not None,"Cannot resume without observed memory")
        row,logits,memory=actor_step(option,initial)
        u=dispatch(q,row)
        finish=event(logits)
        severe=np.abs(q[:7]+row[:7]-u[:7]).max()>.010 or abs(float(row[7]-u[7]))>.005
        prior=self.attempt.consecutive if option.resume else 0
        count=prior+1 if severe else 0
        veto=bool(finish==2 or count>=5)
        publish(self.folder/f"{self.index:04d}-proposal.json",dict(row=row.tolist(),events=logits.tolist(),
                        dispatched=None if veto else u.tolist(),veto=veto))
        counts=list(self.attempt.issued)
        if not veto:
            counts[option.index]+=1
        self.attempt=replace(self.attempt,active=option if finish==0 and not veto else None,
                 issued=tuple(counts),failed=veto,decisions=self.attempt.decisions-1,consecutive=count)
        self.index+=1
        self.closed=veto
        self.waiting=not veto
        self.memory=memory if not veto and finish==0 else None
        return None if veto else u

    def observe(self,*,released,failed,terminal):
        check(self.waiting and not self.closed,"No action awaiting observation")
        self.waiting=False
        self.attempt=replace(self.attempt,released=self.attempt.released or bool(released),
                             failed=bool(failed),terminal=bool(terminal))
