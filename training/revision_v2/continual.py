"""Finite autonomous study engine. No enrollment or simulator access at import.

One independent start per group in this profile. Session IDs, planned evidence
roles, costs and compatibility receipts stay in the coordinator. Model code
gets the sensor packet via the backend's prediction and execution interfaces.
"""
from dataclasses import dataclass,asdict
from typing import Protocol
import math
from .contracts import check,digest,serial,load,publish
from .compatibility import Version,Refresh
from .stream import Stream,restore_snapshot
from .repairs import Limits,Attempt,OPTION_NAMES
from .prospective import Calibration
from .monitor import Prediction
from .feedback import Events


@dataclass(frozen=True)
class Panel:
    new: tuple[str,...]
    protected: tuple[str,...]=()

    @property
    def all(self):
        return self.new+self.protected


@dataclass(frozen=True)
class Budget:
    fit: tuple[str,...]
    refresh: tuple[str,...]
    select: Panel
    verify: Panel


@dataclass(frozen=True)
class Program:
    initial: str
    study: str
    policy: str
    judge: str
    authorization: str
    controls: tuple[str,...]
    blocks: tuple[tuple[str,...],...]
    rounds: tuple[Budget,...]
    max_updates: int
    max_interactions: int
    limits: Limits

    def validate(self,forbidden):
        check(self.study in ("C1","C2") and self.initial and self.judge and self.policy and
              self.authorization and self.max_updates>0 and self.rounds and self.blocks,"Incomplete profile")
        arms=set(self.controls)
        check(len(arms)==len(self.controls) and "KEEP" not in arms and
              arms<=set(OPTION_NAMES) and {"FORECAST","SCORE","DYNAMICS"}<=arms,
              "Incomplete common alternatives")
        check(("POLICY" in arms)==(self.study=="C2"),"Motor changes belong to a separate study")
        lim=self.limits
        check(0<lim.alpha<1 and 0<lim.min_coverage<=1 and lim.min_draws>=2 and
              0<=lim.min_gain<1 and 0<=lim.max_losses<=1 and lim.max_cost>0 and lim.resamples>0,
              "Invalid bounds")
        groups=[]
        for b in self.blocks:
            check(b and len(b)==len(self.blocks[0]),"Partial monitor block")
            groups.extend(b)
        cost=len(groups)
        for r in self.rounds:
            check(r.fit and (self.study=="C1" or r.refresh),"Missing fit or refresh")
            groups.extend(r.fit+r.refresh+r.select.all+r.verify.all)
            check(min(len(x) for p in (r.select,r.verify) for x in (p.new,p.protected))>=lim.min_draws,
                  "Insufficient registered evaluation")
            cost+=len(r.fit)+len(r.refresh)+(len(arms)+1)*len(r.select.all)+2*len(r.verify.all)
        check(len(groups)==len(set(groups)) and all(type(g) is str and g for g in groups)
               and not set(groups)&set(forbidden),"Reserved or reused family")
        check(cost<=self.max_interactions,"Insufficient worst-case budget")
        return frozenset(groups)


@dataclass(frozen=True)
class Measured:
    key: str
    after: int
    issued: str
    judge: str
    observed: Events
    dynamics: float | None
    forecast: float | None
    execution: float | None


@dataclass(frozen=True)
class Fork:
    kind: str
    parent: str
    version: Version | None
    fit: tuple[str,...]
    refresh: tuple[str,...]
    evidence: Refresh | None
    updates: int
    parameters: int
    reason: str


class Backend(Protocol):
    """The study must supply a qualified, version-bound execution service."""
    def reference(self,parent: Version) -> Calibration | None: ...
    def predict(self,parent: Version,group: str) -> Prediction: ...
    def execute(self,parent: Version,prediction: Prediction) -> Measured: ...
    def provision(self,parent: Version,fit: tuple,refresh: tuple) -> str: ...
    def fit(self,parent: Version,kind: str,source: str,updates: int) -> Fork: ...
    def evaluate(self,parent: Version,version: Version,kind: str,panel: Panel,phase: str) -> Attempt: ...


class RevisionLoop:
    """First-run coordinator. Interrupted work remains spent. Never reissue on recovery."""
    def __init__(self,folder,program,forbidden):
        self.stream=Stream(folder)
        self.p=program
        self.groups=program.validate(forbidden)
        self.held=set(forbidden)
        self.prior_references=set()
        self.last=-1
        self.artifacts=self.stream.root/"evidence"

    def store(self,name,obj):
        p=self.artifacts/(name+".json")
        publish(p,obj)
        return digest(p)

    def block(self,api,parent,idx,history,ref):
        check(type(ref) is Calibration and not ref.prohibited&(self.groups|self.held),"Reference overlap")
        groups=self.p.blocks[idx]
        check(ref.block==len(groups),"Reference block mismatch")
        self.stream.reserve("MONITOR",groups,len(groups))
        monitor=None
        for i,group in enumerate(groups):
            pred=api.predict(parent,group)
            check(type(pred) is Prediction and pred.key==group and pred.tick>self.last,"Out of order")
            if monitor is None:
                monitor=ref.new(parent.id,self.p.policy,groups,pred.tick)
            monitor.issue(pred)
            prefix=f"{idx:05d}-{i:05d}"
            commit=self.store(prefix+"-prediction",asdict(pred))
            outcome=api.execute(parent,pred)
            check(type(outcome) is Measured and outcome.judge==self.p.judge,"Unqualified feedback")
            signals=monitor.observe(outcome.key,outcome.after,outcome.issued,outcome.observed,
                    dynamics=outcome.dynamics,forecast=outcome.forecast,execution=outcome.execution)
            self.last=outcome.after
            self.store(prefix+"-feedback",dict(commit=commit,observed=asdict(outcome)))
        check(signals is not None,"Incomplete feedback block")
        return self.stream.alarm(signals)

    def alternatives(self,api,parent,index,r):
        self.stream.reserve("FIT",r.fit+r.refresh,len(r.fit+r.refresh))
        source=api.provision(parent,r.fit,r.refresh)
        check(type(source) is str and len(source)==64,"Missing common packet digest")
        pool=[]
        records=[]
        for kind in self.p.controls:
            trial=api.fit(parent,kind,source,self.p.max_updates)
            check(type(trial) is Fork and trial.parent==parent.id and trial.kind==kind and trial.reason and
                  0<=trial.updates<=self.p.max_updates and trial.parameters>=0,"Unregistered fit")
            check(set(trial.fit)<=set(r.fit) and set(trial.refresh)<=set(r.refresh),"Outside allocated fit")
            records.append(dict(kind=kind,version=trial.version.id if trial.version else None,
                updates=trial.updates,parameters=trial.parameters,reason=trial.reason,
                fit=trial.fit,refresh=trial.refresh))
            if trial.version is not None:
                check(trial.fit,"No eligible fit data")
                pool.append(trial)
        self.store(f"round-{index}-competition",dict(parent=parent.id,source=source,options=records))
        self.stream.seal([(c.kind,c.version,c.evidence,c.fit,c.refresh) for c in pool])
        return pool

    def panel(self,api,parent,index,phase,panel,options):
        arms=[("KEEP",parent,0),*((c.kind,c.version,c.parameters) for c in options)]
        self.stream.reserve(phase,panel.all,len(arms)*len(panel.all))
        results=[]
        for i,(kind,version,parameters) in enumerate(arms):
            check(restore_snapshot(self.stream.root,version.id).id==version.id,"Unsealed version")
            x=api.evaluate(parent,version,kind,panel,phase)
            check(type(x) is Attempt and (x.parent,x.version,x.kind)==(parent.id,version.id,kind)
                  and x.parameters==parameters and type(x.eligible) is bool and
                  0<=x.cost<=self.p.limits.max_cost,"Unexpected comparison")
            check(len(x.rows)==len(panel.all) and {r.group for r in x.rows}==set(panel.all)
                  and all(r.protected==(r.group in panel.protected) for r in x.rows),
                  "Missing case or change to protection assignment")
            self.store(f"round-{index}-{phase}-{i}",asdict(x))
            results.append(x)
        if phase=="SELECT":
            return self.stream.select(results[0],results[1:])
        check(phase=="VERIFY" and len(results)==2,"Only selected alternative can be verified")
        return self.stream.verify(*results)

    def run(self,api):
        before=self.stream.read(required=False)
        check(before[0] is None,"Started study cannot restart")
        s=self.stream
        p=self.p
        parent=restore_snapshot(s.root,p.initial)
        self.store("program",dict(plan=asdict(p),excluded=sorted(self.held)))
        state=s.create(parent,p.study=="C2",p.limits,p.max_interactions,len(p.rounds))
        ref=None
        reason="monitor horizon"
        for i,group in enumerate(p.blocks):
            if state["round"]>=len(p.rounds):
                reason="revision cap"
                break
            if parent.id!=state["active"]:
                parent=restore_snapshot(s.root,state["active"])
                ref=None
            if ref is None:
                ref=api.reference(parent)
                if ref is None:
                    reason="no compatible reference"
                    break
                check(ref.model==parent.id and ref.policy==p.policy and ref.prohibited
                       and not self.prior_references.intersection(ref.prohibited),"Stale reference")
                self.prior_references.update(ref.prohibited)
                self.store(f"calibration-{i}",asdict(ref)|dict(prohibited=sorted(ref.prohibited)))
            state=self.block(api,parent,i,state,ref)
            if state["phase"]=="MONITOR":
                continue
            idx=state["round"]-1
            r=p.rounds[idx]
            pool=self.alternatives(api,parent,idx,r)
            if not pool:
                state=s.read()[0]
                continue
            state=self.panel(api,parent,idx,"SELECT",r.select,pool)
            if state["chosen"] is not None:
                chosen=next(c for c in pool if c.version.id==state["chosen"])
                state=self.panel(api,parent,idx,"VERIFY",r.verify,[chosen])
        final=s.freeze()
        artifacts={q.name:digest(q) for q in sorted(self.artifacts.glob("*.json"))}
        self.store("close",dict(reason=reason,journal=s.read()[2],state=final,artifacts=artifacts))
        return final
