"""Invocation-aware sensor outcomes. Assignment scope is external to the decision wire."""
from dataclasses import dataclass,asdict
from typing import Literal
import numpy as np
from training.revision_v2.contracts import check
from training.revision_v2.sensors import tip_pose
from training.revision_v2.feedback import lift_ok
from training.revision_v21.events import Event,masked,OpeningMemory,GAP

SKILLS=('GRASP','CARRY','PLACE')


@dataclass(frozen=True,slots=True)
class Invocation:
    skill:str
    start:int
    end:int  # observations indexed after the last accepted command
    exit:Literal['finish','switch','abort','incomplete']
    handoff:bool|None=None

    def __post_init__(self):
        check(self.skill in SKILLS and type(self.start) is type(self.end) is int and
              0<=self.start<=self.end and self.exit in ('finish','switch','abort','incomplete')
              and (self.handoff is None or type(self.handoff) is bool),'Invalid invocation')
        check(self.skill=='PLACE' or self.handoff is None,'Only a PLACE invocation consumes handoff')


@dataclass(frozen=True,slots=True)
class Scope:
    """Frozen evaluation requirement. Later entry must have independent sensor evidence."""
    required:tuple
    entry_valid:bool|None

    def __post_init__(self):
        check(self.required in (SKILLS,SKILLS[1:],SKILLS[2:],()) and
              (self.entry_valid is None or type(self.entry_valid) is bool),'Invalid assigned suffix')


@dataclass(frozen=True,slots=True)
class Outcome:
    scope:Scope
    L:Event
    C:Event
    A:Event
    D:Event
    O:Event
    H:Event
    W:Event
    S:Event
    Y:Event
    visual:str
    place_entry:int|None
    dips:tuple

    def pack(self):
        return asdict(self)


def reduce_events(scope,invocations,q,targets,termination,visual='u',assisted=False):
    """No trial metadata. Only accepted commands, measured responses and qualified RGB call."""
    check(type(scope) is Scope and termination in ('withdrawn','abort','abstain','expired','missing','stop')
          and visual in ('u','m','s') and type(assisted) is bool,'Invalid evidence')
    n=len(targets)
    check(q.shape==(n+1,9) and targets.shape==(n,9) and np.isfinite(q).all() and
          np.isfinite(targets).all(),'Motion packet')
    end=0
    seen={}
    for invocation in invocations:
        check(type(invocation) is Invocation and invocation.start==end and
              invocation.skill not in seen and invocation.end<=n and
              (not seen or (last.exit in ('switch','finish') and last.skill!='PLACE')),
              'Re-entry, non-contiguous or post-terminal motion')
        end=invocation.end
        seen[invocation.skill]=last=invocation
    check(end==n or ('PLACE' in seen and n-end<=45),'Unassigned commands')
    missing=termination=='missing'
    def absent(why):
        return Event(None if missing else False,n,why)
    L=C=A=D=O=H=W=S=masked('outside_suffix')
    dips=()
    if 'GRASP' in scope.required:
        g=seen.get('GRASP')
        L=Event(lift_ok(q[g.end]),g.end,'measured_lift') if g and g.end>g.start else absent('no_grasp')
    if 'CARRY' in scope.required:
        c=seen.get('CARRY')
        C=Event(True,c.start+1,'dispatched') if c and c.end>c.start else absent('no_carry')
    p=seen.get('PLACE')
    if 'PLACE' in scope.required:
        A=Event(p.handoff,p.start,'measured_entry') if p else absent('no_entry')
    if p and A.value is True:
        gaps=q[:,7:].sum(1,dtype=np.float64)
        requests=targets[:,7:].sum(1,dtype=np.float64)
        memory=OpeningMemory()
        request=opened=None
        for i in range(p.start,p.end):
            if memory.step(gaps[i],requests[i],gaps[i+1]) and request is None:
                request=i
            if memory.opened_once and opened is None:
                opened=i+1
        D=Event(True,request,'command') if request is not None else absent('no_request')
        if opened is None:
            uncertain=request is not None or np.any(gaps[p.start+1:p.end+1]>=GAP) or missing
            O=Event(None if uncertain else False,p.end,'unconfirmed' if uncertain else 'withheld')
        else:
            O=Event(True,opened,'measured_gap')
            dips=tuple((np.flatnonzero((gaps[opened:-1]>=GAP)&(gaps[opened+1:]<GAP))+opened+1).tolist())
            settled=(termination=='withdrawn' and p.exit=='finish' and n-p.end==45 and
                     np.all(targets[p.end:]==targets[p.end-1]))
            H=Event(False,dips[0],'dip') if dips else Event(True if settled else None,n,'persistence')
            if assisted or p.exit=='abort' or termination in ('abort','abstain','expired'):
                W=Event(False,n,'aborted_or_assisted')
            elif settled:
                clear=bool(gaps[-1]>=GAP and tip_pose(q[-1])[0][2]>=.09)
                W=Event(clear,n,'clear' if clear else 'uncleared')
            else:
                W=Event(None,n,'incomplete_settlement')
            S=Event({'s':True,'m':False,'u':None}[visual],n,'settled_rgb') if W.value else masked('not_clear')
    needed=[e for e in (L,C,A,O,W,S) if e.eligible]
    if not scope.required:
        Y=masked('terminal_recognition_only')
    elif assisted or termination in ('abort','abstain','expired') or scope.entry_valid is False or any(
            e.value is False for e in needed) or any(i.exit=='abort' for i in invocations):
        Y=Event(False,n,'failure')
    elif (scope.entry_valid is True and tuple(seen)==scope.required and
          S.value is True and all(e.value is True for e in needed)):
        Y=Event(True,n,'whole_task' if scope.required==SKILLS else 'suffix')
    elif tuple(seen)!=scope.required and not missing:
        Y=Event(False,n,'unfulfilled_scope')
    else:
        Y=Event(None,n,'unknown')
    return Outcome(scope,L,C,A,D,O,H,W,S,Y,visual,None if not p else p.start,dips)
