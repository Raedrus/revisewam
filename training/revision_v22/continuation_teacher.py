"""Fit-only positive continuation. The collection intervention is external to this teacher."""
from dataclasses import dataclass
import numpy as np
from training.revision_v2.sensors import tip_pose
from training.revision_v21.events import GAP,OpeningMemory
from .clearance_teacher import step_toward
from .demo_support import check_command
from .contracts import check


@dataclass(frozen=True)
class Instruction:
    action:np.ndarray|None
    event:int
    phase:str


class Continuation:
    """No timer for the collection delay. Only previous accepted requests start the dwell."""
    def __init__(self):
        self.anchor=self.rotation=self.previous=None
        self.opening=OpeningMemory()
        self.sent=self.confirmed=None
        self.index=0
        self.terminal=False
        self.max_rise=0.

    def step(self,q,previous):
        check(not self.terminal and q.shape==previous.shape==(9,) and
              np.isfinite(q).all() and np.isfinite(previous).all(),'Invalid teacher step')
        t=self.index
        self.index+=1
        pos,R,_=tip_pose(q)
        gap=q[7:].sum(dtype=np.float64)
        if self.anchor is None:
            self.anchor,self.rotation=pos.copy(),R.copy()
        else:
            if self.opening.step(self.previous,previous[7:].sum(dtype=np.float64),gap) and self.sent is None:
                self.sent=t-1
            if self.opening.opened_once and self.confirmed is None:self.confirmed=t
        self.previous=gap
        if self.confirmed is None:
            self.max_rise=max(self.max_rise,float(pos[2]-self.anchor[2]))
        abort=None
        if self.confirmed is not None and gap<GAP:abort='reclosure'
        elif self.confirmed is None:
            if self.sent is None and not .016<=gap<.035:abort='lost_hold'
            elif self.max_rise>=.002:abort='closed_ascent'
            elif self.sent is not None and t-self.sent>12:abort='unanswered'
        if abort:
            self.terminal=True
            return Instruction(None,2,abort)
        desired=self.anchor.copy()
        phase='request' if self.sent is None else 'dwell'
        if self.confirmed is not None and t-self.sent>=22:
            phase='withdraw'
            desired[2]=min(.115,pos[2]+.006)
            if pos[2]>=.110:
                self.terminal=True
                phase='finish'
                desired=pos.copy()
        target=step_toward(q,desired,self.rotation,.04)
        check_command(q,target)
        return Instruction(target,int(self.terminal),phase)
