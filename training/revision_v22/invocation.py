"""One learned actor bank. Imagined options get private histories and no write path."""
from copy import copy,deepcopy
from dataclasses import dataclass
import numpy as np
import torch
from training.revision_v2.contracts import check,digest,serial,ControlV2,DEST
from training.revision_v2.policy import pack,unpack
from training.revision_v2.sensors import images,pickup_frame
from training.revision_v2.features import wrist_points
from training.revision_v2.control_data import grasp_goal
from training.revision_v21.invocation import Invocation,START,SWITCH,CONTINUE,Clock,WIDTH
from training.revision_v21.rollout import State21
from training.revision_v21.events import GAP
from .motor import CarryGoal,GOAL
from .events import SKILLS


def fork(source):
    # Actor parameters and the frozen backbone are the only shared objects.
    child=copy(source)
    child.clock=deepcopy(source.clock)
    child.actors=[list(row) for row in source.actors]
    if isinstance(source.actors[1][0],CarryGoal):
        child.actors[1][0]=copy(source.actors[1][0])
    if source.clock.last is not None:
        child.opening=copy(source.opening)
        for name in ('context','goal','view'):
            setattr(child,name,getattr(source,name).clone())
        child.h=[h.clone() for h in source.h]
        child.initial=source.initial.copy()
    return child


def request(o,option,ledger,bank):
    check(ledger.veto(option,o.tick==o.exposure) is None,'Ineligible motor preview')
    stage=SKILLS.index(option.skill)
    mode=CONTINUE if option.resume else (SWITCH if sum(ledger.issued) else START)
    if mode==CONTINUE:
        check(bank.clock.last is not None and stage==bank.clock.last.stage,'Wrong ongoing skill')
        pixel=bank.clock.pixel.copy()
        goal=bank.clock.last.goal.copy()
    else:
        pixel=wrist_points(o.wrist)
        if stage==0:
            xyz,axis=pickup_frame(o.workspace,o.wrist,o.history[-1])
            goal=grasp_goal(dict(tab_xyz=xyz,tab_axis=axis),option.intent)
        else:
            goal=np.array(DEST,np.float32)
    a,b=((0,1),(1,2),(3,2))[stage]
    frame=images(o.workspace,o.wrist)
    return ControlV2(o.history,o.previous,frame[b],frame[a],o.tick,o.exposure,stage,goal),pixel,mode


def set_carry(bank,p,mode,extra):
    check(len(extra)==2 and np.isfinite(extra).all(),'Nonfinite offset')
    actor=bank.actors[1][0]
    if p.stage!=1 or not isinstance(actor,CarryGoal):
        check(tuple(extra)==(0.,0.),'Unauthorized motor correction')
        return
    if mode==CONTINUE:
        check(tuple(extra)==actor.offset,'CARRY correction changed')
    else:
        check(abs(extra[0])/2+abs(extra[1])/4<=1.000001,'Outside response support')
        actor.set_goal(*extra)


def execute(bank,p,pixels,mode,extra):
    # Copy through the physical wire even on in-process calls. No alias to controller arrays.
    payload=pack(p,pixels)
    packet,entry=unpack(payload)
    encoded=GOAL.pack(*extra)
    set_carry(bank,packet,mode,GOAL.unpack(encoded))
    raw=bank.run(packet,entry,mode)
    check(raw.shape==(WIDTH,) and np.isfinite(raw).all(),'Corrupt policy output')
    return raw,digest(bytes([mode])+encoded+payload)


@dataclass(frozen=True,slots=True)
class Preview:
    actors:tuple
    state:State21
    wire:str
    proposal:str


class Snapshot:
    """A preview can neither issue motion nor advance the bank used for execution."""
    def __init__(self,invocation,dipped):
        self.bank=fork(invocation)
        self.dipped=dipped

    @torch.inference_mode()
    def predict(self,p,pixel,mode,belief,extra=(0.,0.)):
        bank=fork(self.bank)
        prior=bank.clock.severe if mode==CONTINUE else 0
        raw,key=execute(bank,p,pixel,mode,extra)
        actors=tuple(bank.actors[p.stage])
        device=bank.context.device
        def input_tensor(x):return torch.tensor(x,dtype=torch.float32,device=device)
        def count(x):return torch.tensor([x],dtype=torch.long,device=device)
        summary=input_tensor(raw[88:88+64*len(actors)]).reshape(1,len(actors),64)
        check(all(torch.equal(summary[:,i,:40],h[0]) for i,h in enumerate(bank.h)),
              'Hidden member mismatch')
        mem=bank.opening
        dips=self.dipped if mode==CONTINUE and p.stage==2 else False
        if p.stage==2 and mode==CONTINUE:
            before,after=p.q[-2:,7:].sum(1,dtype=np.float64)
            dips|=bool(self.bank.opening.opened_once and before>=GAP>after)
        flags=torch.tensor([[mem.closed_seen,mem.request_pending,mem.opened_once,dips]],device=device)
        ok=torch.ones(1,dtype=torch.bool,device=device)
        state=State21(p.stage,summary,input_tensor(p.q)[None],input_tensor(p.previous)[None],
                      count(p.tick-p.observed),count(p.tick%3),bank.view.clone(),bank.context.clone(),
                      bank.goal.clone(),flags,count(prior),ok,~ok,belief.detach().clone())
        return Preview(actors,state,key,digest(raw.tobytes()))


class Bank:
    """One instance per attempt inside the isolated model process."""
    def __init__(self,base,weights,*,correction=False):
        self.live=Invocation(base,weights)
        if correction:
            self.live.actors[1][0]=CarryGoal(self.live.actors[1][0])
        self.correction=correction
        self.dipped=False
        self.invalid=False
        self.identity=digest(serial([digest(base/'bundle.json'),digest(weights/'bundle.json'),
                                     'P1','two-axis' if correction else 'baseline']))

    def snapshot(self):
        check(not self.invalid,'Attempt closed')
        return Snapshot(self.live,self.dipped)

    @torch.inference_mode()
    def predict(self,p,pixels,mode,extra=(0.,0.)):
        check(not self.invalid,'Attempt closed')
        self.invalid=True
        check((self.live.clock.last is None)==(mode==START),'Cannot rewind a motor attempt')
        if p.stage==2 and mode==CONTINUE and self.live.opening.opened_once:
            before,after=p.q[-2:,7:].sum(1,dtype=np.float64)
            self.dipped|=bool(before>=GAP>after)
        out=execute(self.live,p,pixels,mode,extra)
        self.invalid=self.live.clock.blocked
        return out
