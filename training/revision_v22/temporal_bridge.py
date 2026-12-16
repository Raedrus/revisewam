"""Candidate PLACE rollout. Extend a predicted endpoint without reading a recorded future.

This module is separate from motor qualification. No simulator, data reader, planner
registration, on-robot writer or trained dynamics are supplied here.
"""
from dataclasses import replace
import torch
from torch import nn
from training.revision_v2.contracts import check,TICKS
from training.revision_v2.sensors import Q_MIN,Q_MAX
from training.revision_v2.state_consistency import pose
from training.revision_v21.bridge import regions
from training.revision_v21.rollout import State21
from .dynamics import Imagination,jump
from .temporal_bank import BranchP1,advance_local,next_condition

CAP=TICKS[2]


class EarlierJoints(nn.Module):
    """Four earlier joint states preceding the standard five. Nine poses give eight speeds."""
    def __init__(self):
        super().__init__()
        self.predict=nn.Sequential(nn.Linear(98,64),nn.SiLU(),nn.Linear(64,36))

    def forward(self,features,duration,region):
        check(features.shape==(1,96) and type(duration) is int and 0<duration<=CAP and
              type(region) is int and region in (0,1),'Invalid predicted gap')
        timing=features.new_tensor([[duration/CAP,region]])
        return self.predict(torch.cat((features,timing),1)).reshape(1,4,9)


class _Decoded:
    """Use one prediction, including a splice of the known prefix, in the existing GRU jump."""
    def __init__(self,state,base,decoded,duration,region):
        self.state,self.base,self.decoded=state,base,decoded
        self.duration,self.region=duration,region

    def __call__(self,state):
        check(state is self.state,'Bridge state changed')
        return self.base

    def decode(self,features,duration,region):
        check(features is self.base['features'] and duration.item()==self.duration and
              region==self.region,'Bridge interval changed')
        return self.decoded


def bound(actors,s):
    check(type(s) is State21 and len(s.q)==1 and s.skill==2 and len(actors)==s.actor.size(1)==3
          and s.valid.all() and not s.done.any() and
          all(type(m) is BranchP1 and m.member==i and not m.training and
              not any(p.requires_grad for p in m.parameters()) and m.condition is not None and
              m.condition is actors[0].condition and m.bound is not None and
              torch.equal(m.bound,s.actor[:,i]) for i,m in enumerate(actors)),
          'Not a frozen, causally bound temporal preview')


def advance_gap(actors,fk,bridge,tail,s,region,duration):
    """Reconstruct only the suffix which falls inside the jump, never overwrite known samples."""
    bound(actors,s)
    check(type(duration) is int and 0<duration<=CAP and type(region) is int and region in (0,1)
          and bridge.skill==2 and type(tail) is EarlierJoints,'Invalid gap or actor')
    base=bridge(s)
    y=bridge.decode(base['features'],s.age.new_tensor([duration]),region)
    predicted=y['joint_history'][:,-min(duration,5):]
    if duration>5:
        before=tail(base['features'],duration,region)[:,-min(duration-5,4):]
        predicted=torch.cat((before,predicted),1)
    check(torch.isfinite(predicted).all(),'Nonfinite predicted motion')
    history=torch.cat((s.history,predicted),1)[:,-5:]
    interval=_Decoded(s,base,dict(y,joint_history=history),duration,region)
    end=jump(actors,fk,interval,s,region,duration)
    lo=predicted.new_tensor([*Q_MIN,0,0])
    hi=predicted.new_tensor([*Q_MAX,.04,.04])
    valid=end.valid & ((lo<=predicted)&(predicted<=hi)).all((1,2))
    if not valid.all():
        return (),replace(end,valid=valid,done=~valid)
    c=actors[0].condition
    # For a long jump the first sample is only the predecessor of the oldest
    # movement. Its speed is unknowable but it has already left the new window.
    if duration>=9:
        c=replace(c,pose=pose(fk,predicted[:,0])[0])
        predicted=predicted[:,1:]
    for q in predicted.unbind(1):
        c=next_condition(c,pose(fk,q),q,end.previous)
    # Only the final prior command enters a decoder. Intermediate steps advance
    # each frozen memory through six predicted observation knots inside jump().
    return tuple(m.for_tick(c,i,end.actor[:,i].detach().clone()) for i,m in enumerate(actors)),end


class TemporalImagination(Imagination):
    """Predict windows from the present. Carry a fresh private actor snapshot through every gap."""
    def __init__(self,blind=False):
        super().__init__(2,blind)
        self.earlier=EarlierJoints()

    def forward(self,actors,fk,state,remaining,*,endpoint_only=False,width=9):
        bound(actors,state)
        check(type(remaining) is int and 0<remaining<=CAP and type(width) is int and width>0,
              'Invalid remaining budget')
        base=self.bridge(state)
        windows=regions(base['times'],[remaining],width)[0]
        imagined=state
        clock=0
        log=[]
        if endpoint_only:
            summary=base['endpoint']
        else:
            for region,lo,hi in windows:
                if imagined.done.any():break
                if lo>clock:
                    actors,imagined=advance_gap(actors,fk,self.bridge,self.earlier,
                                                imagined,region,lo-clock)
                    clock=lo
                for _ in range(lo,hi):
                    if imagined.done.any():break
                    actors,imagined,item=advance_local(actors,fk,self.local,imagined)
                    clock+=1
                    log.append(item)
            signals=torch.cat([base['reach'],imagined.valid[:,None],imagined.done[:,None]],-1)
            summary=self.combine(torch.cat([base['endpoint'],imagined.actor.mean(1),signals],-1))
        return dict(summary=summary,entry=base,final=imagined,windows=windows,ticks=clock,
                    micro=log,invalid=~imagined.valid)
