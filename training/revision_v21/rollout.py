"""Closed-loop imagination with the actual frozen recurrent actors.

An absorbing branch leaves its last state untouched. Differentiation follows
the realized branch through continuous operations only. Actor aborts and
clamp vetoes never consume a fictitious action.
"""
from dataclasses import dataclass,replace
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from training.revision_v2.sensors import Q_MIN,Q_MAX
from training.revision_v2.actuator import imagine
from training.revision_v2.state_consistency import pose
from training.world_model.models_v2 import PandaFK,GOAL,mlp
from .actors import PlaceActor21,decode_jaw
from .events import GAP


@dataclass(frozen=True,slots=True)
class State21:
    skill: int
    actor: torch.Tensor        # B x members x 64. Preserve each GRU independently.
    history: torch.Tensor      # B x 5 x 9
    previous: torch.Tensor     # B x 9, actually applied
    age: torch.Tensor          # ticks since last exposure
    phase: torch.Tensor        # global periodic refresh clock, mod 3
    visual: torch.Tensor       # fixed feature since latest exposure
    context: torch.Tensor      # measured invocation pose and target
    goal: torch.Tensor
    flags: torch.Tensor        # observed closed, pending, confirmed, dipped
    severe: torch.Tensor
    valid: torch.Tensor
    done: torch.Tensor
    router: torch.Tensor

    def __post_init__(self):
        n=len(self.history)
        check(self.skill in (0,1,2) and self.actor.ndim==3 and self.actor.shape[1] in (1,3)
              and self.actor.shape[::2]==(n,64),"Invalid actor bank")
        for x,shape in ((self.history,(n,5,9)),(self.previous,(n,9)),(self.visual,(n,24)),
            (self.context,(n,8)),(self.goal,(n,GOAL[self.skill])),(self.router,(n,64))):
            check(x.shape==shape,"Missing imagination inputs")
        for x in (self.age,self.phase,self.valid,self.done,self.severe):
            check(x.shape==(n,),"Missing clock, guard or exit state")
        check(self.flags.shape==(n,4) and all(x.dtype==torch.bool for x in (self.flags,self.valid,self.done)),
             "Invalid event counters")
        check(((self.age>=0)&(self.age<3)&(self.phase>=0)&(self.phase<3)).all(),"Invalid exposure clock")

    @property
    def q(self):
        return self.history[:,-1]

    def inputs(self):
        return torch.cat((self.actor.mean(1),self.q,self.previous,self.age[:,None].to(self.q),
                     self.visual,self.flags.to(self.q),self.severe[:,None].to(self.q),self.goal),1)


class ActionDynamics21(nn.Module):
    def __init__(self,skill,blind=False):
        super().__init__()
        self.skill,self.blind=skill,blind
        self.model=mlp(83+24+4+1+9+GOAL[skill],36)
        self.register_buffer("scale",torch.tensor([.025]*7+[.003]*2))

    def forward(self,state,applied):
        check(self.skill==state.skill and applied.shape==state.q.shape,"Command mismatch")
        cmd=(applied-state.q) if not self.blind else torch.zeros_like(applied)
        pred=self.model(torch.cat([state.inputs(),cmd/self.scale],1))
        dq,dv,event=pred.split([9,24,3],1)
        return dq*self.scale,dv,event


def proposal(actors,fk,s):
    check(len(actors)==s.actor.shape[1] and all(a.skill==s.skill and not a.training and
                 not any(p.requires_grad for p in a.parameters()) for a in actors),"Use exact frozen actors")
    inv=fk(s.q)[1]
    outputs=[m.decode(s.actor[:,i],s.goal,inv) for i,m in enumerate(actors)]
    cmd=torch.stack([x[0][:,0] for x in outputs]).mean(0)
    events=torch.stack([x[1][:,0] for x in outputs]).mean(0)
    modes=None
    if len(outputs[0])==3 and outputs[0][2] is not None:
        modes=torch.stack([x[2][:,0] for x in outputs]).mean(0)
        cmd=torch.cat([cmd[:,:7],decode_jaw(modes)[:,None]],1)
    return cmd,events,modes


def guard(q,command,events,prior):
    applied=imagine(q,command)
    arm=(q[:,:7]+command[:,:7]-applied[:,:7]).abs().amax(-1)
    jaw=(command[:,7]-applied[:,7]).abs()
    severe=torch.where((arm>.010)|(jaw>.005),prior+1,0)
    code=2-events.flip(-1).argmax(-1)
    veto=(code==2)|(severe>=5)
    return applied,code,severe,veto


def next_flags(flags,before,applied,after):
    a,b,c,d=flags.unbind(-1)
    g,h,u=[x[:,7:].double().sum(-1) for x in (before,after,applied)]
    a=a|(g<GAP)
    b=b|((g<GAP)&(u>=GAP))
    opened=a&b&(h>=GAP)
    return torch.stack((a,b&~opened,c|opened,d|(c&(g>=GAP)&(h<GAP))),1)


def observe(actors,fk,s,q,u,v,age,flags,new=False):
    xyz=pose(fk,q)
    last=pose(fk,s.q)
    inputs=[q,u,xyz,torch.zeros_like(xyz) if new else xyz-last,
            q-(s.history[:,-2] if new else s.q),age.to(q),v,s.context]
    z=[t[:,None] for t in inputs]
    result=[]
    for i,m in enumerate(actors):
        args=(*z,flags[:,2,None].to(q)) if isinstance(m,PlaceActor21) else tuple(z)
        h=None if new else s.actor[:,i,:40].contiguous()[None]
        out,_=m.observe(*args,hidden=h)
        result.append(out[:,0])
    return torch.stack(result,1)


def new_invocation(actors,fk,history,previous,visual,context,goal,phase,valid,router):
    # Supply the new skill's freshly observed or independently predicted
    # feature and context. No subtraction across encoder coordinate systems.
    n=len(history)
    zero=torch.zeros(n,device=history.device,dtype=torch.long)
    flags=torch.zeros(n,4,device=history.device,dtype=torch.bool)
    state=State21(actors[0].skill,history.new_zeros(n,len(actors),64),history,previous,
                  zero,phase,visual,context,goal,flags,zero,valid,zero.bool(),router)
    return replace(state,actor=observe(actors,fk,state,state.q,previous,visual,zero,flags,new=True))


def choose(mask,x,y):
    return torch.where(mask.view(-1,*([1]*(x.ndim-1))),x,y)


def step(actors,fk,dynamics,s,force_refresh=None,recorded=None):
    cmd,event,modes=proposal(actors,fk,s)
    u,code,severe,veto=guard(s.q,cmd,event,s.severe)
    live=s.valid&~s.done
    if recorded is not None:
        # Factual open-loop training consumes accepted actions only.
        check(recorded.shape==u.shape and not recorded.requires_grad,"Invalid measured actions")
        u=recorded
        veto=torch.zeros_like(veto)
        code=torch.zeros_like(code)
        severe=s.severe
    apply=live&~veto
    dq,dv,exit_logits=dynamics(s,u)
    raw=s.q+dq
    lower=torch.cat((raw.new_tensor(Q_MIN),raw.new_zeros(2)))
    upper=torch.cat((raw.new_tensor(Q_MAX),raw.new_full((2,),.04)))
    finite=torch.isfinite(raw).all(-1)&torch.isfinite(dv).all(-1)&torch.isfinite(exit_logits).all(-1)
    outside=(~finite)|((raw<lower)|(raw>upper)).any(-1)
    q=raw.nan_to_num().clamp(lower,upper)
    phase=(s.phase+1)%3
    refresh=(phase==0)|(code==1)
    if force_refresh is not None:
        check(force_refresh.dtype==torch.bool and refresh.shape==force_refresh.shape,"Bad refresh")
        refresh=refresh|force_refresh
    age=torch.where(refresh,0,s.age+1)
    v=choose(refresh,s.visual+dv.nan_to_num(),s.visual)
    flags=next_flags(s.flags,s.q,u,q) if s.skill==2 else s.flags
    updated=observe(actors,fk,s,q,u,v,age,flags)
    hist=torch.cat([s.history[:,1:],q[:,None]],1)
    state=replace(s,actor=choose(apply,updated,s.actor),history=choose(apply,hist,s.history),
        previous=choose(apply,u,s.previous),visual=choose(apply,v,s.visual),age=choose(apply,age,s.age),
        phase=choose(apply,phase,s.phase),severe=choose(live,severe,s.severe),flags=choose(apply,flags,s.flags),
        valid=s.valid&~(live&(veto|outside)),done=s.done|(live&(veto|outside|(code==1))))
    return state,dict(proposal=cmd,events=event,modes=modes,raw_q=raw,applied=u,issued=apply,
             veto=live&veto,refresh=refresh&apply,excursion=outside&apply,exit_logits=exit_logits,
             gap=state.q[:,7:].sum(-1),pose=pose(fk,state.q))


def factual_prefix(actions,recorded,issued):
    check(actions.shape==recorded.shape and actions.shape[-1]==9 and actions.shape[:-1]==issued.shape,
          "Alignment mismatch")
    tolerance=actions.new_tensor([.0001]*7+[.00002]*2)
    agree=((actions-recorded).abs()<=tolerance).all(-1)&issued
    return agree.long().cumprod(-1).bool()


def losses(trace,q_target,visual_target,exit_class,matched,refresh):
    """Matched masks cover prior action agreement including the current transition."""
    raw=torch.stack([x["raw_q"] for _,x in trace],1)
    view=torch.stack([s.visual for s,_ in trace],1)
    logits=torch.stack([x["exit_logits"] for _,x in trace],1)
    exposure=matched&refresh
    valid_exit=matched&(exit_class>=0)
    zero=raw.sum()*0.
    return dict(joint=F.smooth_l1_loss(raw[matched],q_target[matched]) if matched.any() else zero,
                visual=F.smooth_l1_loss(view[exposure],visual_target[exposure]) if exposure.any() else zero,
                exit=F.cross_entropy(logits[valid_exit],exit_class[valid_exit]) if valid_exit.any() else zero)
