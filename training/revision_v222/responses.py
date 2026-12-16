"""Causal joint tracking and bounded residual prediction. No disk or scene access."""
import torch
from torch import nn
from training.revision_v2.contracts import check
from training.revision_v21.rollout import State21
from training.world_model.models_v2 import GOAL


def terms(history,previous,command,blind):
    check(history.ndim==3 and history.shape[1:]==(5,9) and
          history[:,-1].shape==previous.shape==command.shape and type(blind) is bool,'Tracking schema')
    q=history[:,-1]
    velocity=history.diff(dim=1)
    scale=q.new_tensor([.01]*7+[.001]*2)
    errors=torch.stack((previous-q,torch.zeros_like(q) if blind else command-q),dim=1)
    return velocity[:,-1],torch.cat((velocity/scale,errors/(scale*6)),dim=1)


def inputs(q,lag,arm,local):
    v=lag[:,:,:7] if arm else lag[:,:,7:]
    x=v.flatten(1)
    one=torch.ones_like(x[:,:1])
    if not local:return torch.cat((one,x),1)
    # Vary the tracking coefficients with configuration. No condition identifiers.
    if arm:
        pos=q[:,:7]
        cross=(pos.unsqueeze(2)*v[:,3:].flatten(1).unsqueeze(1)).flatten(1)
        return torch.cat((one,x,pos,cross),1)
    gap=q[:,7:]/.04
    cross=(gap.unsqueeze(2)*x.unsqueeze(1)).flatten(1)
    return torch.cat((one,x,gap,cross,x.abs()),1)


def identify(x,y,weight,ridge,iterations,delta):
    """Robust weighted least squares. A parent has unit total initial influence."""
    check(x.dtype==y.dtype==weight.dtype==torch.float64 and len(x)==len(y)==len(weight)
          and weight.ndim==1 and bool((weight>0).all()) and iterations>=1 and ridge>0,'Solver inputs')
    weight=weight/weight.sum()
    w=weight
    eye=torch.eye(x.size(1),dtype=x.dtype,device=x.device)
    for _ in range(iterations):
        t=x.T*w
        beta=torch.linalg.solve(t@x+ridge*eye,t@y)
        err=(y-x@beta).square().mean(-1).sqrt()
        w=weight*(delta/err.clamp_min(delta))
    check(torch.isfinite(beta).all(),'Nonfinite tracking response')
    return beta.float()


class Response(nn.Module):
    """Predict the next nine joints, exposure feature change and exit evidence."""
    def __init__(self,skill,blind=False):
        super().__init__()
        check(type(skill) is int and skill in (0,1) and type(blind) is bool,'No PLACE enrollment')
        self.skill,self.blind=skill,blind
        zero=torch.zeros(1,9)
        for name,arm,local in [('arm',True,False),('finger',False,False),
                               ('arm_local',True,True),('finger_local',False,True)]:
            dim=inputs(zero,torch.zeros(1,6,9),arm,local).shape[1]
            self.register_buffer(name,torch.zeros(dim,7 if arm else 2))
        self.register_buffer('capacity',torch.tensor([.00001]*7+[.00004]*2))
        self.trunk=nn.Sequential(nn.Linear(112+GOAL[skill]+54,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.residual=nn.Linear(96,9)
        self.future=nn.Linear(96,27)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    @torch.no_grad()
    def initialize(self,history,previous,command,post,weight,ridge,iterations):
        check(history[:,-1].shape==post.shape and not post.requires_grad,'Invalid observed response')
        q=history[:,-1].double()
        velocity,lag=terms(history.double(),previous.double(),command.double(),self.blind)
        y=post.double()-q-velocity
        for arm,label in [(True,'arm'),(False,'finger')]:
            target=y[:,:7] if arm else y[:,7:]
            for local in [False,True]:
                x=inputs(q,lag,arm,local)
                out=identify(x,target,weight.double(),ridge,iterations if local else 1,2e-5 if arm else 5e-6)
                getattr(self,label+('_local' if local else '')).copy_(out)
        return self

    def predict(self,s,u,*,linear=False):
        check(type(s) is State21 and s.skill==self.skill,'Actor mismatch')
        v,lag=terms(s.history,s.previous,u,self.blind)
        a=inputs(s.q,lag,True,not linear)@(self.arm if linear else self.arm_local)
        f=inputs(s.q,lag,False,not linear)@(self.finger if linear else self.finger_local)
        base=v+torch.cat([a,f],1)
        latent=self.trunk(torch.cat([s.inputs(),lag.flatten(1)],1))
        dq=base if linear else base+self.capacity*self.residual(latent).tanh()
        image,exit_logits=self.future(latent).split((24,3),dim=1)
        return dq,image,exit_logits

    def forward(self,s,u):
        return self.predict(s,u)


class Control(nn.Module):
    def __init__(self,mode,model,prior):
        super().__init__()
        check(mode in ('velocity','tracking','hold_view','linear_only') and
              not model.blind and not prior.blind and prior.skill==model.skill,'Invalid control')
        self.mode,self.model,self.prior,self.skill=mode,model,prior,model.skill

    def forward(self,s,u):
        if self.mode=='hold_view':
            dq,v,e=self.model(s,u)
            return dq,torch.zeros_like(v),e
        if self.mode=='linear_only':return self.model.predict(s,u,linear=True)
        _,v,e=self.prior(s,u)
        dq=s.q-s.history[:,-2] if self.mode=='velocity' else self.model.predict(s,u,linear=True)[0]
        return dq,v,e
