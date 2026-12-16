"""Refresh-conditioned sensor prediction. This module has no storage or simulator dependencies."""
import math
import torch
from torch import nn
from training.revision_v2.contracts import check
from training.revision_v21.rollout import State21

ARMS=('plain','blind','supply','sliced','both')
EPS=1.e-6


def inputs(s,u,dq,blind=False):
    """Only information available at the issuing tick, including predicted joint change."""
    check(type(s) is State21 and s.skill in (0,1) and s.q.shape==u.shape==dq.shape and
          type(blind) is bool,'Visual input schema')
    scale=s.q.new_tensor([.01]*7+[.001]*2)
    diff=s.history.diff(dim=1)/scale
    old=(s.previous-s.q)/(scale*6)
    control=(u-s.q)/(scale*6)
    predicted=dq/scale
    if blind:
        control=torch.zeros_like(control)
        predicted=torch.zeros_like(predicted)
    return torch.cat([s.actor[:,0],s.visual,diff.flatten(1),old,control,predicted,
                      s.goal,s.age[:,None].float()/3],-1)


def excitation(x):
    n,d=x.shape
    m=min(d,n-1)
    check(m>0,'Covariance needs multiple rows')
    y=x-x.mean(0)
    cov=y.T@y/n
    energy=x.square().mean().clamp_min(EPS)
    eye=torch.eye(d,dtype=x.dtype,device=x.device)
    info=torch.linalg.slogdet(eye+9*cov/energy)[1]/(m*math.log1p(9*d/m))
    return info.clamp(0,1),cov,y


def supply(h,z):
    """SADL-style supply shortfall. Variance deficit supplies a detached demand reference."""
    check(h.ndim==z.ndim==2 and len(h)==len(z) and h.dtype==z.dtype==torch.float32,'Alignment')
    n=len(h)
    exc,a,x=excitation(h)
    with torch.no_grad():
        exc_z,b,y=excitation(z.detach())
        # Deficit at all-zero coordinates is normalized to one.
        demand=(1-(1-b.diag().clamp_min(0).sqrt()).relu().square().mean()).clamp(0,1)
        q=((demand+EPS)*(exc_z+EPS)).sqrt()
    def whiten(matrix):
        eye=torch.eye(len(matrix),device=matrix.device,dtype=matrix.dtype)
        return torch.linalg.cholesky(matrix+1.e-3*matrix.diag().mean().clamp_min(EPS)*eye)
    t=torch.linalg.solve_triangular(whiten(a),x.T@y/n,upper=False)
    k=torch.linalg.solve_triangular(whiten(b),t.T,upper=False)
    eye=torch.eye(k.size(0),device=k.device,dtype=k.dtype)
    tr=torch.linalg.slogdet(eye+9*(k@k.T))[1]/(min(*k.shape,n-1)*math.log(10.))
    available=torch.minimum(exc,tr.clamp(0,1))
    return ((q+EPS).log()-(available+EPS).log()).relu().square()


def sliced(z,projection):
    """Four causal prefixes per sequence. Only the regularizer sees temporal centering."""
    check(z.shape[1:]==(4,64) and projection.shape==(64,64),'Wrong projection')
    x=((z-z.mean(1,keepdim=True)).reshape(-1,64)@projection.T)
    t=torch.linspace(0,3,17,dtype=x.dtype,device=x.device)
    ref=torch.exp(-.5*t.square())
    phase=x[...,None]*t
    err=(phase.cos().mean(0)-ref).square()+phase.sin().mean(0).square()
    return torch.trapezoid(err*ref,t,dim=-1).mean()


class Visual(nn.Module):
    """A skill-conditioned visual change predictor with a zero-initialized residual."""
    def __init__(self,skill,variant):
        super().__init__()
        check(skill in (0,1) and variant in ARMS,'Wrong visual branch')
        self.skill,self.variant=skill,variant
        self.encoder=nn.Sequential(nn.Linear(152+(6 if skill==0 else 3),128),nn.SiLU(),
                                   nn.Linear(128,96),nn.LayerNorm(96))
        self.projector=nn.Sequential(nn.SiLU(),nn.Linear(96,64),nn.LayerNorm(64))
        self.head=nn.Sequential(nn.SiLU(),nn.Linear(64,24))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        gen=torch.Generator().manual_seed(223000+skill)
        axes=torch.linalg.qr(torch.randn(8,64,8,generator=gen)).Q.transpose(-1,-2).reshape(64,64)
        self.register_buffer('axes',axes)

    def prediction(self,x,v):
        h=self.encoder(x)
        z=self.projector(h)
        # The frozen actor uses tanh features. Saturated coordinates admit smaller local changes.
        delta=(self.head(z)*(1-v.square()).clamp_min(.035))
        return (v+delta).clamp(-1,1)-v,h,z

    def penalty(self,h,z):
        value=z.new_zeros(())
        if self.variant in ('supply','both'):value=value+.01*supply(h,z)
        if self.variant in ('sliced','both'):value=value+.05*sliced(z.reshape(-1,4,64),self.axes)
        return value

    def forward(self,s,u,dq):
        check(s.skill==self.skill,'Different actor')
        return self.prediction(inputs(s,u,dq,self.variant=='blind'),s.visual)[0]


class Refresh(nn.Module):
    """Own no physical state. The original rollout decides which steps refresh an image."""
    def __init__(self,prior,vision):
        super().__init__()
        check(vision.skill==prior.skill and not prior.training and
              all(not p.requires_grad for p in prior.parameters()),'Prior is not frozen')
        self.skill,self.prior,self.vision=vision.skill,prior,vision

    def forward(self,s,u):
        dq,_,exit_logits=self.prior(s,u)
        return dq,self.vision(s,u,dq),exit_logits
