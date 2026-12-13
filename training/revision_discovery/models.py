"""Shadow models only. No teacher is a child of a fitted module."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import require

MODES=("wrist","finger","joint")
DIAGNOSTICS=("zoom","extended","tab","background")
CANDIDATES=tuple(f"{m}_{k}" for k in (1,2) for m in MODES)
ARMS=("old_plus","generic_1","generic_2",*CANDIDATES,*DIAGNOSTICS)
UPDATES=120


def dense(n,h,k):
    return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,k))


class OldState(nn.Module):
    """Separate calibrator for the existing representation."""
    def __init__(self,wide=False):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(36,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),
                               nn.Linear(64,1)) if wide else dense(36,64,1)

    def forward(self,c,v):
        return self.net(torch.cat((c,v),1)).flatten()


class Interaction(nn.Module):
    def __init__(self,arm):
        super().__init__()
        require(arm in ARMS and arm!="old_plus","Unknown measurement")
        self.arm=arm
        self.mode=arm.split("_")[0]
        self.width=1 if arm in DIAGNOSTICS else int(arm[-1])
        self.readout=dense(780,16,self.width)
        self.condition=dense(32,16,self.width)
        # Learned 16x16 grid in the fixed, jaw-centered camera coordinate system.
        self.spatial=nn.Parameter(torch.zeros(256)) if self.mode not in ("finger","generic") else None

    def measure(self,pixels,fingers):
        if self.mode=="finger":
            pixels=torch.zeros_like(pixels)
        elif self.spatial is not None:
            pixels=pixels*(256*self.spatial.softmax(0))
        if self.mode not in ("finger","joint","generic"):
            fingers=torch.zeros_like(fingers)
        return self.readout(torch.cat((pixels.flatten(1),fingers.flatten(1)),1))

    def term(self,reading,v):
        return (self.condition(v)*reading).sum(1)


def thumb(x):
    require(x.ndim==4 and x.shape[1:]==(3,128,128) and torch.isfinite(x).all().item(),"Bad RGB")
    return F.avg_pool2d(x,8).flatten(2)


def normalize(x,train,floor):
    mu=x[train].mean(0)
    scale=x[train].std(0,unbiased=False).clamp_min(floor)
    return ((x-mu)/scale).clamp(-6,6),mu,scale


def train_steps(model,loss_fn,steps=UPDATES):
    params=list(model.parameters())
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    log=[]
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=loss_fn()
        require(loss.ndim==0 and torch.isfinite(loss).item(),"Invalid loss")
        loss.backward()
        require(all(p.grad is not None for p in params),"Disconnected parameter")
        norm=nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
        opt.step()
        log.append([float(loss.detach()),float(norm)])
    model.eval().requires_grad_(False)
    for p in params:
        p.grad=None
    return log


def supervised(scores,labels,pairs):
    loss=F.binary_cross_entropy_with_logits(scores,labels)
    if len(pairs):
        loss=loss+.25*F.softplus(scores[pairs[:,1]]-scores[pairs[:,0]]).mean()
    return loss
