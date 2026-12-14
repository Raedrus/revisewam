"""Two-timescale event proposals and a policy-coupled hidden-state bridge."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from training.revision_v2.contracts import TICKS,check
from training.world_model.models_v2 import GOAL,mlp


class EventBridge21(nn.Module):
    """Estimate two region times, including a no-region outcome, from a legal prefix.

    The discrete times come exclusively from the model at inference. A separate
    fit routine may condition the knot decoder on measured training durations.
    """
    def __init__(self,skill,knots=6):
        super().__init__()
        self.skill=skill
        self.cap=TICKS[skill]
        self.knots=knots
        self.encoder=mlp(112+GOAL[skill],96)
        self.when=nn.Linear(96,2*(self.cap+1))
        self.endpoint=mlp(96,64+3)
        self.skip=mlp(98,56*knots+45+9+24+4+3)
        self.direct_hidden=mlp(98,40)

    def forward(self,state):
        check(state.skill==self.skill,"Wrong task")
        z=self.encoder(state.inputs())
        summary,exit_logits=self.endpoint(z).split([64,3],-1)
        times=self.when(z).reshape(len(z),2,self.cap+1)
        return dict(features=z,times=times,reach=1-times.softmax(-1)[...,0],
                    endpoint=summary,exit_logits=exit_logits)

    def decode(self,features,duration,region):
        check(features.shape==(len(duration),96) and region in (0,1) and duration.ndim==1 and
              duration.dtype==torch.long and ((duration>=0)&(duration<=self.cap)).all(),"Illegal jump")
        z=torch.cat([features,duration[:,None].to(features)/self.cap,
                     features.new_full((len(duration),1),region)],1)
        h,history,cmd,view,flags,guard=self.skip(z).split([self.knots*56,45,9,24,4,3],1)
        return dict(knots=h.reshape(-1,self.knots,56),joint_history=history.reshape(-1,5,9),
             prior_command=cmd,visual=view,flag_logits=flags,guard_logits=guard,direct=self.direct_hidden(z))


def regions(logits,remaining,width=9):
    """Predicted ticks are 1-based. Zero denotes no event. Return half-open tick windows."""
    check(logits.shape[1]==2 and logits.shape[2]>1 and width>0,"Need two event distributions")
    times=logits.detach().argmax(-1).tolist()
    proposals=[]
    for row,cap in zip(times,remaining,strict=True):
        check(0<=cap<logits.shape[2],"Exceeded time authority")
        candidate=[]
        for i,center in sorted(enumerate(row),key=lambda x:x[1]):
            if not 1<=center<=cap:
                continue
            lo=max(0,center-1-width//2)
            hi=min(cap,lo+width)
            if candidate:
                lo=max(candidate[-1][2],lo)
            if lo<hi:
                candidate.append((i,lo,hi))
        proposals.append(candidate)
    return proposals


def interpolate(knots,duration):
    """Differentiate through observation-space features only. Exclude padded ticks."""
    n,k,d=knots.shape
    check(k>=2 and d==56 and duration.shape==(n,) and (duration>=0).all(),"Invalid GRU knots")
    index=torch.arange(max(1,int(duration.max())),device=knots.device)[None]
    pos=(index/((duration[:,None]-1).clamp_min(1))*(k-1)).clamp(0,k-1)
    lo=pos.floor().long()
    hi=(lo+1).clamp_max(k-1)
    batch=torch.arange(n,device=knots.device)[:,None]
    x=torch.lerp(knots[batch,lo],knots[batch,hi],(pos-lo).to(knots)[:,:,None])
    return x,index<duration[:,None]


def advance(actor,hidden,knots,duration):
    check(not actor.training and all(not p.requires_grad for p in actor.parameters()) and
          hidden.shape==(len(knots),40),"A frozen actor and its current hidden state are mandatory")
    x,valid=interpolate(knots,duration)
    packed=pack_padded_sequence(x,duration.clamp_min(1).cpu(),batch_first=True,enforce_sorted=False)
    _,h=actor.memory(packed,hidden[None].contiguous())
    return torch.where((duration>0)[:,None],h[0],hidden),x,valid


def jump_loss(actor,pred,duration,initial,targets):
    """A jump's direct-state competitor never supplies the coupled hidden state."""
    hidden,inputs,mask=advance(actor,initial,pred["knots"],duration)
    yes=duration>0
    def compare(x,y,eligible):
        return F.smooth_l1_loss(x[eligible],y[eligible]) if eligible.any() else x.sum()*0.
    out={"inputs":compare(inputs,targets["inputs"],mask),"memory":compare(hidden,targets["hidden"],yes),
         "direct":compare(pred["direct"],targets["hidden"],yes)}
    for k in ("joint_history","prior_command","visual"):
        out[k]=compare(pred[k],targets[k],yes)
    for k in ("flag_logits","guard_logits"):
        keep=(targets[k]>=0)&yes[:,None]
        out[k]=(F.binary_cross_entropy_with_logits(pred[k][keep],targets[k][keep].float())
                if keep.any() else pred[k].sum()*0.)
    return out


def timing_loss(predicted,observed):
    # 0 denotes observed nonarrival, -1 denotes censoring. These are distinct.
    check(predicted.shape[:2]==observed.shape,"Clock labels")
    valid=observed>=0
    return F.cross_entropy(predicted[valid],observed[valid]) if valid.any() else predicted.sum()*0.
