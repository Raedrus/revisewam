"""Persistent task belief. Never supplied to the restricted pickup forecast."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from .encoder import TaskEncoder


class TaskBelief(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=TaskEncoder()
        self.recurrent=nn.GRU(160,64,batch_first=True)
        self.norm=nn.LayerNorm(64)
        self.predicate=nn.Linear(64,5)
        self.completion=nn.Linear(64,1)

    def forward(self,visual,hand,body,previous=None):
        observations=self.encoder(visual,hand,body)
        state,next_hidden=self.recurrent(observations,previous)
        state=self.norm(state)
        return dict(state=state,hidden=next_hidden,predicates=self.predicate(state),
                    completion=self.completion(state).squeeze(-1))


def binary(logits,labels):
    known=torch.isfinite(labels)
    check(logits.shape==labels.shape and not labels.requires_grad and
          ((labels[known]>=0)&(labels[known]<=1)).all(),'Invalid masked labels')
    return F.binary_cross_entropy_with_logits(logits[known],labels[known]) if known.any() else logits.sum()*0


def objective(pred,predicates,completion):
    return dict(events=binary(pred['predicates'],predicates),
                progress=binary(pred['completion'],completion))


class IntentHead(nn.Module):
    """Direct rival/proposal. Future observations available only to inverse training."""
    def __init__(self):
        super().__init__()
        self.goal=nn.Sequential(nn.Linear(35,64),nn.LayerNorm(64))
        self.decode=nn.Sequential(nn.Linear(224,128),nn.SiLU(),nn.Linear(128,8))

    def _map(self,state,context,intent):
        z=self.decode(torch.cat([state,intent,state*intent,context],-1))
        skill,xy,scale=z.split([4,2,2],-1)
        return dict(skill=skill,mean=xy.tanh(),log_scale=scale.clamp(-6,1))

    def forward(self,state,context,goal):
        m=self.goal(torch.cat([context,goal],-1))
        return self._map(state,context,m-state)

    def inverse_training(self,state,context,actual_next):
        check(self.training and actual_next.shape==state.shape,'No future features at inference')
        return self._map(state,context,actual_next.detach()-state)

    @staticmethod
    def likelihood(pred,skill,intent):
        check(skill.dtype==torch.long and intent.shape==(*skill.shape,2),'Action labels')
        loss=F.cross_entropy(pred['skill'].reshape(-1,4),skill.flatten())
        mask=skill==0
        if mask.any():
            mu=pred['mean'][mask]
            log_sigma=pred['log_scale'][mask]
            check(intent[mask].isfinite().all() and (intent[mask].abs()<=1).all(),'Unknown grasp')
            loss=loss+(.5*((intent[mask]-mu)*torch.exp(-log_sigma)).square()+log_sigma).mean()
        return loss
