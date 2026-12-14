"""Shared causal skill belief and candidate-conditioned successor prediction."""
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from training.world_model.models_v2 import mlp


class ProgressBelief21(nn.Module):
    def __init__(self):
        super().__init__()
        self.views=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,64),nn.SiLU())
        self.sensors=nn.Sequential(nn.Linear(45+9+10,48),nn.SiLU(),nn.LayerNorm(48))
        self.history=nn.GRU(112,64,batch_first=True)
        self.observed=nn.Linear(64,5)
        self.progress=nn.Linear(64,1)

    def forward(self,rgb,q,applied,flags,known,initial=None):
        # B x T inputs. No previous option, absolute time or supplied task stage.
        n,t=q.shape[:2]
        check(q.shape==(n,t,5,9) and applied.shape==(n,t,9) and rgb.shape==(n,t,4,384) and
              flags.shape==known.shape==(n,t,5) and known.dtype==torch.bool,"Invalid progress sensors")
        vis=self.views(rgb.flatten(-2))
        motion=self.sensors(torch.cat((q.flatten(-2),applied,torch.where(known,flags,0.),known.to(q)),2))
        b,memory=self.history(torch.cat([vis,motion],-1),initial)
        return dict(belief=b,hidden=memory,observed_logits=self.observed(b),progress=self.progress(b).sigmoid())


class Consequences21(nn.Module):
    """Every option sees one shared belief. No ordinal successor table."""
    def __init__(self,blind=False):
        super().__init__()
        self.blind=blind
        # Option descriptor = 3-way skill, two continuous intent parameters,
        # public goal (three), continuation flag, remaining budget fraction.
        self.effect=mlp(74,64+3+4+64)
        self.feasibility=mlp(74,1,64)
        self.direct=mlp(74,1,64)

    def forward(self,belief,options):
        n,k,d=options.shape
        check(belief.shape==(n,64) and d==10,"Incomplete candidate set")
        x=belief[:,None].expand(-1,k,-1)
        candidate=torch.cat([x,options],-1)
        cond=torch.cat([x,torch.zeros_like(options)],-1) if self.blind else candidate
        delta,event,hold,place=self.effect(cond).split((64,3,4,64),dim=-1)
        return dict(next=x+delta,exit_logits=event,hold=hold,place=place,
             feasibility=self.feasibility(candidate).squeeze(-1),direct=self.direct(candidate).squeeze(-1))


def masked_bce(logit,y,eligible):
    check(y.shape==logit.shape==eligible.shape and eligible.dtype==torch.bool,"Label mask mismatch")
    keep=eligible&torch.isfinite(y)
    check(torch.all((y[keep]>=0)&(y[keep]<=1)),"Invalid supervision")
    return F.binary_cross_entropy_with_logits(logit[keep],y[keep]) if keep.any() else logit.sum()*0.


def transition_loss(pred,applied,next_observed,exit_label,feasible):
    # Visible competing options are not necessarily attempted. Never label a
    # refusal as a counterfactual failed execution of an unselected skill.
    check(applied.dtype==torch.bool and applied.shape==exit_label.shape==feasible.shape,"Evidence mismatch")
    measured=applied&torch.isfinite(next_observed).all(-1)
    known=applied&(exit_label>=0)
    z=pred["next"].sum()*0.
    return dict(successor=F.smooth_l1_loss(pred["next"][measured],next_observed.detach()[measured]) if measured.any() else z,
         exit=F.cross_entropy(pred["exit_logits"][known],exit_label[known]) if known.any() else z,
         feasibility=masked_bce(pred["feasibility"],feasible,applied))
