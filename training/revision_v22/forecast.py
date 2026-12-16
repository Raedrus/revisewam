"""Conditional forecasts. No global task belief, fixture, payoff or reviewer inputs."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from training.revision_v21.pools import PickupPrefix,allow_fit,detached
from .revision import distribution,tilt


def mlp(input_width,output_width):
    return nn.Sequential(nn.Linear(input_width,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                         nn.Linear(64,output_width))


class RestrictedPrior(nn.Module):
    def __init__(self,valid):
        super().__init__()
        check(valid.dtype==torch.bool and valid.ndim==2 and valid.any(-1).all(),'Missing refinement')
        self.register_buffer('valid',valid.clone())
        self.network=mlp(9,valid.numel())

    def forward(self,x):
        check(type(x) is PickupPrefix,'Restricted A inputs only')
        logits=self.network(torch.cat([x.grip_prior,x.command()],-1)).reshape(-1,*self.valid.shape)
        return logits.masked_fill(~self.valid,-torch.inf).softmax(-1)


class SceneResidual(nn.Module):
    """Predict an optional coarse tilt or a conditional refinement on fixed support."""
    def __init__(self,shape,restricted=False):
        super().__init__()
        self.shape=tuple(shape)
        self.restricted=restricted
        check(len(self.shape) in (1,2) and min(self.shape)>0,'Expected J or J x K')
        self.patch=nn.Sequential(nn.Linear(384,24,bias=False),nn.LayerNorm(24))
        self.net=mlp(333,int(torch.Size(self.shape).numel()))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,prior):
        check(type(x) is PickupPrefix and not prior.requires_grad and
              prior.shape==(len(x.pickup_key),*self.shape),'Detached A forecast only')
        common=torch.cat((x.grip_prior,x.command()),1)
        if self.restricted:
            visual=common.repeat(1,36)
        else:
            tiles=F.avg_pool2d(x.pickup_key.reshape(-1,384,4,4),2)
            features=self.patch(tiles.permute(0,2,3,1)).reshape(len(common),192)
            visual=torch.cat([features,x.lift_summary,x.carry_summary,x.localized_intent[:,:4]],1)
        potential=self.net(torch.cat((visual,common),1)).reshape_as(prior)
        return tilt(prior,potential)


def observed_nll(pred,coarse,refined=None):
    distribution(pred)
    idx=torch.arange(len(pred),device=pred.device)
    check(coarse.dtype==torch.long and coarse.shape==(len(pred),)
          and ((coarse>=0)&(coarse<pred.shape[1])).all(),'Unknown observed cell')
    if refined is None:
        check(pred.ndim==2,'Missing refinement targets')
        probability=pred[idx,coarse]
    else:
        check(pred.ndim==3 and refined.dtype==torch.long and refined.shape==coarse.shape
              and ((refined>=0)&(refined<pred.size(-1))).all(),'Unknown refinement target')
        probability=pred[idx,coarse,refined]
    check((probability>0).all(),'Unrepresented state')
    return -probability.log()


def balanced(loss,records):
    allow_fit(records,'A_fit')
    check(loss.shape==(len(records),) and torch.isfinite(loss).all(),'Invalid loss')
    return torch.stack([loss[[i for i,r in enumerate(records) if r.parent==p]].mean()
                        for p in sorted({r.parent for r in records})]).mean()


def train_prior(model,prefix,records,targets,steps,lr):
    check(type(model) is RestrictedPrior,'Unauthorized training')
    allow_fit(records,'A_fit')
    check(steps>0 and lr>0 and len(records)==len(prefix.pickup_key),'Training mismatch')
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=balanced(observed_nll(model(prefix),*targets),records)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return model.eval().requires_grad_(False)


def subset(prefix,indices):
    from dataclasses import fields
    return PickupPrefix(*(getattr(prefix,f.name)[indices] for f in fields(prefix)))


def crossfit(prefix,records,targets,valid,steps=100,lr=.001,folds=4):
    """Fit each prior on other parents. No assessment examples and no query siblings."""
    allow_fit(records,'A_fit')
    groups=sorted({r.parent for r in records})
    check(2<=folds<=len(groups) and len(records)==len(prefix.pickup_key),'Insufficient parents')
    assigns={p:i%folds for i,p in enumerate(groups)}
    predictions=prefix.pickup_key.new_empty(len(records),*valid.shape)
    for k in range(folds):
        keep=[i for i,r in enumerate(records) if assigns[r.parent]!=k]
        test=[i for i,r in enumerate(records) if assigns[r.parent]==k]
        model=RestrictedPrior(valid).to(predictions.device)
        train_prior(model,subset(prefix,keep),[records[i] for i in keep],tuple(t[keep] for t in targets),steps,lr)
        predictions[test]=model(subset(prefix,test))
    distribution(predictions)
    return predictions.detach(),assigns
