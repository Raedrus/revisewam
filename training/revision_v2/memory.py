"""Chronological sensor context. Support keys contain only start vision and command."""
from dataclasses import dataclass
import torch
from .contracts import check


@dataclass(frozen=True)
class Support:
    role: str
    group: str
    session: str
    available: int
    key: torch.Tensor
    goal: torch.Tensor
    action: torch.Tensor
    residuals: torch.Tensor
    valid: torch.Tensor
    reader_sha: str
    prior_sha: str
    source: str
    prior_groups: frozenset


class EpisodicMemoryBank:
    def __init__(self,records,*,reader_sha,prior_sha,permitted,visual_scale,action_scale):
        check(visual_scale>0 and action_scale>0,"Non-positive bandwidth")
        self.k,self.a=visual_scale,action_scale
        self.entries=[]
        for r in records:
            check(type(r) is Support and r.role in {"A_fit","practice"} and
                  r.source in permitted and r.group not in r.prior_groups,"Unauthorized support")
            check(r.reader_sha==reader_sha and r.prior_sha==prior_sha,"Old coordinate system")
            check(r.key.shape==(12288,) and r.goal.shape==(3,) and r.action.shape==(2,)
                  and r.valid.shape==(2,) and r.residuals.shape==(2,4),"Support schema")
            check(r.key.dtype==torch.float64 and torch.isfinite(r.key).all()
                  and abs(float(r.key.norm())-1.)<1e-6,"Visual key")
            check(r.valid.dtype==torch.bool and torch.isfinite(r.residuals[r.valid]).all(),"Residual")
            self.entries.append(r)
        check(len(set(x.source for x in records))==len(records),"Duplicate support")

    def read(self,key,action,goal,*,group,session,cutoff):
        check(key.shape==(12288,) and key.dtype==torch.float64 and key.isfinite().all()
              and abs(float(key.norm())-1.)<1e-6,"Query")
        check(action.ndim==2 and action.shape[-1]==2 and torch.isfinite(action).all()
              and (action.abs()<=1.).all(),"Query commands")
        candidates=[r for r in self.entries if r.group!=group and r.session!=session
                    and r.available<cutoff and torch.equal(r.goal.to(goal),goal)]
        outputs,receipts=[],[]
        for i in (0,1):
            eligible=[r for r in candidates if bool(r.valid[i])]
            ids=[r.source for r in eligible]
            receipts.append(ids)
            if not eligible:
                outputs.append(action.new_zeros(len(action),7))
                continue
            keys=torch.stack([r.key for r in eligible]).to(key)
            commands=torch.stack([r.action for r in eligible]).to(action)
            residuals=torch.stack([r.residuals[i] for r in eligible]).to(action)
            d=((key-keys)/self.k).square().sum(-1).to(action)
            d=d[None]+((action[:,None]-commands)/self.a).square().sum(-1)
            w=(-.5*d).softmax(1)
            outputs.append(torch.cat([w@residuals,d.min(1,keepdim=True).values.sqrt(),
                         1./w.square().sum(1,keepdim=True),torch.ones_like(w[:,:1])],1))
        return tuple(outputs),receipts
