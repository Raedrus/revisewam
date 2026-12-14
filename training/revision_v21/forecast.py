"""Predict new hand responses from legal A prefixes with prior-session residuals."""
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from .pools import PickupPrefix,allow_fit,verify_split,A_ROLES


class ExtensionForecast21(nn.Module):
    def __init__(self,restricted=False):
        super().__init__()
        self.restricted=restricted
        # Reduce the frozen 2 x 384 x 4 x 4 key to a small fixed spatial summary.
        self.key=nn.Sequential(nn.Linear(384,24,bias=False),nn.LayerNorm(24))
        self.net=nn.Sequential(nn.Linear(333,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,12))

    def forward(self,x):
        check(type(x) is PickupPrefix,"A prefix only")
        n=len(x.pickup_key)
        tok=F.avg_pool2d(x.pickup_key.reshape(2*n,384,4,4),2).permute(0,2,3,1).reshape(n,8,384)
        fine=self.key(tok).flatten(1)
        full=torch.cat((fine,x.lift_summary,x.carry_summary,x.localized_intent[:,:4]),1)
        if self.restricted:
            # Equal-capacity predictor without pickup-only evidence, camera
            # localization or imagined effects. Keep public goal and original code.
            a=torch.cat([x.grip_prior,x.command()],-1)
            full=a.repeat(1,(full.shape[1]+8)//9)[:,:full.shape[1]]
        features=torch.cat((full,x.grip_prior,x.command()),-1)
        arr,lift,diff=self.net(features).chunk(3,dim=1)
        return dict(arrival=arr,lift=lift,delta=diff)


def objective(pred,lift,arrival):
    """A missing lift does not suppress an otherwise visible arrival."""
    valid_l=lift.isfinite().all(-1)
    valid_a=arrival.isfinite().all(-1)
    components={}
    for k,t,m in (("arrival",arrival,valid_a),("lift",lift,valid_l),("delta",arrival-lift,valid_a&valid_l)):
        check(t.shape==pred[k].shape and not t.requires_grad,"Cross-pool gradient")
        components[k]=(F.smooth_l1_loss(pred[k][m],t[m]) if m.any() else pred[k].sum()*0)
    return components


class ResidualBank:
    """The allocator filters by time and parent. Distances see sensors only."""
    def __init__(self,prior_train,records,x,observed,prior,bandwidth,support):
        allow_fit(prior_train,"A_fit")
        allow_fit(records,"A_fit")
        verify_split([*prior_train,*records])
        check(max(r.finished for r in prior_train)<min(r.started for r in records) and
              not {r.parent for r in prior_train}&{r.parent for r in records},"Prior reused a session")
        check(type(x) is PickupPrefix and len(records)==len(x.pickup_key)==len(observed) and
              observed.shape==prior.shape==(len(records),4) and not observed.requires_grad and
              not prior.requires_grad and torch.isfinite(prior).all(),"Invalid memory")
        check(0<bandwidth and 0<support,"Invalid distance parameters")
        self.prior_parents={r.parent for r in prior_train}
        self.parent_sources={r.source for r in prior_train}
        self.records=tuple(records)
        self.keys=self.features(x).detach().clone()
        self.observed=observed.clone()
        self.residual=observed-prior
        self.valid=observed.isfinite().all(-1)
        self.bandwidth,self.support=bandwidth,support

    @staticmethod
    def features(x):
        return torch.cat((F.normalize(x.pickup_key,dim=-1),x.command()),1)

    def retrieve(self,queries,x,prior,alpha=1.):
        check(type(x) is PickupPrefix and len(queries)==len(x.pickup_key)==len(prior) and
              prior.shape==(len(queries),4) and 0<=alpha<=1.,"Query mismatch")
        verify_split(queries)
        check(all(q.role in A_ROLES and q.parent not in self.prior_parents and
                  q.source not in self.parent_sources for q in queries),"Prior leakage")
        mask=torch.tensor([[r.finished<q.started and r.parent!=q.parent and r.slot!=q.slot and
                r.source!=q.source for r in self.records] for q in queries],device=prior.device)
        d=torch.cdist(self.features(x),self.keys)
        ok=mask&self.valid[None]&(d<=self.support)
        z=(-.5*(d/self.bandwidth).square()).masked_fill(~ok,-torch.inf)
        supported=ok.any(-1,keepdim=True)
        weights=torch.where(supported,z,torch.zeros_like(z)).softmax(-1)*ok
        update=weights@self.residual.nan_to_num()
        direct=weights@self.observed.nan_to_num()
        return dict(revised=torch.where(supported,prior+alpha*update,prior),
                    neighbor=torch.where(supported,direct,prior),weights=weights,supported=supported[:,0])
