"""Training-side censoring and P1 endpoint fitting. Never installed in a policy worker."""
import numpy as np
import torch
from torch.nn import functional as F
from . import coord_data as data,coord_learn as parent,finish_evidence as audit
from .finish_head import FinishReadout,local
from .contracts import check


def masks(demos,inventory):
    """Return a separate validity mask for events, keeping real actions unchanged."""
    source={r['slot']:r for r in inventory['records']}
    check(set(source)==set(demos.absent)|{s.key for s in demos.segments} and
          set(demos.absent)=={k for k,r in source.items() if r['kind']=='absent'},
          'Unsupported fit source')
    x=demos.x
    result=torch.zeros_like(x['mask'])
    for s in demos.segments:
        ix=slice(s.begin,s.end)
        record=source[s.key]
        e=x['events'][ix]
        check(record['group']==s.parent and s.arm=='demo' and record['ticks']==len(e)
              and torch.equal(x['mask'][ix],e!=-100),'Imitation alignment')
        valid=audit.supported(e.cpu().numpy(),record['kind'])
        result[ix]=torch.as_tensor(valid,device=e.device)
    check(int((x['mask']&~result).sum())==inventory['masked_event_rows'],
          'Unexpected suppressed commands')
    return result


def objective(a,e,z,labels,goal,action_valid,event_valid,jacobian):
    """Use the same per-tick normalizer in both conditions. Drop only unsupported CE terms."""
    weights=a.new_tensor([1.,.4,.25,.15,.10,.08,.06,.05])
    scale=a.new_tensor([.006,.006,.006,.04,.04,.04])
    ce=F.cross_entropy(e.flatten(0,1),labels.flatten(),weight=a.new_tensor([1.,45.,45.]),
                       reduction='none').reshape_as(z)
    jaw=parent.huber((a[...,7]-goal[...,7])/.020)+.25*F.binary_cross_entropy_with_logits(
           z,(goal[...,7]>=.0225).float(),reduction='none')
    action=parent.arm_cost(a[...,:7]-goal[...,:7],jacobian,scale)+jaw
    valid=weights*(labels!=-100)
    return (((action*action_valid+.1*ce*event_valid)*valid).sum(-1)/valid.sum(-1).clamp_min(1.e-9)).mean()


def demonstration(model,demos,i,indices,valid):
    x=demos.x
    a,e,z=data.predict(model,x,i,indices)
    return objective(a,e,z,x['events'][indices],x['chunk'][indices],x['mask'][indices],
                     valid[indices],x['j'][indices])


@torch.no_grad()
def train_readout(demos,valid):
    x=demos.x
    labels=x['events'].cpu().numpy()
    eligible=valid.cpu().numpy()
    weight=np.zeros(len(labels),np.float64)
    for s in demos.segments:weight[s.begin:s.end]=1/(s.end-s.begin)
    inputs=local(x['b']).cpu().numpy()
    model=FinishReadout()
    for t in range(labels.shape[1]):
        present=labels[:,t]!=-100
        target=labels[present,t]
        # A veto is never a negative finish example. It has a separate learned output.
        check(np.isin(target,[0,1]).all() and not eligible[~present,t].any(),'Unexpected veto in demo set')
        w=weight[present]*eligible[present,t]*np.where(target==1,45.,1.)
        for i in range(3):
            fit=audit.logistic(inputs[present,i],target,w)
            for key in ('centre','scale'):
                getattr(model,key)[i,t].copy_(torch.tensor(fit[key]))
            model.weight[i,t].copy_(torch.tensor(fit['coefficients'][:-1]))
            model.bias[i,t,0]=fit['coefficients'][-1]
    return model.validate().eval()
