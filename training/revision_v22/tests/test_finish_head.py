import numpy as np
import pytest
import torch
from training.revision_v22 import finish_head as h,finish_learning as fit
from training.revision_v22 import coord_data as d,coord_learn as old
from training.revision_v22.release_actor import ReleaseActor
from training.revision_v22.lip_launch import missing


def test_abort_ties_and_margin_on_the_ensemble():
    assert not missing(h) and not missing(fit)
    x=torch.randn(9,3,64)
    events=torch.randn(9,8,3)
    events[0]=0.
    margin=torch.randn(9,8)
    result=h.compose(events,margin)
    assert torch.equal(d.decision(events)==2,d.decision(result)==2)
    assert torch.equal(result[...,1]-result[...,0],margin)
    assert (d.decision(result[0])==2).all()
    with pytest.raises(ValueError):h.FinishReadout().validate()
    module=h.FinishReadout()
    for b in module.buffers():b.fill_(1)
    baseline=module.validate()(x,events)
    x[:,:,:42]=900.
    x[:,:,43:48]=300.
    x[:,:,49:52]=400.
    x[:,:,56:]=500.
    assert torch.equal(baseline,module(x,events))
    x[:,:,42]-=1.
    assert not torch.equal(baseline,module(x,events))


def test_censor_masks_every_aliased_finish_but_preserves_motor_gradient():
    n=12
    q=np.zeros((n+1,9))
    _,events,mask=fit.audit.steps(q,q[:-1])
    inputs=dict(b=torch.randn(n,3,64),frame=torch.randn(n,6),pinv=torch.randn(n,7,6),
                events=torch.from_numpy(events),mask=torch.from_numpy(mask),chunk=torch.rand(n,8,8),
                j=torch.randn(n,6,7))
    cache=d.Cache(inputs,(d.Segment('real','p','demo',0,n,()),),2,('none',))
    stamp=dict(records=[dict(slot='real',group='p',kind='censored',ticks=n),
                        dict(slot='none',kind='absent')],masked_event_rows=8)
    valid=fit.masks(cache,stamp)
    assert torch.equal(valid,inputs['events']==0)
    model=ReleaseActor().eval()
    ix=torch.arange(n)
    legacy=old.loss(model,inputs,0,ix,True)
    new=fit.demonstration(model,cache,0,ix,inputs['mask'])
    assert torch.equal(legacy,new)
    a,e,z=d.predict(model,inputs,0,ix)
    a.retain_grad()
    e.retain_grad()
    result=fit.objective(a,e,z,inputs['events'],inputs['chunk'],inputs['mask'],valid,inputs['j'])
    result.backward()
    end=inputs['events']==1
    assert (a.grad[end].abs().sum(1)>0).all()
    assert e.grad[end].abs().sum()==0 and e.grad[valid].abs().sum()>0
    assert (inputs['events']==1).sum()==8
