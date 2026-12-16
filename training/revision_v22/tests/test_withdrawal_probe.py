import torch
from training.revision_v22 import withdrawal_probe as w
from training.revision_v22.lip_launch import missing


def test_counterfactual_starts_after_request():
    assert not missing(w)
    x={k:torch.arange(90).reshape(1,10,9).float() for k in ('q','dq','prev')}
    x['idx']=torch.arange(10)[None]
    for arm in w.ARMS:
        y=w.intervene(x,3,arm)
        for k in x:
            assert torch.equal(x[k][:,:4],y[k][:,:4])
            if k!='idx':assert torch.equal(x[k][:,:,:7],y[k][:,:,:7])
        assert torch.equal(y['idx'],x['idx'])==(arm!='both_and_views')
        assert torch.equal(y['prev'],x['prev'])==(arm in ('observed','fingers'))
        assert torch.equal(y['q'],x['q'])==(arm in ('observed','previous'))
        if arm in ('both','both_and_views'):
            assert not y['dq'][:,4:,7:].any()
            assert (y['q'][:,4:,7:]==x['q'][:,3:4,7:]).all()
    assert x['idx'][0,-1]==9
