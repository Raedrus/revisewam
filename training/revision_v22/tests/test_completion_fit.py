import numpy as np
import pytest
from training.revision_v22 import completion_fit as f
from training.revision_v22.lip_launch import missing


def test_candidate_requires_both_readouts_and_all_attempts():
    assert not missing(f)
    reports={arm:dict(n=48,requests=48,post=1600,reclosed=0,observed=16,valid=16,
                  arm_error_mrad=.9) for arm in f.ARMS}
    rows=[]
    for i in range(112):
        k=i//2
        c='prompt' if i%2==0 else 'delayed'
        good=k<(46 if c=='prompt' else 42)
        v=dict(slot=i,parent=k%4,condition=c,present=k<47,clear=good)
        if v['present']:
            for arm in f.ARMS:
                v[arm]=dict(opening=42,wait_error=.1 if arm=='feedback' else 1.,
                  withdraw_n=9,premature=False,requests=True,finish=True,post=12,reclosed=0,
                  withdraw=True,veto_target=not good,veto_match=False)
        rows.append(v)
    assert f.summary(reports,rows)['eligible_for_parity']
    reports['finish']['valid']=14
    assert not f.summary(reports,rows)['eligible_for_parity']
    reports['finish']['valid']=16
    rows[0]['feedback']['premature']=True
    assert not f.summary(reports,rows)['eligible_for_parity']
    with pytest.raises(ValueError):f.summary(reports,rows[:-1])


def test_rehearsal_detects_an_early_first_stop_even_if_another_later_is_valid():
    from types import SimpleNamespace as Obj
    import torch
    x=dict(b=torch.zeros(4,3,64),opened=torch.tensor([0.,0.,1.,1.]),chunk=torch.zeros(4,8,8))
    x['b'][-1,:,42]=.4
    cache=Obj(x=x,segments=[Obj(key='a',begin=0,end=4)])
    a=np.zeros((4,8,8))
    a[2:,:,7]=.04
    e=np.zeros((4,8,3))
    e[:,:,0]=1
    e[-1,:,1]=2
    def result():return f.rehearsal(cache,[dict(slot='a',kind='observed')],a,e)
    assert result()['valid']==1
    e[0,:,2]=2
    assert result()['valid']==0
