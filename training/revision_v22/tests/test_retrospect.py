import pytest
import torch
from training.revision_v21.pools import Lineage,PickupPrefix
from training.revision_v22.archive import seal_coarse
from training.revision_v22.retrospect import fit,permute


def data(start,role):
    rows=tuple(Lineage(str(i),str(i//4),role,1,10,f'{i:064x}') for i in range(start,start+32))
    x=PickupPrefix(*(torch.randn(32,d) for d in (12288,6,3,4,64,64)))
    x.localized_intent[:,4:]=torch.tensor([[0,0],[0,1],[1,0],[1,1]]).repeat(8,1)
    x.destination.zero_()
    c=torch.eye(4).repeat(8,1)
    code=torch.cat((c,torch.arange(32)[:,None].expand(32,4)//4),1)
    return rows,x,code


def test_paired_control_and_forecast_lock():
    torch.manual_seed(22)
    old,_,z=data(0,'A_fit')
    basis=seal_coarse(old,z[:,:4])
    rows,x,y=data(32,'A_fit')
    assessment,v,w=data(64,'A_access')
    args=dict(point='reset',steps=3,lr=.001,folds=4)
    model=fit(basis,old,z,rows,x,y,**args)
    support=torch.tensor([True,True,True,False]*8)
    p=w[:,:4]
    locked=model.predict(assessment,v,p,support,12)
    assert torch.equal(locked.revised[~support],locked.prior[~support])
    with pytest.raises(ValueError):
        model.assess(locked,assessment,w,11)
    w[0]=torch.nan
    results=model.assess(locked,assessment,w,13)
    assert results['evaluated']==23 and results['measured']==31
    assert results['assigned']==32 and results['conditional']['groups']==8
    with pytest.raises(ValueError):
        model.predict(rows,x,p,support,12)
    locked.revised.add_(.1)
    with pytest.raises(ValueError):
        model.assess(locked,assessment,w,13)
    for variant in ('restricted','shuffled'):
        check=fit(basis,old,z,rows,x,y,variant=variant,**args)
        assert check.key!=model.key and len(check.folds)==8
    shuffled=permute(rows,x)
    assert all(rows[i].parent!=rows[j].parent for i,j in enumerate(shuffled))
    assert torch.equal(x.command(),x.command()[shuffled])


def test_no_evaluation_as_training_or_singleton_shuffle():
    rows,x,z=data(0,'A_fit')
    evaluation,v,w=data(32,'A_access')
    with pytest.raises(ValueError):
        fit(seal_coarse(rows,z[:,:4]),rows,z,evaluation,v,w,point='reset',steps=3,lr=.001,folds=4)
    x.destination[:,0]=torch.arange(32)
    with pytest.raises(ValueError):
        permute(rows,x)
