import numpy as np
from training.revision_v22 import opening_analysis as a
from training.revision_v22.lip_launch import missing


def test_measure_response_and_disagreement_separately():
    assert not missing(a)
    targets=np.array([4.,17.,30.,40.,80.,32.])
    q=np.array([23.,23.,23.,23.1,25.,70.,65.])
    y=np.repeat(targets[:,None],3,axis=1)
    v=a.characterize(targets,q,y)
    assert v['partial']==[1,2,3] and v['consequential']==[3] and not v['split']
    y[3]=[4,36,80]
    v=a.characterize(targets,q,y)
    assert v['split']==[3] and v['request']==4
    rows=[dict(parent=0,metrics=v,n=6) for _ in range(4)]
    assert not a.summary(rows)['timing_evidence']
    rows[-1]['parent']=1
    assert a.summary(rows)['coordination_evidence']
    assert not a.summary(rows[:-1])['coordination_evidence']


def test_early_loss_without_partial():
    t=np.array([4.,80.])
    g=np.array([23.,15.,50.])
    v=a.characterize(t,g,np.repeat(t[:,None],3,axis=1))
    assert v['loss'] and not v['consequential']
    result=a.summary([dict(parent=k,metrics=v,n=2) for k in range(2)])
    assert result['timing_evidence'] and not result['coordination_evidence']
