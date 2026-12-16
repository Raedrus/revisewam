import numpy as np
from training.revision_v22 import command_reference as c
from training.revision_v22.lip_launch import missing


def test_exactly_one_reference_coordinate():
    assert not missing(c)
    baseline=dict(mean=[0.]*6,scale=[1.]*6,weight=np.zeros((27,6)).tolist(),bias=[0.]*6)
    changed=dict(baseline,weight=np.ones((27,6)).tolist(),bias=[1.]*6)
    selected=c.single_column(baseline,changed)
    assert selected['bias']==[0.,0.,1.,0.,0.,0.]
    assert selected['weight']==[selected['bias']]*27 and not any(baseline['bias'])


def test_transfer_and_negative_requirements_cannot_be_traded_for_height():
    e=dict(measured=dict(absolute_p90=.8),command=dict(absolute_p90=.01))
    a=dict(exact=12,early=2,spurious=2,nll=3.)
    b=dict(a,exact=22)
    assert c.screen(e,dict(representation_study=True),a,b)
    assert not c.screen(e,dict(representation_study=False),a,b)
    assert not c.screen(e,dict(representation_study=True),a,dict(b,spurious=3))
