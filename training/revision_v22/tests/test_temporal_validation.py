import numpy as np
import pytest
from training.revision_v22 import temporal_validation as v
from training.revision_v22.lip_launch import missing


def test_partial_target_and_measured_reply():
    assert not missing(v)
    q=np.zeros((5,9),np.float32)
    q[:,7:]=np.array([.0115,.0115,.013,.028,.035])[:,None]
    targets=q[1:].copy()
    targets[:,7:]=np.array([.002,.014,.04,.04])[:,None]
    d=v.mechanism(dict(q=q,targets=targets,stage=np.full(4,2)))
    assert d['first']==2 and d['ticks']==d['widening']==[1] and not d['loss']
    assert v.mechanism(dict(q=q,targets=targets,stage=np.zeros(4))) is None


def test_no_advancement_by_suppressing_openings_or_simply_improving_mechanism():
    records=[]
    for r in v.assign(v.load(v.PLAN)):
        before=r['policy']=='parent'
        records.append(dict(r,win=True,lift=True,entry=True,finished=True,reviewed=True,known=True,abort=False,
              opened=True,request=True,clear=True,status='withdrawn',calls=20,written=65,events=dict(dips=[]),
              motion=dict(partial=before,consequential=before,loss=False)))
    assert v.summary(records)['allows_qualification']
    for key in ('win','opened','clear','known'):
        assert not v.summary([dict(r,**{key:False}) if r['policy']=='temporal' else r
                              for r in records])['allows_qualification']
    with pytest.raises(ValueError):v.summary(records[1:])
