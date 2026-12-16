from training.revision_v22 import learner_coverage as c
from training.revision_v22.lip_launch import missing
import pytest


def test_censor_and_parent_support():
    assert not missing(c)
    rows=c.assign(c.load(c.PLAN))
    data=[dict(r,place=200,assisted=200,calls=500,written=545,hold=45,status='withdrawn',
                onset=None if r['goal']==[0,13] else 100,lost=None,rack=r['layout'],minimum_mm=1.4)
          for r in rows]
    assert c.summarize(data)['sufficient']
    assert not c.summarize([dict(r,lost=10) for r in data])['sufficient']
    assert not c.summarize([dict(r,minimum_mm=1.6) for r in data])['sufficient']
    assert not c.summarize([dict(r,status='abort_withdrawal') for r in data])['sufficient']
    with pytest.raises(ValueError):c.summarize(data[:-1])
