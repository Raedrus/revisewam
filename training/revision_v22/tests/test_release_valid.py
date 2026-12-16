from collections import Counter
import pytest
from training.revision_v22 import release_valid as v
from training.revision_v22.lip_launch import missing


def records(monkeypatch):
    def sample(seed,n,extra):
        assert n==3 and extra==(v.roll.SCHEDULE,)
        for i in range(n):yield [i,0,0],str(i)
    monkeypatch.setattr(v.roll,'new_groups',sample)
    rows=v.allocate(v.load(v.PLAN))
    assert set(Counter(r['pair'] for r in rows).values())=={2}
    return [dict(r,lift=True,entry=True,clear=True,known=True,finished=True,request=True,opened=True,
                 win=True,reviewed=True,abort=False,status='withdrawn') for r in rows]


def test_no_cherry_picking(monkeypatch):
    assert not missing(v)
    data=records(monkeypatch)
    assert v.summarize(data)['candidate']=='extra_demo'
    data[0]['win']=False
    assert v.summarize(data)['candidate']!=data[0]['policy']
    with pytest.raises(ValueError):v.summarize(data[:-1])
    for r in data:
        if r['layout']=='IO':r['win']=False
    assert v.summarize(data)['candidate'] is None
