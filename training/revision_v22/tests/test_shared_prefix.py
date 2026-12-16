from collections import Counter
import pytest
import numpy as np
from training.revision_v22 import shared_prefix as sp
from training.revision_v22.lip_launch import missing


def test_overlap_and_thresholds():
    assert not missing(sp)
    entry=dict(p=[0.]*6,xyz=[1.,2.,3.],rot=np.eye(3).tolist(),gap=23.,joints='x',camera='y')
    a=dict(entry=entry,prefix='same',prefix_count=10)
    assert sp.compare(a,a)['comparable']
    assert not sp.compare(a,dict(a,prefix='different'))['comparable']
    for field,value in [('gap',23.21),('p',[.51,0,0,0,0,0]),('p',[0,0,0,0,1.1,0]),('xyz',[1.,2.,3.51])]:
        assert not sp.compare(a,dict(a,entry=dict(entry,**{field:value})))['comparable']
    assert sp.prefix(dict(stage=np.array([0,0,1,1,2,3])))==4
    with pytest.raises(ValueError):sp.prefix(dict(stage=np.array([0,2,1])))


def test_no_evidence_from_mismatched_starts(monkeypatch):
    def sample(seed,n,extra):
        assert n==4
        for i in range(n):yield [i,0,0],str(i)
    monkeypatch.setattr(sp.roll,'new_groups',sample)
    rows=sp.allocate(sp.load(sp.PLAN))
    assert set(Counter((r['layout'],tuple(r['goal']),r['policy'],r['playback']) for r in rows).values())=={2}
    data={r['slot']:dict(completion=r['policy']=='original',entry=None,prefix='same',prefix_count=2)
          for r in rows}
    table,pairs=sp.summarize(rows,data)
    assert len(table)==6 and len(pairs)==24
    assert all(not t['repeatable'] and not t['adequate'] and t['assigned_lost']==4 for t in table.values())


def test_intervention_has_no_fit_authority():
    from training.revision_v22.registry import Allocation,USES
    a=Allocation('a'*64,'b'*64,'intervention_test','route',sp.CYCLE,'d'*64,'e'*64)
    assert a.role in USES['screen'] and a.role not in USES['fit']
    with pytest.raises(ValueError):Allocation(a.slot,a.parent,a.role,'actor',a.cycle,a.bundle,a.preparation)
