import pytest
from training.revision_v22 import release_qualify as q,release_external as ex
from training.revision_v22.lip_launch import missing


def test_qualification_uses_independent_full_pairs(monkeypatch):
    assert not missing(q) and not missing(ex)
    def groups(seed,n,additional):
        assert n==6 and additional==(q.roll.SCHEDULE,q.valid.SCHEDULE)
        for i in range(n):yield [i,0,0],str(i)
    monkeypatch.setattr(q.roll,'new_groups',groups)
    rows=q.assign(q.load(q.PLAN))
    assert len(rows)==168
    io=[r for r in rows if r['layout']=='IO']
    reset=dict(tab_axis=[1,0],tab_xyz=[.26,.17,.0],joints=[0.]*9)
    lookup={(r['policy'],r['pair']):(True,reset) for r in io}
    assert q.paired(io,lookup)['losses']==0
    lookup['candidate',io[0]['pair']]=None,reset
    lookup['candidate',io[2]['pair']]=False,dict(reset,tab_axis=[0,1])
    stats=q.paired(io,lookup)
    assert stats['losses']==2 and stats['unmatched']==1 and stats['unknown']==1
    with pytest.raises(ValueError):q.paired(io[:30],lookup)
