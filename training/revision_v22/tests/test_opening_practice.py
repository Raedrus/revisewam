from collections import Counter
import pytest
from training.revision_v22 import opening_practice as op
from training.revision_v22.lip_launch import missing


def test_source_boundary(monkeypatch):
    assert not missing(op)
    def groups(seed,n,prior):
        assert n==4 and len(prior)==4
        for i in range(n):yield [i,0,0],str(i)
    monkeypatch.setattr(op.roll,'new_groups',groups)
    cfg=op.load(op.PLAN)
    rows=op.assign(cfg)
    assert len(rows)==56 and set(Counter(tuple(r['goal']) for r in rows).values())=={8}
    assert {r['role'] for r in rows}=={'actor_rollin_fit'}
    with pytest.raises(ValueError):op.assign(dict(cfg,role='actor_qualify'))
