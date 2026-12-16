from collections import Counter
import pytest
from training.revision_v22 import release_rollin as roll
from training.revision_v22.lip_launch import missing


def test_clean_practice_parents(monkeypatch):
    # Schedule generation is testable without enrolling live training.
    old=roll.load
    signed=roll.signed
    monkeypatch.setattr(roll,'load',lambda f:dict(rows=signed.assign(old(signed.PLAN),'yaw'))
                        if f==signed.SCHEDULE else old(f))
    cfg=roll.load(roll.PLAN)
    rows=roll.assign(cfg)
    assert not missing(roll)
    assert len(rows)==42 and {r['role'] for r in rows}=={'actor_rollin_fit'}
    assert set(Counter((r['group'],r['layout']) for r in rows).values())=={7}
    assert set(Counter(tuple(r['goal']) for r in rows).values())=={6}
    with pytest.raises(ValueError):roll.assign(dict(cfg,role='actor_qualify'))
    with pytest.raises(ValueError):roll.assign(dict(cfg,parents=4))
