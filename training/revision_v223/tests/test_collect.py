from collections import Counter
from types import SimpleNamespace
import pytest
from training.revision_v223 import collect as c


def test_balanced_disjoint_panel_and_actor_stop():
    rows=c.rows()
    assert len(rows)==28 and len({r['slot'] for r in rows})==28
    assert sorted(Counter(r['group'] for r in rows).values())==[7]*4
    for r in rows:
        assert r['role']=='A_valid' and r['layout']=='tray'
        driver=c.effects.Driver(SimpleNamespace(identity='test'),r,None)
        with pytest.raises(c.effects.StopBeforePlace):
            driver.predict(SimpleNamespace(stage=2),None)
        assert driver.ticks==[0,0,0]
