from pathlib import Path
import numpy as np
from training.revision_v22 import demo_launch,demo_support,lip_audit,lip_launch
from training.revision_v22.contracts import digest,load
from sim.revisewam_v22 import diagnostic_rack


def test_registered_launchers_and_dependencies(monkeypatch):
    assert load(demo_launch.PATCH)['launcher']==digest(Path(demo_launch.__file__))
    assert load(lip_launch.LOCK)['launch']==digest(Path(lip_launch.__file__))
    # Test the sealed launch adapters without any live leases.
    result=[]
    monkeypatch.setattr(demo_support,'worker',lambda layout:result.append(layout))
    demo_launch.repaired('IO')
    assert result==['IO']
    assert not lip_launch.missing(demo_support)
    lip_launch.check_launch()
    assert not lip_launch.missing(lip_audit)
    assert not lip_launch.missing(diagnostic_rack)


def test_diagnosis_has_no_new_goal_or_unpaired_prefix():
    rows=lip_audit.rows()
    assert len(rows)==64 and len({x['source'] for x in rows})==32
    assert {x['role'] for x in rows}=={'demonstration_mechanism_audit'}
    for source in {r['source'] for r in rows}:
        items=[x for x in rows if x['source']==source]
        assert len(items)==2 and len({x['commands'] for x in items})==1
        assert {x['assembly'] for x in items}=={'removed','original'}
        assert items[0]['jitter']==items[1]['jitter']
    assert not load(lip_audit.AUTH)['training'] and not load(lip_audit.AUTH)['score']


def test_replay_cannot_skip_actuator_limits():
    q=np.array([.1,.1,.1,-1.,.1,1.,.1,.01,.01],np.float32)
    assert lip_audit.within(q,q)
    bad=q.copy()
    bad[6]+=.1
    assert not lip_audit.within(q,bad)
