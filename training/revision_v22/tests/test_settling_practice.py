import numpy as np
from training.revision_v22 import settling_practice as s
from training.revision_v22.lip_launch import missing


def test_teacher_is_training_only_and_requires_measured_stability(monkeypatch):
    assert not missing(s)
    assert s.HERE/'settling_practice.py' not in s.roll.motor.runtime_files()
    x=s.Instructor(np.zeros(8))
    monkeypatch.setattr(s,'tip_pose',lambda q:(x.point.copy(),x.R,None))
    monkeypatch.setattr(s,'finger_gap_m',lambda q:q)
    assert [x.step(.022) for _ in range(36)]==[.002]*36
    assert x.step(.022)==.04 and x.step(.08)==.04
    y=s.Instructor(np.zeros(8))
    assert y.step(.011)==.002 and not any(y.step(.022)>.003 for _ in range(80))


def test_timing_study_needs_genuine_new_coverage():
    rows=[dict(slot=i,group=i//14,rack=('IO','OI')[i%2],learner=90,onset=92,
         status='withdrawn',lost=None,calls=3,written=3,place=2,hold=0,assisted=2) for i in range(56)]
    assert s.summarize(rows)['eligible_for_timing_study']
    assert not s.summarize([dict(r,learner=92) for r in rows])['eligible_for_timing_study']
    assert not s.summarize([dict(r,onset=None) if r['group']==1 else r for r in rows])['eligible_for_timing_study']


def test_training_ack_cannot_change_the_arm_or_deployed_clock():
    from training.revision_v22.settling_worker import acknowledge
    from training.revision_v21.invocation import Clock
    import pytest
    c=Clock()
    c.applied=np.arange(9,dtype=np.float32)
    acknowledge(c,np.float32(.002).tobytes())
    assert np.array_equal(c.applied[:7],np.arange(7)) and (c.applied[7:]==np.float32(.002)).all()
    with pytest.raises(Exception):acknowledge(c,np.float32(.020).tobytes())
    with pytest.raises(Exception):acknowledge(c,c.applied.tobytes())
    assert s.HERE/'settling_worker.py' not in s.roll.motor.runtime_files()
