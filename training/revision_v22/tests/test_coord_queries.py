import numpy as np
import pytest
from training.revision_v22 import coord_queries as c
from training.revision_v22.lip_launch import missing


@pytest.fixture
def episode(monkeypatch):
    goal=np.array([0.,0.,.055])
    monkeypatch.setattr(c.teacher,'align',lambda p,arm:(goal,np.eye(3)))
    def sense(q):return np.array([0.,0.,q[1]]),np.eye(3),0.
    for mod in (c,c.release_queries,c.study.s):monkeypatch.setattr(mod,'tip_pose',sense)
    q=np.tile(np.array([-.48,.055,.76,-2.8,-.10,2.82,1.17,.011,.011],np.float32),(101,1))
    u=q[:-1].copy()
    u[:,7:]=.002
    def teach(q,xyz,R,jaw):
        return np.r_[q[:7],jaw,jaw].astype(np.float32)
    monkeypatch.setattr(c.teacher,'step_toward',teach)
    return q,u


def test_closed_ascent_is_a_veto_without_arm_target(episode):
    assert not missing(c)
    q,u=episode
    q[51:,1]=.058
    labels=c.targets(q,u,None)
    assert labels['phase'][36]==c.REQUEST
    assert (labels['chunk'][36:51,0,7]>.035).all()
    assert labels['phase'][51]==c.RISE and labels['events'][51,0]==2
    assert not labels['mask'][51:].any()
    assert (labels['events'][52:]==-100).all()
    assert not labels['opened'].any()


def test_measured_opening_required_and_different_future_cannot_change_current_action(episode):
    q,u=episode
    u[36:,7:]=.040
    q[40:,7:]=.04
    q[66:,1]=.112
    before=c.targets(q,u,None)
    assert before['phase'][36]==c.REQUEST and before['phase'][37]==c.WAIT
    assert before['phase'][58]==c.RETRACT and before['phase'][66]==c.FINISH
    assert not before['mask'][67:].any()
    for t in (0,30,36,37,40,66,99):
        v=u.copy()
        r=q.copy()
        v[t:,7:]=.002
        r[t+1:,7:]=.01
        r[t+1:,1]=.077
        test=c.targets(r,v,None)
        for k in before:assert np.array_equal(before[k][:t+1],test[k][:t+1])


def test_unanswered_command_and_lost_hold_differ(episode):
    q,u=episode
    u[36:,7:]=.04
    y=c.targets(q,u,None)
    assert y['phase'][49]==c.UNANSWERED and y['events'][49,0]==2
    u[36:,7:]=.002
    q[43:,7:]=.004
    y=c.targets(q,u,None)
    assert y['phase'][43]==c.LOST and not y['mask'][43:].any()
