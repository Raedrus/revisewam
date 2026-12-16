from types import SimpleNamespace as O
import pytest
import numpy as np
from training.revision_v22 import continuation as c,continuation_teacher as t
from training.revision_v22.lip_launch import missing


@pytest.fixture
def teach(monkeypatch):
    monkeypatch.setattr(t,'tip_pose',lambda q:(np.array([0.,0.,q[1]]),np.eye(3),0.))
    def simple(q,point,rotation,jaw):
        u=q.copy()
        u[1]=point[2]
        u[7:]=jaw
        return u
    monkeypatch.setattr(t,'step_toward',simple)
    return np.array([-.48,.055,.76,-2.8,-.1,2.82,1.17,.011,.011],np.float32)


def test_waiting_starts_at_actual_command_and_response(teach):
    assert not missing(t) and not missing(c)
    q=teach
    u=q.copy()
    u[7:]=.002
    teacher=t.Continuation()
    for _ in range(38):
        y=teacher.step(q,u)
        assert y.action[1]==q[1] and y.event==0 and y.phase=='request'
    assert teacher.sent is None
    u[7:]=.04
    for _ in range(3):assert teacher.step(q,u).phase=='dwell'
    q[7:]=.04
    for _ in range(18):assert teacher.step(q,u).phase=='dwell'
    assert teacher.confirmed==41 and teacher.sent==37
    y=teacher.step(q,u)
    assert y.phase=='withdraw' and y.action[1]>q[1]
    q[1]=.111
    assert teacher.step(q,u).event==1
    with pytest.raises(ValueError):teacher.step(q,u)


def test_closed_rise_and_no_response_abort_without_motion(teach):
    q=teach.copy()
    actor=t.Continuation()
    actor.step(q,q)
    q[1]+=.003
    stop=actor.step(q,q)
    assert stop.phase=='closed_ascent' and stop.action is None and stop.event==2
    actor=t.Continuation()
    u=teach.copy()
    u[7:]=.04
    for _ in range(13):assert actor.step(teach,u).event==0
    assert actor.step(teach,u).phase=='unanswered'
    actor=t.Continuation()
    actor.step(teach,teach)
    actor.step(u,u)
    assert actor.step(teach,u).phase=='reclosure'


def test_learning_prefix_and_teaching_records_are_distinct(teach,monkeypatch,tmp_path):
    model=O(transit=O(identity='b'*64),place=O(identity='a'*64))
    with pytest.raises(ValueError):c.TrainingBroker(model,dict(role='actor_valid',condition='delayed'))
    raw=np.zeros(c.executor.FLOATS,np.float32)
    raw[7]=.04
    raw[64]=1
    monkeypatch.setattr(c.joint.Actors,'predict',lambda *a:(raw,'3'*64))
    monkeypatch.setattr(c,'pack',lambda *a:b'inputs')
    broker=c.TrainingBroker(model,dict(role='actor_rollin_fit',condition='delayed'),tmp_path)
    x=O(q=teach[None],previous=teach,tick=83,stage=2)
    u,key=broker.predict(x,None,'P1')
    assert raw[7]==np.float32(.04) and u[7]==np.float32(.002)
    assert np.frombuffer(broker.labels[0],c.SUPERVISION)['desired'][0,7]==np.float32(.04)
    assert (tmp_path/'trigger.bin').read_bytes()==bytes.fromhex('3'*64)+raw.tobytes()
    assert key!='3'*64 and broker.calls==1
    x.tick+=1
    broker.predict(x,None,'P1')
    assert broker.calls==1 and len(broker.labels)==2


def test_coverage_is_paired_and_charge_preserving():
    records=[]
    for g in range(4):
        for rack in ('IO','OI'):
            for pose in c.PANEL:
                pair=(g,rack,pose.x,pose.z)
                for arm in c.CONDITIONS:
                    records.append(dict(slot=(pair,arm),pair=pair,group=g,condition=arm,layout=rack,
                        goal=[pose.x,pose.z],place=1,transition=0,eligible_entry=True,opened=42,clear=True,
                        seat=True,answer='s',status='withdrawn',written=1,hold=0,learned=1,teaching=1,calls=1))
    assert c.summary(records)['permits_learning_study']
    with pytest.raises(ValueError):c.summary(records[:-1])
    for v in records:
        if v['condition']=='delayed':v.update(clear=False,seat=False)
    assert not c.summary(records)['permits_learning_study']
