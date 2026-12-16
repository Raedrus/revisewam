from types import SimpleNamespace as O
import pytest
import numpy as np
from training.revision_v22 import completion_response as p,completion_response_worker as w
from training.revision_v22.lip_launch import missing


def test_ack_only_updates_delivered_jaw():
    for m in (p,w,p.service):assert not missing(m)
    clock=O(finished=False,blocked=False,applied=np.linspace(.006,.04,9,dtype=np.float32))
    original=clock.applied.copy()
    w.acknowledge(clock,b'0')
    assert np.array_equal(clock.applied,original)
    w.acknowledge(clock,b'1')
    assert np.array_equal(clock.applied[:7],original[:7]) and (clock.applied[7:]==np.float32(.002)).all()
    with pytest.raises(ValueError):w.acknowledge(clock,b'2')
    clock.finished=True
    with pytest.raises(ValueError):w.acknowledge(clock,b'1')


def test_no_instructor_or_implicit_release(monkeypatch):
    ack=[]
    bank=O(transit=O(identity='a'),place=O(identity='b',channel=O(send_bytes=ack.append)))
    with pytest.raises(ValueError):p.Challenge(bank,dict(role='actor_valid',condition='delay'))
    q=np.array([-.48,.055,.76,-2.8,-.1,2.82,1.17,.011,.011],np.float32)
    packet=O(stage=2,q=q[None])
    raw=np.zeros(p.executor.FLOATS,np.float32)
    raw[64]=1.
    raw[0]=.001
    monkeypatch.setattr(p.joint.Actors,'predict',lambda *a:(raw.copy(),'wire'))
    for condition in p.MODES:
        ack.clear()
        test=p.Challenge(bank,dict(role='intervention_test',condition=condition))
        for i in range(50):
            raw[7]=.04 if 5<=i<=40 else .013
            packet.tick=i+100
            issued,key=test.predict(packet,None,'P1')
            forced=condition=='delay' and 5<=i<=40
            assert issued[7]==(np.float32(.002) if forced else raw[7])
            assert np.array_equal(issued[:7],raw[:7]) and np.array_equal(issued[8:],raw[8:])
            assert ack[-1]==(b'1' if forced else b'0') and key=='wire'
            assert np.array_equal(test.original[-1],raw)
        assert test.count==(36 if condition=='delay' else 0) and test.trigger==105


def test_no_credit_for_partial_delay_or_stalled_controller():
    rows=[]
    for n in range(12):
        for policy in p.POLICIES:
            for mode in p.MODES:
                delay=36 if mode=='delay' else 0
                success=not delay or policy=='feedback'
                rows.append(dict(pair=n,group=n//4,goal=[12,13+4*(n%2)],layout=('IO','OI')[(n//2)%2],
                    policy=policy,condition=mode,slot=len(rows),calls=8,proposed=50,assisted=delay,written=49,
                    trigger=10,trigger_gap_mm=22.,min_gap_mm=20.,rise_mm=.1 if success else 5.,
                    accepted=10+delay,opened=12+delay,finish=200,closed_finish=False,valid_finish=True,
                    clear=True,dips=0,reason='complete' if success else 'early_ascent',response=success))
    assert p.summary(rows)['evidence']
    with pytest.raises(ValueError):p.summary(rows[:-1])
    rows[3]['assisted']=35
    with pytest.raises(ValueError):p.summary(rows)
