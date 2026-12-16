"""No simulator, outcome labels, or repair performance evidence."""
import time
from dataclasses import replace
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from training.revision_v22 import monitor_lock as l
from training.revision_v22.registry import Registry,Allocation,envelope
from training.revision_v22.monitor import CHANNELS
from training.revision_v22.lip_launch import missing


def key(v):return l.digest(str(v).encode())


def new(tmp_path,threshold=500.,spent=()):
    signer=Ed25519PrivateKey.generate()
    sensor=Ed25519PrivateKey.generate()
    plan=key('monitor')
    cycle=key('segment')
    ids=tuple(Allocation(key(i),key(('g',i//2)),'monitor','monitor',cycle,key('model'),key(('setup',i)))
              for i in range(6))
    stamp=time.time_ns()
    prev='0'*64
    reg=Registry(signer.public_key().public_bytes_raw(),plan,prev,stamp,ids,
                 signer.sign(envelope('allocation',plan,prev,stamp,ids)))
    session=l.LockedMonitor.begin(tmp_path/'journal',reg,allocator=reg.key,allocation_root=reg.root,
           sensor_key=sensor.public_key().public_bytes_raw(),sensor_program=key('sensor program'),
           model=key('model'),schedule=[(key(('g',i)),[key(2*i),key(2*i+1)]) for i in range(3)],
           segment=cycle,reference={k:.5 for k in CHANNELS},threshold=threshold,conditional_nulls=True,spent=spent)
    return session,sensor


def issue(run,head):
    return run.issue(head,time.time_ns(),key(('frame',head)),l.Estimate(.9,(.95,.05),.99,.1,.9))


def observed(run,signer,lock,value):
    return run.observe(lock,value,signer.sign(l.message(run.root,lock,value)))


def reading(i):
    stamp=time.time_ns()
    return l.Reading(stamp,stamp,key(('reply',i)),True,0,True,True)


def test_crash_and_truncation_do_not_reset_a_charge(tmp_path):
    assert not missing(l)
    run,signer=new(tmp_path)
    a=issue(run,run.root)
    recovery=l.LockedMonitor(run.folder,run.root)
    assert recovery.inspect(a)['charged']==1 and recovery.inspect(a)['pending']
    with pytest.raises(ValueError):issue(recovery,a)
    with pytest.raises(ValueError):issue(recovery,run.root)
    b=observed(recovery,signer,a,reading(0))
    assert recovery.inspect(b)['blocks']==0
    c=issue(recovery,b)
    d=observed(recovery,signer,c,reading(1))
    first=recovery.inspect(d)
    assert first['blocks']==1 and first['charged']==2 and not first['alarm']
    with pytest.raises(ValueError):new(tmp_path/'second',spent=first['spent'])
    recovery._record(3).unlink()
    with pytest.raises(ValueError):recovery.inspect(d)


def test_model_cannot_manufacture_witness_or_use_early_observation(tmp_path):
    run,signer=new(tmp_path)
    early=reading(0)
    a=issue(run,run.root)
    with pytest.raises(ValueError):observed(run,signer,a,early)
    y=reading(1)
    sig=signer.sign(l.message(run.root,a,y))
    with pytest.raises(ValueError):run.observe(a,replace(y,response=False),sig)
    with pytest.raises(ValueError):observed(run,Ed25519PrivateKey.generate(),a,y)
    with pytest.raises(ValueError):observed(run,signer,a,replace(y,transport=False,hold=0))
    b=run.observe(a,y,sig)
    c=issue(run,b)
    with pytest.raises(ValueError):run.observe(c,y,sig)
    with pytest.raises(ValueError):observed(run,signer,c,reading(1))
    with pytest.raises(TypeError):replace(y,external_truth=True)


def test_missing_blocks_and_alarms_never_pick_a_repair(tmp_path):
    run,signer=new(tmp_path,threshold=1.1)
    a=issue(run,run.root)
    b=observed(run,signer,a,replace(reading(0),hold=None,response=False))
    assert not run.inspect(b)['alarm']
    c=issue(run,b)
    d=observed(run,signer,c,replace(reading(1),response=False))
    state=run.inspect(d)
    assert state['alarm'] and state['decision'] is None and state['suspended']==['forecast']
    assert state['history'][0]['conditional_arl_floor'] is None
    with pytest.raises(ValueError):issue(run,d)


def test_distinct_packets_and_finite_schedule(tmp_path):
    run,signer=new(tmp_path)
    pin=run.root
    for i in range(6):
        if i:
            with pytest.raises(ValueError):
                run.issue(pin,time.time_ns(),key(('frame',run.root)),l.Estimate(.9,(.95,.05),.99,.1,.9))
        pin=issue(run,pin)
        pin=observed(run,signer,pin,reading(i))
    state=run.inspect(pin)
    assert state['exhausted'] and state['blocks']==3 and state['charged']==6 and not state['alarm']
    with pytest.raises(ValueError):issue(run,pin)
