"""Artificial timings, independent test keys and scores. No physical authority."""
import time
from dataclasses import replace,asdict
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from training.revision_v22 import staged_monitor as s,monitor as legacy
from training.revision_v22.backend import Store
from training.revision_v22.registry import Allocation,envelope
from training.revision_v22.sensor_panel import Authority
from training.revision_v22.lip_launch import missing


def key(v):return s.digest(str(v).encode())


def create(folder,threshold=500.,spent=()):
    host,sensor=[Ed25519PrivateKey.generate() for _ in range(2)]
    plan,cycle,model=map(key,['plan','shift','policy'])
    before='0'*64
    rows=tuple(Allocation(key(i),key(('block',i//2)),'monitor','monitor',cycle,model,key(('init',i)))
               for i in range(4))
    t=time.time_ns()
    book=s.Registry(host.public_key().public_bytes_raw(),plan,before,t,rows,
                    host.sign(envelope('allocation',plan,before,t,rows)))
    run=s.StagedMonitor.begin(folder/'staged',book,allocator=book.key,allocation_root=book.root,
           sensor_key=sensor.public_key().public_bytes_raw(),sensor_program=key('program'),
           model=model,schedule=[(key(('block',i)),[key(i*2),key(i*2+1)]) for i in range(2)],
           segment=cycle,reference={k:.5 for k in s.CHANNELS},threshold=threshold,
           conditional_nulls=True,spent=spent)
    return run,sensor


def start(run,head):
    return run.record(head,s.Pickup(key(('rgb',head)),time.time_ns(),.91,(.95,.05)))


def arrive(head,entry=True):
    t=time.time_ns()
    return s.Arrival(t,t,key(('arrival',head)),entry,0 if entry else None,entry)


def finish(head):
    t=time.time_ns()
    return s.Outcome(t,t,key(('withdrawal',head)),True,True)


def sign(run,k,pin,value):
    return run.record(pin,value,k.sign(s.message(run.root,pin,value)))


def perform(run,k,pin,enter=True):
    a=start(run,pin)
    r=arrive(a,enter)
    b=sign(run,k,a,r)
    if not enter:return b
    c=run.record(b,s.Placement(r.evidence,.45,.95,.99))
    return sign(run,k,c,finish(c))


def test_two_separate_causal_predictions_and_one_charge(tmp_path):
    assert not missing(s)
    run,k=create(tmp_path)
    old=arrive('old')
    a=start(run,run.root)
    with pytest.raises(ValueError):sign(run,k,a,old)
    with pytest.raises(ValueError):sign(run,k,a,finish(a))
    r=arrive(a)
    with pytest.raises(ValueError):sign(run,k,a,replace(r,hold=2))
    with pytest.raises(ValueError):sign(run,Ed25519PrivateKey.generate(),a,r)
    b=sign(run,k,a,r)
    with pytest.raises(ValueError):start(run,b)
    with pytest.raises(ValueError):sign(run,k,b,finish(b))
    with pytest.raises(ValueError):run.record(b,s.Placement(key('other'),.45,.95,.99))
    before=finish(b)
    c=run.record(b,s.Placement(r.evidence,.45,.95,.99))
    with pytest.raises(ValueError):sign(run,k,c,before)
    with pytest.raises(TypeError):replace(before,hidden_setup=True)
    recovery=s.StagedMonitor(run.folder,run.root)
    state=recovery.inspect(c)
    assert state['charged']==1 and state['pending'] and state['next_stage']=='Outcome'
    with pytest.raises(ValueError):run.inspect(b)
    d=sign(recovery,k,c,finish(c))
    assert not run.inspect(d)['pending'] and run.inspect(d)['charged']==1
    e=perform(run,k,d)
    state=run.inspect(e)
    assert state['blocks']==1 and state['charged']==2
    with pytest.raises(ValueError):create(tmp_path/'next',spent=tuple(state['spent']))
    (run.folder/'00000007.record').unlink()
    with pytest.raises(ValueError):run.inspect(e)


def test_rejected_arrival_keeps_charge_and_suspends_later_channels(tmp_path):
    run,k=create(tmp_path)
    head=perform(run,k,run.root,False)
    assert run.inspect(head)['next_stage']=='Pickup'
    with pytest.raises(ValueError):sign(run,k,head,finish(head))
    for i in range(3):head=perform(run,k,head)
    state=run.inspect(head)
    assert state['charged']==4 and state['exhausted']
    assert state['suspended']==['execution','forecast','representation','response']
    first,second=state['history']
    assert first['means']['availability']==.5 and second['means']['availability']==0
    assert first['means']['forecast'] is None and second['means']['forecast'] is not None
    assert second['statistics']['forecast'] is None and second['conditional_arl_floor'] is None
    with pytest.raises(ValueError):start(run,head)


def test_exact_detector_parity_on_complete_blocks_and_alarm_binding(tmp_path):
    run,k=create(tmp_path,1.1)
    cfg=run._spec()
    det=s.new_monitor(cfg)
    obs=[]
    for i in range(2):
        f=legacy.Forecast(key(i),cfg['model'],2,3,.91,(.95,.05),.45,.95,.99)
        y=legacy.Response(s.digest(s.serial(asdict(f))),4,True,0,True,True)
        obs.append((f,y))
    ref=det.observe(det.schedule[0][0],obs)
    trust=Authority(cfg['allocator'],key('replay'),cfg['sensor_key'],key('judge'),
                    key('budget'),key('command'),key('history'))
    round=s.StagedAlarmRound(tmp_path/'compare',Store(tmp_path/'store'),trust,run.root,run.folder)
    head=perform(run,k,run.root)
    with pytest.raises(ValueError):round._binding(head,cfg['model'])
    head=perform(run,k,head)
    state=run.inspect(head)
    assert state['alarm'] and state['decision'] is None
    for name in ('statistics','means','crossing','ranking','conditional_arl_floor'):
        assert state['history'][0][name]==ref[name]
    receipt=round._binding(head,cfg['model'])
    assert receipt['observed']==2 and receipt['crossing']==['representation']
    with pytest.raises(ValueError):round._binding(head,key('changed weights'))
    with pytest.raises(ValueError):start(run,head)
