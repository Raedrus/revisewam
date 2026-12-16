"""Software-only comparison tests. Fictional sensor traces and test keys, no physical qualification."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np
import pytest
from training.revision_v21.admission import Admission
from training.revision_v22 import events,sensor_panel as panel
from training.revision_v22.compatibility import FIELDS,STUDIES,closure,roots,GRAPH
from training.revision_v22.backend import Store
from training.revision_v22.registry import Allocation,Source,envelope,Registry
from training.revision_v22.contracts import serial,digest
from training.revision_v22.lip_launch import missing


def key(obj):return digest(str(obj).encode())


def keys():
    a,b,c=[Ed25519PrivateKey.generate() for _ in range(3)]
    trust=panel.Authority(*(k.public_key().public_bytes_raw().hex() for k in (a,b,c)),
                key('visual'),key('same actions'),key('replay'),'0'*64)
    return SimpleNamespace(a=a,b=b,c=c,trust=trust)


@pytest.fixture
def test_keys(monkeypatch):
    k=keys()
    # Keep synthetic arrays tiny. Neither patches nor test keys are present in the gate.
    monkeypatch.setattr(panel.reviewer,'SHAPE',(4,4,4,3))
    monkeypatch.setattr(panel.reviewer,'verify_reviewer',lambda:k.trust.reviewer)
    monkeypatch.setattr(events,'lift_ok',lambda q:True)
    monkeypatch.setattr(events,'tip_pose',lambda q:([0.,0.,.11],None,None))
    def read(rgb):
        return panel.reviewer.Review(digest(rgb.tobytes()),k.trust.reviewer,
                                    ('m','s','u')[int(rgb[-1,0,0,0])])
    @contextmanager
    def clean():
        yield read
    monkeypatch.setattr(panel.reviewer,'clean',clean)
    k.read=read
    return k


def example(k,slot,scope,i,value=1,low=False):
    q=np.zeros((51,9),'<f4')
    q[:4,7:]=.011
    q[4:,7:]=.03
    u=q[1:].copy()
    if low:q[-1,7:]=.011
    seq=(events.Invocation('GRASP',0,1,'finish'),events.Invocation('CARRY',1,2,'finish'),
         events.Invocation('PLACE',2,5,'finish',True))
    t=panel.Trace(slot.slot,seq,'withdrawn',q.tobytes(),u.tobytes(),u.tobytes(),
           bytes.fromhex(key((scope,i)))*3,bytes([value])*96,key((i,'journal')))
    proof=k.b.sign(panel.trace_statement(k.trust,scope,slot,t))
    return panel.Attested(t,proof)


def test_sensor_score_rejects_unregistered_or_foreign_evidence(test_keys):
    k=test_keys
    scope=key('new')
    assert not missing(panel)
    row=panel.Score('SELECT',key(0),key(1),key(2),'new','KEEP',key(3),k.trust.key,None)
    def source(t):return Source(row.slot,'complete',5,9,t.payload,(digest(t.before),),(1,))
    def evaluate(p,reader=k.read):
        return panel.adjudicate(k.trust,scope,row,source(p.trace),p,reader)[0]
    p=example(k,row,scope,0)
    assert evaluate(p) is True
    assert evaluate(example(k,row,scope,0,value=2)) is None
    assert evaluate(example(k,row,scope,0,value=0)) is False
    low=example(k,row,scope,0,low=True)
    decision,audit=panel.adjudicate(k.trust,scope,row,source(low.trace),low,k.read)
    assert decision is False and audit['review']['answer']=='s' and not audit['events']['S']['eligible']
    abort=replace(p.trace,termination='abort')
    aborted=panel.Attested(abort,k.b.sign(panel.trace_statement(k.trust,scope,row,abort)))
    y,audit=panel.adjudicate(k.trust,scope,row,replace(source(abort),state='abort'),aborted,k.read)
    assert y is False and audit['review']['answer']=='s' and not audit['events']['S']['eligible']
    with pytest.raises(ValueError):evaluate(p,lambda x:replace(k.read(x),instrument=key('sim')))
    with pytest.raises(ValueError):evaluate(p,lambda x:replace(k.read(x),pixels=key('different')))
    with pytest.raises(ValueError):evaluate(replace(p,signature=k.c.sign(b'invalid')))
    with pytest.raises(ValueError):evaluate(replace(p,trace=replace(p.trace,settled=bytes(96))))
    with pytest.raises(ValueError):replace(p.trace,applied=bytes(len(p.trace.applied)))
    with pytest.raises(ValueError):panel.adjudicate(k.trust,scope,row,source(p.trace),True,k.read)
    with pytest.raises(ValueError):panel.trace_statement(k.trust,scope,replace(row,sensor_y=True),p.trace)
    with pytest.raises(ValueError):replace(k.trust,replay=k.trust.scorer)
    with pytest.raises(TypeError):replace(p.trace,terminal_grade=True)
    stop=Source(row.slot,'interrupted',5,9,key('lost'),(),())
    assert panel.adjudicate(k.trust,scope,row,stop,None,k.read)[0] is None
    with pytest.raises(ValueError):panel.adjudicate(k.trust,scope,row,stop,p,k.read)


def make_case(path,k):
    s=Store(path/'store')
    parts={name:name.encode() for name in FIELDS}
    before=s.snapshot(parts)
    models={}
    dependencies={}
    for name in STUDIES['C1']:
        affected=closure(roots('C1',name))
        child=s.snapshot(parts|{field:(field+name).encode() for field in affected})
        ids=dict(child.entries)
        dependencies[name]={field:s.attach(name,field,before.identity,
              {i:ids[i] for i in GRAPH if field in GRAPH[i]},ids[field],b'synthetic') for field in affected}
        models[name]=child.identity
    c=panel.SensorCompetition(path/'case',s,k.trust)
    rule=Admission(.05,1.,.25,20,{name:[i,1] for i,name in enumerate(models)})
    root=c.start(alarm=key('alarm'),study='C1',parent=before.identity,children=models,
        proofs=dependencies,policy=None,prior_slots=[],excluded=[],budgets={'SELECT':[30,30],'VERIFY':[30,30]},
        threshold=.01,admission=rule,practice=12,max_interactions=492,authority=k.trust.key)
    return c,models,root


def cohort(c,models,root,k,role,prior=()):
    slots=[]
    for i in range(60):
        g=key((role,i))
        for name in models if role=='SELECT' else ('KEEP','EXTEND'):
            slots.append(panel.Score(role,g,key((role,i,name)),g,'new' if i<30 else 'protected',
                                     name,models[name],k.trust.key,None))
    lease=c.reserve(root,role,slots)
    cycle=key((role,root))
    scope=panel.schedule(root,role,lease,cycle)
    allocations=tuple(Allocation(r.slot,r.group,role,'pair',cycle,r.model,r.match) for r in slots)
    before=prior[-1].head if prior else '0'*64
    now=prior[-1].last+1 if prior else 100
    book=Registry(k.a.public_key().public_bytes_raw(),scope,before,now,allocations,
                  k.a.sign(envelope('allocation',scope,before,now,allocations)),prior=prior)
    data=[]
    for i,r in enumerate(slots):
        data.append(example(k,r,scope,i,int(r.partition=='protected' or r.arm=='EXTEND')))
        t=data[-1].trace
        item=Source(r.slot,'complete',now+1,now+2,t.payload,(digest(t.before),),(int(key(r.slot)[:16],16),))
        now+=3
        book.ingest(item,now,k.a.sign(envelope('source',scope,book.head,now,(item,))))
    book.freeze(book.head)
    proof=k.a.sign(serial(panel.inventory(book)))
    return (root,role,lease,cycle,book,book.head,proof),data


def test_end_to_end_select_verify_and_tamper(tmp_path,test_keys):
    k=test_keys
    c,models,root=make_case(tmp_path,k)
    args,records=cohort(c,models,root,k,'SELECT')
    with pytest.raises(ValueError):c.submit(root,'SELECT',args[2],[])
    with pytest.raises(ValueError):c.submit_sensor_panel(*args,records,k.a)
    with pytest.raises(ValueError):c.submit_sensor_panel(*args[:-1],k.a.sign(b'wrong'),records,k.c)
    with pytest.raises(ValueError):c.submit_sensor_panel(*args,records[:-1],k.c)
    with pytest.raises(ValueError):c.submit_sensor_panel(*args,[records[1],*records[1:]],k.c)
    assert c.submit_sensor_panel(*args,records,k.c)=='EXTEND'
    assert c.active(root)==models['KEEP']
    v,extra=cohort(c,models,root,k,'VERIFY',(args[4],))
    with pytest.raises(ValueError):c.submit_sensor_panel(*v,records[:len(extra)],k.c)
    assert c.submit_sensor_panel(*v,extra,k.c)=='EXTEND'
    assert c.active(root)==models['EXTEND']
    assert c.charges(root)==492
    file=c.path/'SELECT-sensors.json'
    old=file.read_bytes()
    file.write_bytes(old.replace(b'"whole_task"',b'"forged"'))
    assert file.read_bytes()!=old
    assert c.active(root)==models['KEEP']
    file.write_bytes(old)
    assert c.active(root)==models['KEEP']
    assert c.charges(root)==492


def test_alarm_costs_and_pending_forecast_cannot_be_bypassed(tmp_path,test_keys):
    import time
    from training.revision_v22.alarm_round import AlarmRound
    from training.revision_v22.monitor_lock import LockedMonitor,Estimate,Reading,message
    from training.revision_v22.monitor import CHANNELS
    k=test_keys
    base,models,old=make_case(tmp_path/'template',k)
    config=base.manifest(old)
    cycle=key('alarm segment')
    allocations=(Allocation(key('monitor slot'),key('alarm parent'),'monitor','monitor',cycle,
                            models['KEEP'],key('early reset')),)
    stamp=time.time_ns()
    previous='0'*64
    book=Registry(k.a.public_key().public_bytes_raw(),key('plan'),previous,stamp,allocations,
              k.a.sign(envelope('allocation',key('plan'),previous,stamp,allocations)))
    monitor=LockedMonitor.begin(tmp_path/'monitor',book,allocator=book.key,allocation_root=book.root,
            sensor_key=k.c.public_key().public_bytes_raw(),sensor_program=key('test scoring'),
            model=models['KEEP'],schedule=[(key('alarm parent'),[key('monitor slot')])],
            segment=cycle,reference={ch:.5 for ch in CHANNELS},threshold=1.1,conditional_nulls=False,spent=())
    head=monitor.issue(monitor.root,time.time_ns(),key('input'),Estimate(.9,(.9,.1),.99,.1,.9))
    c=AlarmRound(tmp_path/'triggered',base.store,k.trust,monitor.root,monitor.folder)
    args=dict(study='C1',parent=models['KEEP'],children=models,proofs=config['dependencies'],
              policy=None,prior_slots=[],excluded=[],budgets=config['budgets'],threshold=.01,
              admission=Admission(**config['admission']),practice=12,max_interactions=493,authority=k.trust.key)
    with pytest.raises(ValueError):c.start(head=head,**args)
    stamp=time.time_ns()
    reply=Reading(stamp,stamp,key('sensor reply'),True,0,False,True)
    head=monitor.observe(head,reply,k.c.sign(message(monitor.root,head,reply)))
    with pytest.raises(ValueError):c.start(head=head,**dict(args,max_interactions=492))
    with pytest.raises(ValueError):c.start(head=head,**dict(args,parent=models['EXTEND']))
    with pytest.raises(ValueError):c.start(head=head,alarm=key('fake'),**args)
    root=c.start(head=head,**args)
    assert c.charges(root)==13
    assert key('alarm parent') in c.manifest(root)['excluded']
    assert key('monitor slot') in c.manifest(root)['prior_slots']
    duplicate=AlarmRound(tmp_path/'retry',base.store,k.trust,monitor.root,monitor.folder)
    with pytest.raises(ValueError):duplicate.start(head=head,**args)
    registered,sensors=cohort(c,models,root,k,'SELECT')
    assert c.submit_sensor_panel(*registered,sensors,k.c)=='EXTEND'
    assert c.active(root)==models['KEEP']
    verification,motion=cohort(c,models,root,k,'VERIFY',(registered[4],))
    assert c.submit_sensor_panel(*verification,motion,k.c)=='EXTEND'
    assert c.active(root)==models['EXTEND'] and c.charges(root)==493
    path=monitor._record(1)
    blob=path.read_bytes()
    path.unlink()
    assert c.active(root)==models['KEEP']
    path.write_bytes(blob)
    assert c.active(root)==models['KEEP'] and c.charges(root)==493
