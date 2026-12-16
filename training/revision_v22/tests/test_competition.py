"""Transactional software proof with fabricated bits. Never an autonomous physical result."""
from dataclasses import replace
import pytest
from training.revision_v22.compatibility import closure,roots,validate,STUDIES,FIELDS,GRAPH
from training.revision_v22.backend import Store
from training.revision_v22.forks import Competition,Score,Admission
from training.revision_v22.contracts import digest


def key(v):return digest(str(v).encode())


def setup(path):
    s=Store(path/'store')
    parts={k:k.encode() for k in FIELDS}
    before=s.snapshot(parts)
    models={}
    proofs={}
    for name in STUDIES['C1']:
        affected=closure(roots('C1',name))
        after=s.snapshot(parts|{k:(k+name).encode() for k in affected})
        b=dict(after.entries)
        proofs[name]={k:s.attach(name,k,before.identity,{i:b[i] for i in GRAPH if k in GRAPH[i]},
                                b[k],b'software only') for k in affected}
        models[name]=after.identity
    competition=Competition(path/'case',s)
    admission=Admission(.05,1.,.25,20,{name:[i,1] for i,name in enumerate(models)})
    root=competition.start(alarm=key('alarm'),study='C1',parent=before.identity,children=models,
           proofs=proofs,policy=None,prior_slots=[],excluded=[],budgets={'SELECT':[30,30],'VERIFY':[30,30]},
           threshold=.01,admission=admission,practice=12,max_interactions=492,authority=key('same'))
    return competition,models,proofs,root


def panel(models,role,old=False):
    for name in models if role=='SELECT' else ('KEEP','EXTEND'):
        for i in range(60):
            group=key(('SELECT' if old else role,i))
            yield Score(role,group,key((role,i,name)),group,'new' if i<30 else 'protected',
                        name,models[name],key('same'),None)


def complete(c,m,root,role,loss=False):
    seats=list(panel(m,role))
    lease=c.reserve(root,role,seats)
    def vote(x):
        if x.partition=='new':return x.arm=='EXTEND'
        return None if loss and x.arm=='EXTEND' else True
    return c.submit(root,role,lease,[replace(x,sensor_y=vote(x)) for x in seats])


def test_commit_corruption_and_permanent_charges(tmp_path):
    c,m,p,root=setup(tmp_path)
    assert complete(c,m,root,'SELECT')=='EXTEND'
    assert c.active(root)==m['KEEP']
    with pytest.raises(ValueError):
        c.reserve(root,'VERIFY',list(panel(m,'VERIFY',True)))
    assert complete(c,m,root,'VERIFY')=='EXTEND'
    assert c.active(root)==m['EXTEND'] and c.charges(root)==492
    path=c.store.path/'objects'/p['EXTEND']['extra']['target']
    save=path.read_bytes()
    path.write_bytes(b'corrupted')
    assert c.active(root)==m['KEEP']
    path.write_bytes(save)
    assert c.active(root)==m['KEEP'] and c.charges(root)==492


def test_stale_dependencies_and_interruption(tmp_path):
    c,m,p,root=setup(tmp_path)
    p['EXTEND']['extra_codes']['inputs']['extra']=key('stale')
    with pytest.raises(ValueError):
        validate('C1','EXTEND',c.store.verify(m['KEEP']),c.store.verify(m['EXTEND']),p['EXTEND'])
    assert {'capability','dynamics','entry','qualification','archive_compatibility','memory'}<=closure({'grasp'})
    with pytest.raises(ValueError):
        roots('C1','POLICY','place')
    c.reserve(root,'SELECT',list(panel(m,'SELECT')))
    c.interrupt(root)
    with pytest.raises(ValueError):
        c.reserve(root,'SELECT',list(panel(m,'SELECT')))
    assert c.active(root)==m['KEEP'] and c.charges(root)==372


def test_unknown_protected_after_selection_is_adverse(tmp_path):
    c,m,_,root=setup(tmp_path)
    assert complete(c,m,root,'SELECT')=='EXTEND'
    assert complete(c,m,root,'VERIFY',loss=True)=='KEEP'
    assert c.active(root)==m['KEEP']
    with pytest.raises(ValueError):
        c.reserve(root,'VERIFY',list(panel(m,'VERIFY')))
