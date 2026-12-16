"""Artificial unit tests. No task record, seating outcome or live update."""
from dataclasses import replace
import pytest
import torch
from training.revision_v22 import monitor,revision
from training.revision_v22.contracts import check,serial,digest,load,PANEL
from training.revision_v22.forks import Competition,Score,Admission
from training.revision_v22.compatibility import closure,roots,STUDIES,FIELDS,GRAPH
from training.revision_v22.backend import Store
from training.revision_v221b import panel


def key(*parts):
    return digest(serial(parts))


def setup(path):
    store=Store(path/'synthetic')
    components={k:serial([k,0]) for k in FIELDS}
    old=store.snapshot(components)
    slots=[(key('alarm-parent',i),[key('alarm-slot',i)]) for i in range(12)]
    m=monitor.Monitor(old.identity,{k:.5 if k=='representation' else .2 for k in monitor.CHANNELS},
                        10.,slots,conditional_nulls=False,segment=key('unit-test'))
    for j,(parent,(slot,)) in enumerate(slots):
        f=monitor.Forecast(slot,old.identity,3*j+1,3*j+2,1.,(.99,.01),1.,1.,1.)
        y=monitor.Response(digest(serial(monitor.asdict(f))),3*j+3,True,1,True,True)
        block=m.observe(parent,[(f,y)])
        if m.alarmed:break
    assert block['crossing']==['forecast'] and block['conditional_arl_floor'] is None
    models={}
    proofs={}
    for candidate in STUDIES['C1']:
        touched=closure(roots('C1',candidate))
        after=store.snapshot(components|{k:serial([k,candidate]) for k in touched})
        entries=dict(after.entries)
        proofs[candidate]={k:store.attach(candidate,k,old.identity,{i:entries[i] for i in GRAPH if k in GRAPH[i]},
                        entries[k],b'mock dependency only') for k in touched}
        models[candidate]=after.identity
    c=Competition(path/'closed',store)
    authority=key('panel')
    root=c.start(alarm=m.previous,study='C1',parent=old.identity,children=models,
           proofs=proofs,policy=None,prior_slots=[s[0] for _,s in slots],excluded=[p for p,_ in slots],
           budgets={'SELECT':[30,30],'VERIFY':[30,30]},threshold=.01,
           admission=Admission(.05,1.,.25,1,{a:[1,1] for a in models}),
           practice=0,max_interactions=480,authority=authority)
    return c,root,models,authority


def menu(shifted,adapted):
    # In this artificial task only the refined state changes the winning option.
    p=torch.ones(7,1)
    r=torch.tensor([.9,.1]).expand(7,1,2)
    q=torch.tensor([[[1.,0.]],[[0.,1.]]]+[[[.1,.1]]]*5)
    if shifted and adapted:r=r.flip(-1)
    return tuple(revision.Factors(torch.ones(7),p,r,q,'toy').values().tolist())


def stage(c,root,models,authority,role):
    names=list(models) if role=='SELECT' else ['KEEP',c.replay(c.manifest(root),'SELECT')]
    rows=[]
    plans=[]
    for name in names:
        for i in range(60):
            group=key(role,'group',i)
            slot=key(role,'slot',i,name)
            rows.append(Score(role,group,slot,group,'new' if i<30 else 'protected',
                              name,models[name],authority,None))
            plans.append(panel.Forecast(slot,models[name],key(group,'mock'),100,
                    menu(i<30,name=='EXTEND'),(None,)*7))
    lease=c.reserve(root,role,rows)
    proof=panel.lock(c,root,role,lease,plans)
    # No outcome attached until every plan in this panel has been recorded.
    records=load(c.path/(role+'-options.json'))['records']
    observations=[]
    for row in rows:
        chosen=records[row.slot]
        goal=tuple(chosen['goal'])
        wanted=PANEL[1 if row.partition=='new' else 0]
        observations.append(panel.Observation(row.slot,digest(serial(chosen)),101,goal,
                        key(row.slot,'feedback'),goal==(wanted.x,wanted.z)))
    return lease,proof,observations


@pytest.mark.parametrize('veto',[False,True])
def test_monitor_cannot_select_and_wrong_goal_cannot_get_credit(tmp_path,veto):
    c,root,models,authority=setup(tmp_path)
    lease,proof,obs=stage(c,root,models,authority,'SELECT')
    assert c.active(root)==models['KEEP']
    for bad in [dict(goal=(0,17)),dict(observed=100),dict(choice=key('spoof')),dict(receipt=obs[1].receipt)]:
        with pytest.raises(ValueError):
            panel.submit(c,root,'SELECT',lease,proof,[replace(obs[0],**bad)]+obs[1:])
    decision,first=panel.submit(c,root,'SELECT',lease,proof,obs)
    assert decision==panel.replay(c,root,'SELECT',first)=='EXTEND'
    assert c.active(root)==models['KEEP'] and c.charges(root)==360
    lease,proof,verify=stage(c,root,models,authority,'VERIFY')
    with pytest.raises(ValueError):
        panel.submit(c,root,'VERIFY',lease,proof,[replace(verify[0],receipt=obs[0].receipt)]+verify[1:],
                     selection=first)
    if veto:verify[-1]=replace(verify[-1],sensor_y=None)
    winner,second=panel.submit(c,root,'VERIFY',lease,proof,verify,selection=first)
    assert winner==panel.replay(c,root,'VERIFY',second)==('KEEP' if veto else 'EXTEND')
    assert c.active(root)==models[winner] and c.charges(root)==480
    with pytest.raises(ValueError):panel.replay(c,root,'VERIFY',first)


def test_abstention_and_support():
    p=panel.Forecast(key(1),key(2),key(3),1,(None,)*7,('no-support',)*7)
    assert p.record()['goal'] is None
    assert replace(p,values=(.7,)+(None,)*6,reasons=(None,)+p.reasons[1:]).record()['goal']==[-12,13]
    with pytest.raises(ValueError):replace(p,values=(1.,)*7).record()
