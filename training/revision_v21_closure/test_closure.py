from collections import Counter
from unittest.mock import patch
import numpy as np
import pytest
from . import collect as a, measure as b
from .compatibility import inside
from training.revision_v21 import gate_adapter

def allocation():
    return a.allocate(a.load(a.PROTOCOL),a.load(a.PLAN),set())

def test_disjoint_and_crossed():
    rows=allocation()
    assert len(rows)==112 and len({r['slot'] for r in rows})==112
    assert Counter(r['group'] for r in rows).most_common()==[(g,28) for g in dict.fromkeys(r['group'] for r in rows)]
    assert len({(r['group'],r['layout'],r['mode'],*r['goal']) for r in rows})==112
    assert all(r['role']=='closure_handoff' and r['gap']==(16 if r['mode']=='flat2' else None) for r in rows)
    assert rows==a.load(a.LEDGER)['rows']

def test_no_reuse():
    with pytest.raises(ValueError,match='Reused jitter'):
        a.allocate(a.load(a.PROTOCOL),a.load(a.PLAN),{tuple(allocation()[2]['jitter'])})

def test_stop_before_placement():
    with pytest.raises(a.Arrived):
        a.stop(None,None)

def test_hull_is_diagnostic():
    cloud=[{'x':[1.,*z],'error_mm':0} for z in [(0.,0.),(1.,0.),(0.,1.)]]
    assert inside([.5,.5],cloud)==dict(hull=True,box=True)
    assert inside([.99,.99],cloud)==dict(hull=False,box=True)
    assert inside([2.,.5],cloud)==dict(hull=False,box=False)

def test_missing_depth_or_invalid_are_different():
    rows=[dict(valid=v,pose=None,incumbent=True,checked=dict(accepted=vote,blackout=None,truncate=None,occlude=None))
          for v,vote in [(None,True),(False,True),(True,None)]]
    result=b.summary([dict(status='handoff_only')]*3,rows,a.load(a.ref.PLAN)['qualification'])
    assert not result['H2']['passed']
    assert result['H2']['unknown_accepted']==1 and result['H2']['false_accept']==1
    assert result['H2']['coverage']==0 and result['always']['coverage']==1

def test_faults_never_change_the_source():
    w=np.ones((960,1280,3),dtype=np.uint8)
    x=np.full_like(w,2)
    q=np.zeros((5,9),np.float32)
    for name in ('blackout','occlude','truncate'):
        u,v,h=b.corrupt((w,x,q),name)
        assert np.any(u!=w) and h is q
    assert w.min()==1 and x.min()==2
    with pytest.raises(TypeError):
        gate_adapter.payload(w,x,q,{'shift':1})
    with pytest.raises(ValueError):
        gate_adapter.payload(w,x,q[:4])

def test_causal_stop_does_not_peek_at_future():
    def stream():
        yield dict(id=0)
        yield dict(id=1)
        raise AssertionError('Late observation requested')
    with patch.object(b,'packet',lambda r:(r['id'],)):
        out=b.scan(stream(),lambda k:dict(checked=bool(k)))
    assert [r['id'] for r in out]==[0,1]

def test_conditional_enrollment():
    from .nominal import assign,PROTOCOL
    cfg=a.load(PROTOCOL)
    plan=a.load(a.PLAN)
    assert not assign([],plan,cfg,set())
    one=assign(['flat2'],plan,cfg,set())
    assert len(one)==84 and all(r['mode']=='flat2' for r in one)
    both=assign(['free','flat2'],plan,cfg,set())
    assert [r for r in both if r['mode']=='flat2']==one
    assert len({r['group'] for r in both})==12
    assert all(n==2 for n in Counter(r['match'] for r in both).values())
    with pytest.raises(ValueError):
        assign(['free','free'],plan,cfg,set())

def test_unknowns_do_not_supply_negative_evidence():
    known=[]
    for i in range(8):
        p=dict(centre_mm=[0.,0.,0.],axis=[0.,1.,0.])
        known.append(dict(group=str(i//2),valid=True,pose=p,incumbent=True,
            checked=dict(**p,accepted=True,blackout=None,occlude=None,truncate=None)))
    fail=dict(valid=None,pose=None,incumbent=True,checked=dict(accepted=None,blackout=None,occlude=None,truncate=None))
    rule=a.load(a.ref.PLAN)['qualification']
    evaluate=lambda more:b.summary([dict(status='handoff_only')]*10,known+more,rule)['H2']['passed']
    assert not evaluate([fail,fail])
    bad=dict(fail,valid=False)
    assert evaluate([bad,bad])
    assert not evaluate([bad,dict(fail,checked=dict(fail['checked'],accepted=True))])
    assert not evaluate([bad,dict(bad,checked=dict(bad['checked'],accepted=True))])

def test_wrist_unavailability_is_not_measured_failure():
    from .feasibility import reason
    h=dict(accepted=None,view_status=['housing','clear'],before_projection=None)
    assert reason(dict(checked=h))=='wrist_housing'
    assert reason(dict(checked=dict(h,view_status=['clear','clear'],before_projection=True)))=='workspace_veto'
    assert reason(dict(checked=dict(h,accepted=False)))=='negative'

def test_no_early_credit_for_unsafe_or_unresolved_options():
    from .feasibility import timing
    r=dict(group='shared',early_call=True,early_valid=True,motor_veto=False,same_target=False,
           tested=1,ticks_to_end=5,tip_mm=0.7,arm_mrad=2.1,call=True)
    result=timing([r,r,dict(r,early_valid=None),dict(r,early_valid=False),dict(r,motor_veto=True),
                   dict(r,same_target=True),dict(r,early_call=False)])
    assert result['starts']==7 and result['early']==6 and result['valid']==4
    assert result['wrong']==1 and result['unknown']==1
    assert result['distinct']==2 and result['parents']==1

def test_equal_authority_and_disjoint_family_diagnostics():
    from .feasibility import distribution
    rows=[dict(group='one',layout='OI',goal=[x,13],lifted=True,arrived=True,valid=v,call=choice,
               status='handoff_only',reason='a',ref_reason='b',lift_view='clear',early_call=False,tested=0)
          for x,v,choice in [(0,None,None),(-12,True,True),(12,False,True),(32,True,False)]]
    d=distribution(rows,.75)
    assert d['authorizations_needed']==3 and d['accepted']==2 and d['shortfall']==1
    assert d['menus'][0]['center_blocked'] and d['menus'][0]['eligible']==[[-12,13]]

def test_never_steer_from_physical_evaluator():
    import ast
    from .compatibility import C
    for path in C.glob('*.py'):
        if path.name.startswith('test'):continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                assert not any(k in (node.module or '') for k in ('terminal','fixture_seat_evaluation','inspector_teacher'))
            if isinstance(node,ast.Attribute):
                assert node.attr not in {'audit_only','score_terminal','root_link_state_w','read_ground_truth'}
