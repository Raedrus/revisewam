"""Metamorphic controls and fail-closed checks, with no simulator imports."""
import ast
import math
import numpy as np
import pytest
import torch
from training.revision_v2.actors import SkillActor
from training.revision_v2.contracts import load
from . import kernel, contour, optics_worker as wire, solver, common, analysis, optics
from .fit import samples
from .local_worker import LocalCarry

def example():
    return {'arrival':{'h':12,'x':[[0,0],[0,0]],'y':[2.,4.]},
            'drift':{'h':12,'x':[[0,0]],'y':[-1.]}}

def test_preserves_prior_outside_support():
    prior=[3.,2.,-1.]
    assert kernel.predict(example(),prior,[5,4])==9.
    assert kernel.predict(example(),prior,[0,0])==4.5

def test_no_threshold_cliff_or_extra_authority():
    assert not kernel.admitted(kernel.predict(example(),[11.,0.,0.],[0,0]))
    assert all(kernel.admitted(x) for x in (-12,0,12))
    assert not any(kernel.admitted(x) for x in (-12.00001,12.00001,np.nan,np.inf))
    x=np.array([.2,.03])
    assert abs(kernel.residual(example(),x)-kernel.residual(example(),x+1e-8))<1e-5

def test_local_bounds_and_permutation():
    rng=np.random.default_rng(601)
    for k in range(50):
        coords=rng.normal(size=(12,2))
        vals=rng.normal(size=12)
        query=rng.uniform(-1,1,2)
        z=kernel.local(dict(x=coords,y=vals,h=12),query)
        assert min(0,min(vals))<=z<=max(0,max(vals))
        assert z==pytest.approx(kernel.local(dict(x=coords[::-1],y=vals[::-1],h=12),query))

def test_extra_information_and_bad_numbers_rejected():
    for value in (dict(outcome='seat'),dict(intent=2),dict(group='x'),dict(h=-1),dict(y=[np.nan,1.])):
        with pytest.raises(ValueError):
            kernel.local(dict(example()['arrival'],**value),[0.,0.])
    with pytest.raises(ValueError):
        kernel.residual(dict(example(),fixture='x'),[0,0])
    with pytest.raises(ValueError):
        kernel.residual(example(),[0,0,32])

def test_skip_missing_exposures_and_ignore_labels():
    data=[dict(x=[.1,.2],arrival=2,before=2.5,group='a'),dict(x=[0,1],group='b',arrival=-1),dict(before=2,group='d')]
    decorated=[dict(r,intent=[1,2],seat=True,pose=67,layout='OI',score=100) for r in data]
    assert len(samples(data,'arrival'))==2
    assert samples(data,'drift')==[dict(x=[.1,.2],group='a',target=.5)]
    for k in ('drift','arrival'):
        assert samples(data,k)==samples(decorated,k)

def test_leave_parent_out_never_rewards_sibling_lookup():
    data=[dict(x=[0.,0.],target=t,group=g) for g,t in [('a',1),('b',-1)] for _ in range(8)]
    cv=solver.reproduce(data,[12])
    assert cv['error'][12]==pytest.approx(1+8/9)
    with pytest.raises(ValueError):
        solver.train(data[:8],[4,12])

def test_motor_change_is_limited_to_horizontal_reference():
    anchor=SkillActor(1).eval()
    new=LocalCarry(anchor,example())
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in anchor.state_dict().items())
    p=torch.tensor([[.1,.1,.37,.72,.4,.2,1.]])
    entry=torch.rand((1,6))
    goal=torch.tensor([[.34,.115,0]])
    ctx=anchor.context(p,entry,goal)
    other=new.context(p,entry,goal)
    assert torch.equal(ctx[:,:6],other[:,:6]) and torch.equal(ctx[:,7:],other[:,7:])
    assert float((other-ctx)[0,6])==pytest.approx(.0015,abs=1e-7)

def test_enrollment_separation():
    prev=set()
    for role,file,seed,n,arms in [('motor_practice',common.SCHEDULE,2192704,12,['arrival']),
                ('hand_uncertainty',optics.JOBS,2192766,4,['arrival']),
                ('repair_comparison',optics.LEDGER,2192721,8,['arrival','conditioned','local'])]:
        rows=common.allocate(role,seed,n,arms,prev)
        assert rows==load(file)['rows']
        with pytest.raises(ValueError):
            common.allocate(role,seed,n,arms,prev)
    assert len(prev)==24

def test_clip_projects_intersections_without_inventing_an_endpoint():
    # Two identical projected squares with a horizontal cut through their center.
    face=np.array([[-1,-1],[0,-1],[1,-1],[1,0],[1,1],[0,1],[-1,1],[-1,0]],float)
    uv=np.vstack((face,face))
    assert np.allclose(contour.clip_support(uv,-2),contour.span(uv))
    assert np.allclose(contour.clip_support(uv,.2),contour.span(np.array([[-1,.2],[1,.2],[1,1],[-1,1]])))
    with pytest.raises(contour.Unseen):
        contour.clip_support(uv,2)

def test_readers_only_take_complete_wire():
    for b in (bytes(17),bytes(wire.WIRE+1),bytes(wire.WIRE-4)+np.float32(np.inf).tobytes()):
        with pytest.raises(ValueError):wire.decode(b)
    w,s,h=wire.decode(bytes(wire.WIRE))
    assert w.shape==s.shape==(960,1280,3) and h.shape==(5,9)

def test_uncertainty_counts_groups_and_unknowns():
    cases=[dict(group=g,errors={'untouched':{'partial':v,'full':None}}) for g,v in [('x',1),('x',4),('y',.2),('z',1)]]
    assert optics.margins(cases[:3])['partial']['radius'] is None
    assert optics.margins(cases)['partial']['radius']==4.
    assert optics.margins(cases)['full']['radius'] is None
    assert optics.admission({},None,2.) is None
    assert optics.admission({'center':[1.,2.,3.]},None,None) is None

def test_unknown_is_no_credit_on_protected_wins():
    old=dict(valid=True,matched=True,group='g')
    new=dict(valid=None,matched=True,group='g')
    p=analysis.pairs([dict(local=new,conditioned=old)],'conditioned')
    assert p['losses']==1 and p['gains']==0
    p=analysis.pairs([dict(local=dict(new,matched=False),conditioned=old)],'conditioned')
    assert p['paired']==0 and p['unmatched_protected']==1

def test_no_privileged_api_dependencies():
    for path in common.D.glob('*.py'):
        if path.name.startswith('test'):continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Attribute):
                assert node.attr not in {'score_terminal','root_link_state_w','contact_forces','audit_only','read_ground_truth'}
            if isinstance(node,ast.ImportFrom):
                assert not any(s in (node.module or '') for s in ('terminal','inspector_teacher','fixture_seat_evaluation'))
