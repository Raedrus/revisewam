from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import pytest
from training.revision_v21.invocation import WIDTH,START,CONTINUE
from training.revision_v22 import joint,joint_audit
from training.revision_v22.contracts import load,PANEL
from training.revision_v22.events import SKILLS


def test_joint_scope_separate_from_combined_permission():
    assert all(joint.eligible().values())
    assert not load(joint.entry_audit.RESULT)['eligible_for_motor_qualification']
    rows=joint.allocate(load(joint.PLAN))
    assert len(rows)==168 and all(r['mode']=='flat2' for r in rows)
    assert len({r['group'] for r in rows})==6
    assert len({r['match'] for r in rows})==84
    assert {tuple(r['goal']) for r in rows}=={(p.x,p.z) for p in PANEL}
    assert set(r['arm'] for r in rows)=={'anchor','both'}


def test_isolated_suffix_and_no_reentry():
    calls=[]
    def emit(p,x,mode):
        calls.append(mode)
        return np.ones(WIDTH,np.float32),'test'
    actor=NS(predict=emit,identity='id')
    system=joint.Actors(actor,actor)
    system.predict(NS(stage=1),None,'P1')
    result,_=system.predict(NS(stage=2),None,'P1')
    system.predict(NS(stage=2),None,'P1')
    assert calls==['P1',START,CONTINUE] and result[-1]==1 and not result[280:-1].any()
    with pytest.raises(ValueError):system.predict(NS(stage=1),None,'P1')


def test_reduction_keeps_settlement_outside_learned_actions():
    m=dict(stage=np.array([0,0,1,2,2]+[3]*45),targets=np.zeros((50,9)))
    info=dict(arrived=True,boundaries=dict(lift=2,arrival=3,withdrawal=5),status='withdrawn')
    turns=joint_audit.turns(m,info)
    assert tuple(t.skill for t in turns)==SKILLS and turns[-1].end==5
    assert turns[-1].handoff is True
    m['targets']=m['targets'][:-1]
    with pytest.raises(ValueError):joint_audit.turns(m,info)
