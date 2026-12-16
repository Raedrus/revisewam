import numpy as np
import pytest
from training.revision_v22 import demo_support as d
from training.revision_v22.contracts import load


def test_controls_cannot_supply_targets():
    schedule=d.assign(load(d.PLAN))
    assert len(schedule)==40
    rows=[dict(r,positive=r['goal'][0]==12,demonstrated=True,status='control') for r in schedule]
    assert d.summarize(rows)[1]==[]
    for r in rows:
        if r['goal']==[22,13] and r['layout']=='OI':r['positive']=True
    assert d.summarize(rows)[1]==[]
    for r in rows:
        if r['goal']==[22,13]:r['positive']=True
    assert d.summarize(rows)[1]==[[22,13]]
    with pytest.raises(ValueError):d.summarize(rows[:-1])


def test_bad_step_has_no_teacher_privilege():
    q=np.array([.1,.1,.1,-1.,.1,1.,.1,.01,.01],np.float32)
    d.check_command(q,q.copy())
    unsafe=q.copy()
    unsafe[3]-=.1
    with pytest.raises(ValueError):d.check_command(q,unsafe)
