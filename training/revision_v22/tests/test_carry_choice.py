import numpy as np
import pytest
from training.revision_v22 import carry_choice as c


def test_fold_discards_all_children_before_solving(monkeypatch):
    rng=np.random.default_rng(5)
    parents=np.repeat(np.arange(18),4)
    sources=np.where(parents<12,'carry_response_fit','actor_rollin_fit')
    x=rng.normal(size=(72,4))
    z=rng.normal(size=(72,2))
    u=np.tile([[0.,0.],[-4.5,0.],[0.,7.5],[-4.5,7.5]],(18,1))
    y=np.c_[z+u,np.ones(72)]
    monkeypatch.setattr(c,'load',lambda p:dict(delta_mm=dict(arrival=[0.,0.,0.])))
    prior=dict(endpoint=[],support=[],radius=1.,coefficient=[])
    data=x,z,u,y,parents,sources
    a=c.cross_fit(data,17,prior)
    x[-4:]=np.nan
    z[-4:]=np.nan
    u[-4:]=np.nan
    y[-4:]=np.nan
    assert c.cross_fit(data,17,prior)==a
    with pytest.raises(ValueError):c.cross_fit(data,0,prior)


def test_unknown_and_old_lost_possibility_block():
    rows=[dict(slot=i,group=i//16,layout=['IO','OI'][i%2],goal=list(c.t.GOALS[(i//4)%4]),arms={})
          for i in range(96)]
    assert not c.reduce(rows)['necessary_screen']
    for r in rows:
        if r['goal']==[32,13]:r['arms']['both']=dict(possible=True)
    assert c.reduce(rows)['necessary_screen']
    rows[0]['arms']['previous']=dict(possible=True)
    assert not c.reduce(rows)['necessary_screen']
    with pytest.raises(ValueError):c.reduce(rows[:-1])
