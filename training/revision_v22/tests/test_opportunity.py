from dataclasses import replace
import pytest
from training.revision_v22.opportunity import FOUR,Trial,screen
from training.revision_v22.contracts import digest


def key(x):return digest(str(x).encode())


def fixture(actions):
    return [Trial(key((i,c,a,r)),key(i),str(c),key((i,c)),r,a,a==actions[c],a!=actions[c],True,True)
            for i in range(4) for c in range(2) for a in actions for r in range(2)]


def test_opportunity_requires_repeated_reciprocal_rescues():
    rows=fixture(FOUR)
    required=[r.slot for r in rows]
    assert screen(required,rows,FOUR)['has_opportunity']
    with pytest.raises(ValueError):screen(required,rows[:-1],FOUR)
    no=[replace(r,completed=False,clear_miss=True) if r.condition=='1' else r for r in rows]
    z=screen(required,no,FOUR)
    assert not z['has_opportunity'] and z['all_failed']==4
    intermittent=[replace(r,completed=None,clear_miss=False) if r.repeat==1 else r for r in rows]
    assert not screen(required,intermittent,FOUR)['has_opportunity']


def test_real_routing_requires_competing_skills():
    options=(('CARRY',),('PLACE',))
    rows=fixture(options)
    required=[r.slot for r in rows]
    assert screen(required,rows,options,routing=True)['has_opportunity']
    with pytest.raises(ValueError):screen(required,rows,(('GRASP',1),('GRASP',2)),routing=True)
    rows=[replace(r,matched=False) if r.action==options[1] else r for r in rows]
    assert not screen(required,rows,options,routing=True)['has_opportunity']
