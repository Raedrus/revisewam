import pytest
from training.revision_v22 import carry_range_audit as a


def panel():
    out=[]
    for g in range(6):
        for x,z in a.t.GOALS:
            for arm in a.t.ARMS:
                extra=a.t.perturb(-2.,arm)
                admit=arm=='both' and g>=3
                out.append(dict(group=g,layout=('IO','OI')[g%2],match=str((g,x,z)),arm=arm,
                  goal=[x,z],extra=extra,base=-2.,total=-2+extra[0],command=dict(x=.0002,pitch=.0004),
                  lift_ok=True,arrival={'hand':extra,'tab':extra},decision=dict(admit=admit,reason='test'),
                  calls=1,written=1,carry=1,clamps=0))
    return out


def test_no_free_passes():
    rows=panel()
    assert a.summarize(rows)['permits_response_fit']
    for r in rows:
        if r['group']==5 and r['arm']=='both':r['decision']['admit']=None
    assert not a.summarize(rows)['permits_response_fit']
    with pytest.raises(ValueError):a.summarize(rows[:-1])
    with pytest.raises(ValueError):a.summarize(rows+rows[:1])


def test_measurable_refusals_and_cross_layout_required():
    rows=panel()
    for r in rows:
        if r['arm']=='anchor':r['decision']['admit']=None
    assert not a.summarize(rows)['permits_response_fit']
    rows=panel()
    for r in rows:
        if r['arm']=='both':r['decision']['admit']=r['layout']=='IO'
    assert not a.summarize(rows)['permits_response_fit']


def test_a_passive_axis_cannot_qualify():
    rows=panel()
    for r in rows:
        if r['arm']=='pitch':r['arrival']['tab']=[0,0]
    assert not a.summarize(rows)['permits_response_fit']
    rows=panel()
    rows[0]['command']['pitch']=0
    assert not a.summarize(rows)['permits_response_fit']
