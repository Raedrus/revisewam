import pytest
from training.revision_v22 import carry_choice_audit as a


def panel():
    return [dict(arm=k,group=g,goal=[32,z],layout=l,match=str((g,z,l)),lift_ok=True,
                 extra=None,command=None,commitment=None,carry=0,clamps=0,calls=1,written=1,
                 arrival=None,status='range_stop',decision=None)
            for g in range(6) for z in (13,17) for l in ('IO','OI') for k in a.t.ARMS]


def grant(r):
    r['decision']=dict(admit=True,reason='covered')
    r['arrival']=dict(tab=[340.,0.])


def test_paired_losses_and_ties():
    rows=panel()
    assert not a.summarize(rows)['fit_effect']
    for r in rows:
        if r['group']<3 and r['arm'] in ('both','prior_same_support'):grant(r)
    verdict=a.summarize(rows)
    assert all(verdict['screen'].values()) and not verdict['fit_effect']
    for r in rows:
        if r['group']==4 and r['arm']=='both':grant(r)
    assert a.summarize(rows)['fit_effect']
    for r in rows:
        if r['goal'][1]==17 and r['arm']=='previous':grant(r)
    assert not a.summarize(rows)['fit_effect']
    with pytest.raises(ValueError):a.summarize(rows[:-1])
    with pytest.raises(ValueError):a.summarize(rows+rows[:1])


def test_both_racks_and_three_distinct_groups():
    for condition in (lambda r:r['layout']=='IO',lambda r:r['group']<2):
        rows=panel()
        for r in rows:
            if condition(r) and r['arm']=='both':grant(r)
        assert not a.summarize(rows)['screen']['both']


def test_common_prediction_rows():
    rows=[dict(slot='A',arm='both',goal=[32,13],arrival=dict(tab=[341.,2.])),dict(slot='B',arrival=None)]
    y=a.residuals(rows,{'A':dict(prior=[3.,4.],candidate=[1.,3.]),'B':None})
    assert y['overall']==dict(n=1,prior=[2.,2.],candidate=[0.,1.])
