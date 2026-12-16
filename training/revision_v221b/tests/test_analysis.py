import pytest
import numpy as np
from training.revision_v221 import analysis as a
from training.revision_v221b import screen as t,independent as ext


def panel():
    rows=t.assign(t.load(t.PLAN))
    for r in rows:
        yes=r['goal']==([-12,13] if r['layout']=='IO' else [12,13])
        r.update(matched=True,strict=True,win=yes,clear=True,clear_miss=not yes,
                 rgb='s' if yes else 'm',status='withdrawn',calls=10,written=55,
                 grasp=2,carry=3,place=5,hold=45,events={k:dict(value=yes) for k in 'LCADOHWSY'})
    return rows


def test_reciprocity_and_hidden_height_baseline():
    rows=panel()
    s=a.statistics(rows)
    assert s['primary']['has_opportunity'] and s['primary']['adverse_headroom']==.5
    assert s['layout_lookup']['wins']==16
    for r in rows:
        if r['goal']==[12,17]:r.update(win=True,clear_miss=False)
    result=a.screen(rows)
    assert result['reciprocal'] and not result['has_opportunity'] and result['best_fixed']==1


def test_no_silent_drops_or_missing_as_losses():
    rows=panel()
    with pytest.raises(ValueError):a.statistics(rows[:-1])
    with pytest.raises(ValueError):a.statistics(rows[:-1]+rows[:1])
    for r in rows:
        if r['goal']==[0,13]:r.update(win=None,clear_miss=False)
    assert not a.screen(rows)['has_opportunity']
    rows=panel()
    for r in rows:
        if r['layout']=='IO' and r['ordinal']!=1:r['matched']=False
    assert not a.screen(rows)['has_opportunity']


def test_visibility_and_unknowns():
    rows=panel()
    crops={r['slot']:np.full((128,128,3),int(r['layout']=='IO')*20,np.uint8) for r in rows}
    v=a.visibility(rows,crops)
    assert a.sensor_summary(rows,v,t.load(t.PLAN))['sensor_pass']
    for im in crops.values():im[:]=12
    assert not a.sensor_summary(rows,a.visibility(rows,crops),t.load(t.PLAN))['sensor_pass']
    for r in rows:
        if r['layout']=='OI':r.update(rgb='u',win=None,clear_miss=False)
    assert not a.sensor_summary(rows,v,t.load(t.PLAN))['checks']['coverage']


def test_independent_score_is_post_lock_and_keeps_every_failure(monkeypatch,tmp_path):
    monkeypatch.setattr(t,'RESULT',tmp_path/'missing')
    with pytest.raises(ValueError):ext.score()
    rows=panel()
    grades=[dict(slot=r['slot'],scored=True,success=False,reason='failed') for r in rows]
    s=ext.describe(rows,grades)
    assert not s['wins'] and len(s['audit']['IO']['false_task_credits'])==8
    with pytest.raises(ValueError):ext.describe(rows,list(reversed(grades)))
