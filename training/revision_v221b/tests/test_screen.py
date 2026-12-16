import numpy as np
import pytest
from sim.revisewam_v221.candidate_b import geometry
from training.revision_v221b import screen as s


def test_common_stop_and_corridor():
    assert geometry('IO')==geometry('OI')
    with pytest.raises(ValueError):geometry('A')
    for name,(dims,center) in geometry('IO').items():
        lo,hi=np.array(center)-np.array(dims)/2,np.array(center)+np.array(dims)/2
        assert lo[1]>=.13-1.e-9 and hi[1]<.154 and abs(center[0]-.34)<1.e-9
        if name=='CenterLedge':assert np.allclose([lo[2],hi[2]],[.025,.035])


def test_complete_panel():
    c=s.load(s.PLAN)
    rows=s.assign(c)
    prev={tuple(r['jitter']) for r in s.load(s.prior.SCHEDULE)['rows']}
    assert len(rows)==112 and len({r['group'] for r in rows})==4
    assert all(r['arm']=='P1' and r['mode']=='free' and r['gap'] is None and tuple(r['jitter']) not in prev for r in rows)
    assert all(len({(tuple(r['goal']),r['repeat']) for r in rows if r['match']==g})==14 for g in {r['match'] for r in rows})
    with pytest.raises(ValueError):s.assign(dict(c,training=True))
    assert len({k for a in s.film(rows) for k in a})==14


def test_parent_and_clean_lineage():
    assert s.identity() and s.load(s.PLAN)['actor']==s.load(s.CONTRAST)['context']['bundle']
    assert len(s.history())==18
