import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from training.revision_v2.sensors import TOP_DOWN
from training.revision_v2.contracts import DEST
from training.revision_v22 import clearance_demo as d,clearance_teacher as t
from training.revision_v22.lip_launch import missing


def test_preflight():
    assert not missing(d) and not missing(t)
    rows=d.assign(d.load(d.PLAN))
    assert len(rows)==112
    assert set(tuple(r['jitter']) for r in rows).isdisjoint(tuple(r['jitter'])
        for r in d.load(d.demo_support.SCHEDULE)['rows'])


def test_aim_from_camera_frame():
    p=np.array([-24.,2.,-10.,3.,-7.,2.,0.,0.])
    for arm in t.ARMS:
        target,R=t.align(p,arm)
        axes=R@TOP_DOWN
        assert np.allclose((target+axes@p[:3]*.001)[:2],DEST[:2])
        if arm=='level':
            assert np.allclose(axes@Rotation.from_euler('ZYX',p[3:6],degrees=True).as_matrix(),np.eye(3))
        else:assert np.allclose(axes[:,2],[0,0,1])
    with pytest.raises(ValueError):t.align(p,'IO')
    p[0]=np.nan
    with pytest.raises(ValueError):t.align(p,'yaw')


def test_stationary_blocked_hand_cannot_open():
    q=np.array([-.48,.06,.76,-2.8,-.10,2.82,1.17,.011,.011],np.float32)
    for arm in t.ARMS:
        u=[]
        result=t.execute(lambda:(None,None,q),u.append,[-27,0,-13,0,-8,0,0,0],arm)
        assert not result['released'] and len(u)<370
        for a in u:
            d.check_command(q,a)
            assert a[7]<.003


def test_no_borrowing_replicates():
    rows=[dict(r,demonstrated=True,clear=True,status='withdrawn',positive=r['goal'][0]<22 or
          (r['teacher']=='level')==(r['layout']=='IO')) for r in d.assign(d.load(d.PLAN))]
    assert d.summarize(rows)[1] is None
    for r in rows:r['positive']=True
    assert d.summarize(rows)[1]=='yaw'
    for r in rows:
        if r['teacher']=='yaw' and r['layout']=='OI' and r['goal'][0]<12:r['positive']=False
    assert d.summarize(rows)[1]=='level'
    with pytest.raises(ValueError):d.summarize(rows[:-1])
