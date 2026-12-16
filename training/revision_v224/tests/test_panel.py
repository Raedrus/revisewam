import pytest
import numpy as np
from training.revision_v224 import collect as c,analysis as a,space
from training.revision_v224.common import cfg
from training.revision_v224.tests.test_model import sample


def test_roster_and_separation():
    data=c.schedule()
    assert data['nominal_bound']['at_most_one']
    rows=data['rows']
    points=np.array([x['jitter'] for x in rows[::7]])
    assert len(rows)==42 and ((abs(points[:,2])>4)&(abs(points[:,2])<=5.9)).all()
    assert sum(points[:,2]>0)==3
    assert all(max(abs(p-q))>=1.399999 for i,p in enumerate(points) for q in points[:i])
    assert all(set(tuple(u['goal']) for u in rows[i:i+7])==set(map(tuple,cfg()['actions'])) for i in range(0,42,7))


def test_empty_band_and_paired_sign():
    rows=[dict(actual=8.,draw=d,matched=True,forecasts={'fit':[8.,8.,8.],'lookup':[0.,0.,0.]})
                       for d in range(6) for k in range(2)]
    x,y=[a.stats(rows,key,'matched',3.) for key in ('fit','lookup')]
    assert a.gains(x,y)['positive'] and not a.gains(y,x)['positive']
    assert x['assigned_accuracy']==1 and y['assigned_accuracy']==0
    rows[0]['actual']=None
    rows[1]['actual']=2.
    rows[2]['matched']=False
    q=a.stats(rows,'fit','matched',3.)
    assert q['material']==9 and q['usable']==10 and q['assigned_accuracy']==.75


def test_forecast_precedes_broker(tmp_path):
    p,px,g=sample()
    class Trace:
        targets=[]
        local={'tab_axis':[1.,0.],'tab_xyz':[.46,-.10,0.]}
        folder=tmp_path
    class Broker:
        identity='actor'
        def predict(self,p,pixels):
            assert (tmp_path/'forecast-0.json').is_file()
            return np.zeros((8,8),np.float32),None,np.zeros(64,np.float32),'abc'
    rec=c.Observed(Broker(),lambda raw:dict(entry=[0.]*64),Trace())
    rec.predict(p,px)
    assert (tmp_path/'dispatch-0.json').is_file()
