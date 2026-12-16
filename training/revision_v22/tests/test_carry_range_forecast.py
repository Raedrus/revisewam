import numpy as np
import pytest
from training.revision_v22 import carry_range_forecast as c


def test_affine_forecast_and_unsupported_lift():
    gain=np.array([[1.,-.5],[0.,.6]])
    estimate=c.forecast(dict(prediction=[13.,-10.]),[-4.5,7.5],gain)
    assert estimate['extrapolation'] and estimate['prediction']==[4.75,-5.5]
    assert not c.forecast(dict(prediction=[1.,0.]),[0,4],gain)['extrapolation']
    assert c.forecast(dict(reason='outside_support'),[0,0],gain)==dict(reason='outside_support')
    with pytest.raises(ValueError):c.forecast(dict(prediction=[1.,0.]),[0,np.nan],gain)


def test_blind_means_are_paired():
    r=c.metrics([[[1.,2.],[3.,8.],[1.,3.]],[[2.,4.],[1.,5.],[1.,6.]]])
    assert r['n']==2 and r['better']==[1,1]
    assert r['command_mae']==[.5,1.5] and r['zero_mae']==[1.,3.]
    assert c.metrics([])==dict(n=0)
