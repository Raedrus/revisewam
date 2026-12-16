import numpy as np
import pytest
from training.revision_v22 import arrival_authority as a


def test_bound_matches_exposed_vertices_and_includes_pitch():
    g=np.array([.8,-.6])
    maximum,budget=a.bound(g,[2.,1.5])
    assert maximum==2.4 and budget==8.5
    for x,pitch in ((-2,0),(0,-4),(2,0),(0,4),(-1,2)):
        d=a.before(dict(extra=[x,pitch],prediction=[13,0]),g,maximum,budget)
        assert d['insufficient'] and abs(d['expected'])>=d['optimistic']
    with pytest.raises(ValueError):a.before(dict(extra=[2.,2.],prediction=[2,1]),g,maximum,budget)
    with pytest.raises(ValueError):a.bound(g,[])


def test_tip_error_and_grasp_offset_recombine_before_norm():
    x=a.observed.components(np.array([40.,0.]),np.array([39.,2.,0.]),np.eye(3),
                            np.array([-27.,2.,0.]),np.zeros(2))
    assert x['track']==[-1.,2.] and x['residual']==[13.,-2.] and x['norm']==12.
