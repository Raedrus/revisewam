from itertools import product
import numpy as np
import pytest
from training.revision_v22 import parent_space as p


def test_lattice_matches_exhaustion_including_boundary_points():
    rng=np.random.default_rng(1)
    lim=np.array([2,3,4])
    grid=np.array(list(product(*(range(-x,x+1) for x in lim))))
    for n in (0,1,4,20,35):
        x=grid[rng.integers(0,len(grid),size=n)]
        for d in range(1,6):
            remaining=grid[(abs(grid[:,None]-x).max(2)>=d).all(1)]
            stats=p.lattice(x,lim,d)
            assert stats['available']==len(remaining) and stats['total']==len(grid)
            if len(remaining):
                assert stats['lower']==remaining.min(0).tolist()
                assert stats['upper']==remaining.max(0).tolist()
                assert stats['at_most_one']==(np.ptp(remaining,axis=0).max()<d)


def test_not_using_rotation_and_translation_as_interchangeable_units():
    origin=np.zeros((1,3),int)
    assert p.separated([9000,0,0],origin)
    assert p.separated([0,0,10500],origin)
    assert not p.separated([8999,0,10499],origin)
    assert p.separated([7000,7000,0],origin)
    with pytest.raises(ValueError):p.draw(0,1,cap=0)
