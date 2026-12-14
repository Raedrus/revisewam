import numpy as np
from training.revision_v2.control_data import steps,align


def test_chunk_targets():
    q=np.arange(90,dtype=np.float32).reshape(10,9)
    u=q[:-1]+2
    y,e,m=steps(q,u)
    assert y[1,2,0]==20
    assert y.shape==(9,8,8) and y[1,2,7]==u[3,7]
    assert e[0,-1]==0 and e[1,-1]==1 and e[-1,0]==1
    assert (e[~m]==-100).all() and (y[~m]==0.).all()
    assert m[-1].sum()==1


def test_boundaries():
    q=np.arange(90,dtype=np.float32).reshape(10,9)
    u=q[:-1]+2
    m=dict(q=q,rest=q[0],initial=np.tile(q[0],(5,1)),targets=u,stage=np.array([0]*4+[1]*5),
           frames=np.array([0,3,4,6,9]))
    lo,hi,ids,age,hist,prev=align(m,1)
    assert lo==4 and hi==9 and ids.tolist()==[2,2,3,3,3]
    assert age.tolist()==[0,1,0,1,2]
    assert np.array_equal(hist[0],q[:5])
    assert np.array_equal(prev[0],u[3])

