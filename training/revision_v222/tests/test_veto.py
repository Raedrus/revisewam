import numpy as np
import pytest
from training.revision_v222.veto import replay,dispatch,RECORD


def test_exact_veto_or_fail_closed():
    q=np.tile(np.array([.1,.2,.3,-1.7,.1,1.8,.5,.016,.016],np.float32),(6,1))
    log=np.zeros(6,dtype=RECORD)
    a=log['values']
    a[1:,0]=.2
    a[:,64]=1
    targets=np.stack([dispatch(p,t[:8]) for p,t in zip(q[:-1],a[:-1])])
    assert replay(q,log,targets)==5
    with pytest.raises(ValueError):replay(q,log[:-1],targets)
    with pytest.raises(ValueError):replay(q,log,targets+.001)
    a[-1,0]=0
    with pytest.raises(ValueError):replay(q,log,targets)
    a[-1,0]=.2
    a[0,0]=.2
    targets[0]=dispatch(q[0],a[0,:8])
    with pytest.raises(ValueError):replay(q,log,targets)
