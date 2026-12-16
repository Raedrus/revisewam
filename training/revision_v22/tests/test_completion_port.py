import numpy as np
import pytest
from training.revision_v22 import completion_port as port,completion_client as client,completion_worker as worker
from training.revision_v22.lip_launch import missing


def test_boundary_and_worker_tampering():
    for module in (port,client,worker):assert not missing(module)
    paths={p.name for p in client.runtime_files()}
    assert {'completion_worker.py','finish_head.py','release_actor.py'}<=paths
    assert not paths.intersection({'release_worker.py','completion_fit.py','finish_evidence.py',
                                   'continuation_teacher.py','reviewer.py','terminal.py'})
    baseline=np.zeros(port.WIDTH,dtype=np.float32)
    port.compare(baseline,baseline,baseline,True)
    for t in (0,7,63,64,87,88,279,280):
        altered=baseline.copy()
        altered[t]=.2
        with pytest.raises(ValueError):port.compare(altered,baseline,baseline,False)
        if t<64 or t>=88:
            with pytest.raises(ValueError):port.compare(altered,altered,baseline,True)
