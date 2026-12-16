import numpy as np
import torch
from training.revision_v22 import temporal_refit as f,temporal_worker as worker
from training.revision_v22.lip_launch import missing


def test_standalone_worker_omits_teaching_and_training_modules():
    assert all(not missing(module) for module in (f,worker,f.runtime,f.client))
    names={p.name for p in f.client.runtime_files()}
    assert {'temporal_policy.py','temporal_worker.py','motion_readout.py'}<=names
    assert not names.intersection({'settling_worker.py','settling_practice.py','clearance_teacher.py',
                    'release_worker.py','temporal_refit.py','temporal_jaw.py','temporal_margin.py','reviewer.py'})


def test_causal_private_window_and_probability_equivalence():
    history=None
    v=np.random.default_rng(41).normal(size=(17,4)).astype('f')
    rows=[]
    for r in v:
        history=f.runtime.advance(history,r)
        rows.append(history)
    x=f.original.windows(torch.tensor(v),8,False)
    assert np.array_equal(x,np.stack(rows))
    models=[f.o.TemporalMargin(8) for _ in range(3)]
    signal=f.risk.share(torch.stack([m(x) for m in models],-1))
    prior=torch.randn(len(x),3)
    q=torch.rand(len(x))*.08
    prev=torch.rand(len(x))*.08
    theta=torch.randn(3,5)
    decoder=f.runtime.MotionDecoder([m.state_dict() for m in models],theta)
    y=decoder(x,prior,q[:,None],prev[:,None])
    expected,_=f.decode(f.j.features(prior,signal,q,prev,'combined'),theta)
    assert torch.allclose(y,expected,rtol=0,atol=1e-7)
