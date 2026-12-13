import pytest
import torch
from training.revision_internals.fit import batches, model, paired, zero_xy, MODES
from training.revision_internals.evaluate import metric, decode, ridge, diff, leads


def test_fixed_triplets():
    for seed in range(3):
        g = batches(seed)
        assert g.shape == (360,6)
        assert torch.equal(g,batches(seed))
        assert torch.all(g.reshape(45,48).sort(1).values==torch.arange(48))


def test_paired_is_mean_over_all_three_pairs_and_ignores_common_shift():
    y = torch.arange(24.).reshape(6,4)
    p = y+1
    assert paired(p,y)==0
    p[0] += 3
    assert paired(p,y)==3


def test_mask_only_position():
    x = torch.randn(1,130,8,8)
    y, = zero_xy(None,(x,))
    assert torch.equal(x[:,:128],y[:,:128]) and y[:,128:].abs().sum()==0
    assert x[:,128:].abs().sum()>0


def test_identical_parameters_and_finer_spatial_output():
    for mode in MODES:
        torch.manual_seed(45)
        m = model(mode).adapter.pickup_enc
        if mode=="standard":
            expected = m.state_dict()
        assert all(torch.equal(p,expected[k]) for k,p in m.state_dict().items())
        x = torch.zeros(1,3,128,128)
        assert m(x).shape==(1,48)
        assert m.conv(x).shape[-1]==(16 if mode=="fine_grid" else 8)


def test_ridge_training_center_and_scale():
    torch.manual_seed(7)
    x,y,z = torch.randn(16,10),torch.randn(16,4),torch.randn(3,10)
    a = ridge(x,y,z)
    torch.testing.assert_close(a,ridge(10*x+2,y,10*z+2))
    torch.testing.assert_close(a,ridge(x,y,torch.cat([z,z*80]))[:3])
    torch.testing.assert_close(ridge(x*0,y,z*0),y.mean(0).expand(3,-1))


def test_readout_separates_commands():
    pred = decode([0]*24+[1]*24,[1,0],torch.zeros(48,5),
                  torch.cat((torch.zeros(24,4),torch.ones(24,4))),torch.zeros(2,5))
    assert pred.tolist()==[[1]*4,[0]*4]
    with pytest.raises(ValueError):
        decode([0]*24,[1],torch.zeros(24,5),torch.zeros(24,4),torch.zeros(1,5))


def test_delta_orientation_and_scale():
    x = torch.tensor([[1.,2.,3.,4.],[2.,4.,6.,8.]])
    p = [(1,0)]
    assert diff(x,p).tolist()==[[1.,2.,3.,4.]]
    assert metric(x,x*0,p)["delta_error"]==1
    assert metric(x,x,p)["delta_error"]==0
    assert metric(x,-x,p)["projection"]==-1
    assert metric(x,-x,p)["delta_error"]==4


def test_single_lucky_seed_is_insufficient():
    rows = [dict(seed=s,cohort=c,mode=k,delta_error=1. if k=="standard" else .5,
                 mse=.1,hits=int(k!="standard" and s==0))
            for k in MODES for c in ("development","alignment","local","right") for s in range(3)]
    assert not any(r["passed"] for r in leads(rows).values())
    for r in rows:
        if r["mode"]=="paired" and r["seed"]==1:
            r["hits"]=1
    assert leads(rows)["paired"]["passed"]


def test_independent_svd_readout():
    from training.revision_internals.control import fit_predict
    torch.manual_seed(3)
    for width in (3,768):
        x,y,z = torch.randn(24,width),torch.randn(24,4),torch.randn(10,width)
        other = torch.from_numpy(fit_predict(x.numpy(),z.numpy(),y.numpy())).float()
        torch.testing.assert_close(other,ridge(x,y,z),rtol=0,atol=1e-6)


def test_color_control_removes_spatial_order():
    from training.revision_internals.control import representations
    import numpy as np
    torch.manual_seed(719)
    x = torch.rand(1,3,128,128)
    r = representations(torch.cat((x,x.flip(3))))
    assert np.array_equal(*r["ordered_color"])
    assert not np.array_equal(*r["rgb16"])
