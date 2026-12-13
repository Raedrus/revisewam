import pytest
import torch
from training.revision_encoders.features import tokens_to_grid
from training.revision_encoders.fit import GridGrip
from training.revision_encoders.evaluate import CANDIDATES,decide,exchange


def test_tokens_are_row_major_and_cls_is_excluded():
    t = torch.arange(256).view(1,256,1).expand(1,-1,384)
    g = tokens_to_grid(t)
    assert g.shape==(1,384,16,16)
    assert g[0,99,1,4]==20
    with pytest.raises(ValueError):
        tokens_to_grid(torch.zeros(1,257,384))


def test_pair_exchange_does_not_change_command_or_reset():
    x = torch.arange(12)
    assert exchange(x).tolist()==[3,4,5,0,1,2,9,10,11,6,7,8]
    assert torch.equal(x,exchange(exchange(x)))
    with pytest.raises(ValueError):
        exchange(x[:9])


@pytest.mark.parametrize("family,width",[("rgb",3),("dino",384)])
def test_spatial_control(family,width):
    torch.manual_seed(5)
    a = GridGrip(family+"_early").eval()
    torch.manual_seed(5)
    b = GridGrip(family+"_spatial").eval()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    grid = torch.zeros(1,width,16,16)
    grid[:,:,:5,:5] = 1
    other = grid.flip(-1)
    x = [torch.randn(1,3,128,128),torch.randn(1,9),torch.randn(1,64),torch.ones(1,1)]
    torch.testing.assert_close(a.grasp(grid,*x),a.grasp(other,*x),rtol=0,atol=0)
    assert (b.grasp(grid,*x)-b.grasp(other,*x)).norm()>.01
    constant = torch.ones_like(grid)
    torch.testing.assert_close(a.grasp(constant,*x),b.grasp(constant,*x),rtol=0,atol=0)


def test_lost_success_veto_and_seed_consistency():
    rows = [dict(seed=s,cohort=cohort,mode=k,hits=7-int(k=="rgb_early" and s!=1),
                 mse=.1,delta_error=.5 if k=="rgb" else .4,lost=0)
            for s in range(3) for cohort in ("alignment","local","right","development","coverage")
            for k in CANDIDATES]
    assert decide(rows)["spatial"]["rgb"]["repeat"]
    assert not decide(rows)["spatial"]["dino"]["repeat"]
    assert decide(rows)["alternatives"]["dino"]["follow_up"]
    next(r for r in rows if r["cohort"]=="coverage" and r["mode"]=="dino")["lost"] = 1
    assert not decide(rows)["alternatives"]["dino"]["follow_up"]


def test_centered_gram_agrees_with_feature_ridge():
    from training.revision_encoders.stability import predict_kernel
    from training.revision_internals.evaluate import ridge
    torch.manual_seed(72)
    a,b,y = torch.randn(24,128).double()+4,torch.randn(10,128).double(),torch.randn(24,4).double()
    torch.testing.assert_close(predict_kernel(a@a.T,b@a.T,y).float(),ridge(a,y,b),atol=1e-6,rtol=0)


def test_deletion_does_not_see_omitted_target():
    from training.revision_encoders.stability import jackknife
    sessions = [str(i//3) for i in range(24)]
    x = torch.randn(24,4)
    y = torch.randn(24,4)
    z = torch.randn(2,4)
    args = ([1]*24,sessions,[1,1],x,z)
    labels,pred = jackknife(*args,y)
    y[:3] += 12
    _,other = jackknife(*args,y)
    assert torch.equal(pred[labels.index("0")],other[labels.index("0")])
    assert not torch.equal(pred[0],other[0])
