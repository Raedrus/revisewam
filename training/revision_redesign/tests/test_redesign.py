import torch
import pytest
from training.revision_redesign.model import (
    operator,fold_operator,predict,compile_map,forecast_loss,feedback,Transport,Baseline,Detail,Direct,
)
from training.revision_redesign.collect import schedule
from training.revision_redesign.feedback import qualify
from training.revision_redesign.learn import screen


def test_lock_population():
    d,a,b=map(schedule,("diag","train","dev"))
    assert [x["count"] for x in (d,a,b)]==[48,144,72]
    assert set(tuple(r["reset_jitter"]) for r in a["scenes"]).isdisjoint(
        tuple(r["reset_jitter"]) for r in b["scenes"])
    for bank in (a,b):
        for i in range(bank["reset_blocks"]):
            jobs=[j for j in bank["scenes"] if j["reset"]==i]
            assert len(jobs)==4 and len({tuple(j["reset_jitter"]) for j in jobs})==1
            assert all(sorted(j["order"])==[-12,12,32] for j in jobs)
    for i in range(0,24,6):
        for j,k in zip(d["scenes"][i:i+3],d["scenes"][i+3:i+6]):
            assert j["order"]==k["order"] and j["cache_id"]==k["cache_id"]


def test_ridge_gradient_export_and_detach():
    torch.manual_seed(1)
    x=torch.randn(24,11,dtype=torch.float64)
    cells=torch.arange(6).repeat(4)
    query=torch.randn(6,11,dtype=x.dtype)
    ids=torch.arange(6)
    o=operator(x,cells,query,ids)
    y=torch.randn(24,2,dtype=x.dtype,requires_grad=True)
    assert torch.allclose(o.sum(1),torch.ones(6,dtype=x.dtype))
    torch.testing.assert_close(predict(compile_map(x,cells,y),query,ids),o@y,rtol=1e-10,atol=1e-10)
    assert torch.autograd.gradcheck(lambda t: (o@t).tanh().sum(),(y,))
    target=torch.randn(6,2,dtype=x.dtype)
    assert torch.autograd.grad(((o@y-target)**2).mean(),y)[0].abs().sum()>0
    assert not (o@y.detach()).requires_grad
    with pytest.raises(ValueError):
        operator(x[:2],cells[:2],query,ids)


def test_training_fold_and_gradient_path():
    torch.manual_seed(0)
    x=torch.randn(144,20)
    cells=torch.arange(6).repeat(24)
    folds=torch.arange(4).repeat_interleave(36)
    op=fold_operator(x,cells,folds)
    assert torch.count_nonzero(op[folds[:,None]==folds[None,:]])==0
    assert torch.count_nonzero(op[cells[:,None]!=cells[None,:]])==0
    m=Detail(1,"joint")
    y=m.hand(torch.randn(144,16,384),torch.randn(144,4,3))
    loss=forecast_loss(op,y)
    assert loss==forecast_loss(op,y,True) and not forecast_loss(op,y,True).requires_grad
    loss.backward()
    assert m.hand.spatial.grad.abs().sum()>0


def test_preference_soft_targets_and_missing():
    labels=torch.tensor([[[1.,0,-1],[1.,0,-1],[0.,1,-1],[1.,1,-1]]])
    l=torch.zeros_like(labels,requires_grad=True)
    task,pair=feedback(l,labels)
    assert pair.item()==pytest.approx(.6*float(torch.log(torch.tensor(2.)))/3)
    g=torch.autograd.grad(pair,l)[0]
    assert g[0,0,0]<0 and g[0,0,1]>0 and (g[:,:,2]==0).all()
    assert torch.autograd.grad(task,l)[0][:,:,2].abs().sum()==0
    both=torch.ones_like(l)
    assert feedback(l,both)[1]==feedback(l,1-both)[1]==0
    assert not qualify(both)["supported"]
    with pytest.raises(ValueError):
        feedback(l,-both)


def test_no_coordconv_and_no_hand_at_forecast():
    from training.revision_redesign.infer import allowed
    b={k:1 for k in ("ws","wr","joints","tokens","cell","nest","hand","labels","step90","pose","layout")}
    assert set(allowed(b,False,0))=={"ws","wr","joints","tokens","cell"}
    for net in (Transport(),Baseline(),Detail(2,"joint"),Direct()):
        assert not any("coordconv" in type(m).__name__.lower() for m in net.modules())


def test_ranking_rejection():
    metrics=dict(baseline=.1,old=.1,wide=.1,generic1=.1,generic2=.1,sequential1=.1,sequential2=.1,
                 coupled1=.11,coupled2=.11)
    modes=("coupled1","coupled2")
    r=dict(folds=metrics,development=metrics,drift={k:.1 for k in modes},
           transfer={k:dict(std=[.1],gain=.1) for k in modes})
    assert not any(v["eligible"] for v in screen([r]*3).values())
    metrics.update(coupled1=.09)
    assert screen([r]*3)["coupled1"]["eligible"]


@pytest.fixture
def double_precision():
    # Integer preference counts divide in the default floating dtype.
    old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        yield
    finally:
        torch.set_default_dtype(old)


def test_feedback_gradient_crosses_ridge_and_stops_at_detached_targets(double_precision):
    torch.manual_seed(7)
    layer=Detail(2,"joint").double()
    cells=torch.arange(6).repeat(4)
    features=torch.randn(24,8,dtype=torch.double)
    query=torch.randn(6,8,dtype=torch.double)
    ridge=operator(features,cells,query,torch.arange(6))
    view=torch.randn(24,16,384,dtype=torch.double)
    fingers=torch.randn(24,4,3,dtype=torch.double)
    fixture=torch.randn(6,32,dtype=torch.double)
    labels=torch.tensor([[[1.,0.,0.],[1.,1.,0.]]],dtype=torch.double)
    def objective(stop=False):
        target=layer.hand(view,fingers)
        predicted=ridge@(target.detach() if stop else target)
        scores=layer.term(predicted,fixture).reshape(1,2,3)
        task,pair=feedback(scores,labels)
        return task+.25*pair
    w=layer.hand.spatial
    gradient=torch.autograd.grad(objective(),w)[0]
    assert torch.autograd.grad(objective(True),w,allow_unused=True)[0] is None
    index=gradient.abs().argmax()
    assert gradient[index].abs()>1e-8
    with torch.no_grad():
        old=w[index].clone()
        w[index]=old+1e-5
        plus=objective()
        w[index]=old-1e-5
        minus=objective()
        w[index]=old
    torch.testing.assert_close(gradient[index],(plus-minus)/2e-5,atol=1e-9,rtol=1e-4)
