import numpy as np
import torch
import pytest
from training.revision_v2.contracts import load
from training.revision_v21.review_acquisition import build,PLAN
from training.revision_v21.review import Review21,VisualJudge21,encode,verdict
from training.revision_v21.review_fit import metrics,annotations


def test_reference_permissions():
    with pytest.raises(ValueError):
        annotations("judge_challenge","train")
    with pytest.raises(ValueError):
        annotations("judge_cal","train")
    cfg=load(PLAN)
    draws=build(cfg,set())
    assert len(draws)==len({tuple(d["jitter"]) for d in draws})==120
    assert len([r for r in draws if r["role"]=="judge_challenge"])==48
    ref=list("sm"*12)
    assert metrics(ref,ref,cfg["challenge"])["passed"]
    assert not metrics(["s"]*24,ref,cfg["challenge"])["passed"]
    assert not metrics(["u"]*24,ref,cfg["challenge"])["passed"]
    assert not metrics(["m"]*24,["m"]*24,cfg["challenge"])["passed"]


def test_reviewer_only_pixels():
    torch.set_num_threads(1)
    x=np.random.default_rng(980).integers(0,255,(960,1280,3),dtype=np.uint8)
    with pytest.raises(TypeError):
        Review21(x,x,x,x,stage=0)
    a,quality=encode(Review21(x,x,x,x))
    assert a.shape==(2,2,5,112,160) and (quality[:,1]==1).all()
    assert np.array_equal(a[:,0],a[:,1])
    net=VisualJudge21()
    logits=net(torch.tensor(a[None]),torch.tensor(quality[None]))
    assert logits.shape==(1,3) and logits.isfinite().all()
    logits.sum().backward()
    assert net.stem[0].weight.grad.abs().sum()>0
    _,q=encode(Review21(x,x,x,np.zeros_like(x)))
    assert verdict(np.array([.97,.02,.01]),q,.6)=="u"


def test_review_channel_rejects_extra_bytes():
    from training.revision_v21.review_worker import pack,unpack,SIZE
    x=np.arange(960*1280*3,dtype=np.uint8).reshape(960,1280,3)
    wire=pack(Review21(x,x[::-1],x[:,::-1],x))
    assert len(wire)==SIZE
    assert np.array_equal(unpack(wire).settled_near,x[:,::-1])
    for bad in (wire+b"1",wire[:-1],b"",dict(grade=1)):
        with pytest.raises(ValueError):
            unpack(bad)
    with pytest.raises(ValueError):
        pack(dict(frames=wire))
