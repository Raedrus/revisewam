from copy import deepcopy
from math import log, pi
import torch
from torch import nn
import pytest
from training.revision_blueprint.branches import (
    Mixture, FixtureRegions, regions, Feasibility, attribution, contrast, sensitivity, forced_choice,
)
from training.revision_blueprint.archive import admit, loss_for
from training.revision_blueprint.discovery import READERS, ARMS, HandDetail, screen
from training.revision_blueprint.repeat import Stability, SOURCES, compare
from training.revision_study.objectives import structured_loss


def test_schedule_and_repeat_gate():
    jobs = Stability().schedule()["scenes"]
    assert len(jobs)==22 and len({v for j in jobs for v in j["branches"].values()})==66
    assert len({tuple(j["reset_jitter"]) for j in jobs})==11
    ref = {k:[12 if i<4 else 32] for i,k in enumerate(SOURCES)}
    for j in jobs:
        j["status"] = ["failed","seated","failed"] if j["reset"]<4 else ["failed","failed","seated"]
    assert compare(ref,jobs)["passed"]
    for j in jobs:
        if j["reset"] in (0,1) and j["replica"]==2:
            j["status"] = ["failed","seated","seated"]
    assert not compare(ref,jobs)["passed"]
    with pytest.raises(ValueError):
        compare(ref,jobs[:-1])


def test_mixture_integrates_probabilities_and_is_permutation_invariant():
    mu = torch.tensor([[[0.,0,0,0],[10.,0,0,0]]])
    pi0 = torch.zeros(1,2)
    score = lambda c:c[...,0]
    p,_,k = Mixture.scores(pi0,mu,torch.ones(1),score)
    assert p.item()==pytest.approx(.75,abs=.0001) and k==2
    assert torch.equal(p, Mixture.scores(pi0,mu.flip(1),torch.ones(1),score)[0])
    assert Mixture.nll(pi0[:,:1],mu[:,:1],mu[:,0],1.).item()==pytest.approx(2*log(2*pi))
    with pytest.raises(ValueError):
        Mixture.nll(pi0,mu,mu[:,0],0)


def test_region_orientation_and_normalization():
    x = torch.zeros(2,384,16,16)
    x[:,:,:,:8] = 1
    tokens = regions(x)
    assert (tokens[:,0]==1).all() and (tokens[:,1]==0).all() and (tokens[:,2]==.5).all()
    assert torch.equal(regions(x.flip(3)),tokens[:,[1,0,2]])
    head = FixtureRegions("attention")
    c = torch.rand(2,4)
    _,w = head.score_from_tokens(c,tokens)
    torch.testing.assert_close(w.sum(1),torch.ones(2))


def test_risk_is_set_invariant_and_rejects_missing_commands():
    args = [torch.tensor([[-12,12,32]]),torch.rand(1,3,4),torch.rand(1,3),
            torch.rand(1,3),torch.ones(1,3,dtype=torch.bool)]
    head = Feasibility()
    torch.testing.assert_close(head(*args),head(*(a.flip(1) for a in args)))
    args[-1][0,0]=False
    with pytest.raises(ValueError):
        head(*args)
    assert forced_choice(torch.ones(1,3))[0].item()==-12


def test_hold_substitution_requires_real_alternative():
    code = torch.zeros(2,3,4)
    t = torch.ones(2,3)
    f = torch.tensor([[-1.,0,2]]*2)
    y = torch.tensor([[0.,1,0],[0.,0,0]])
    stats = attribution(code,code,t,f,f[:,[0,2,1]],y)
    assert stats["effect"].tolist()==[1.,0.]
    assert stats["opportunity"].tolist()==[1.,0.]


class Scorer(nn.Module):
    def forward(self, c, v):
        return (c*v[:,:4]).sum(1,keepdim=True)


def test_supported_weighting_and_signed_contrast():
    scorer = Scorer().eval()
    c = torch.zeros(2,4,requires_grad=True)
    v = torch.zeros(2,2,32)
    v[:,0,0] = 5
    mask = torch.tensor([True,False])
    w = sensitivity(scorer,c,v,mask)
    torch.testing.assert_close(w.mean(1),torch.ones(2))
    assert w[0,0]>1 and (w[1]==1).all() and c.grad is None and not w.requires_grad
    d = torch.ones(2)
    contrast(scorer,c,v,d,mask).backward()
    assert c.grad[0,0]<0 and c.grad[1].abs().sum()==0
    assert contrast(scorer,c,v.flip(1),-d,mask)==contrast(scorer,c,v,d,mask)


def test_uniform_loss_parity():
    c,cl,arr = [torch.rand(5,4) for _ in range(3)]
    out = dict(c_arr_hat=torch.rand(5,4),c_lift_hat=torch.rand(5,4))
    assert loss_for("weighted",out,c,cl,arr,torch.ones_like(c),None,None,None,None)==structured_loss(out,c,cl,arr)


def test_feature_isolation():
    x,f = torch.rand(3,16,384),torch.rand(3,4,3)
    for arm in READERS:
        m = HandDetail(arm)
        h = m.measure(x,f)
        assert h.shape==(3,int(arm[-1]))
        if arm.startswith("wrist"):
            assert torch.equal(h,m.measure(x,torch.zeros_like(f)))
        if arm.startswith("finger"):
            assert torch.equal(h,m.measure(torch.zeros_like(x),f))


def test_no_promotion_from_transfer_or_one_good_fold():
    scores = {k:.2 for k in ARMS}
    r = dict(folds=scores.copy(),development=scores.copy(),drift={k:.01 for k in READERS})
    trans = [{k:dict(gain=.12,min_std=.1) for k in READERS}]*3
    r["folds"]["joint_1"] = .1
    assert admit(screen([r]*3)["placement"],trans)["selected"] is None
    r["development"]["joint_1"] = .1
    assert admit(screen([r]*3)["placement"],trans)["selected"]=="joint_1"
    r["drift"]["joint_1"] = .3
    assert not screen([r]*3)["placement"]
