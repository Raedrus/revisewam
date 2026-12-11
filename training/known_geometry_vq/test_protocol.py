import pytest
import torch

from training.guide_reversal.model_eval import SeatingHead, original_bundle
from training.guide_reversal.ranking import reversal_score

from .fit import tensor_hashes
from .locked import reserve
from .protocol import SELECT, STAGES, design, disjoint, original_and_practice, pickup_grid, prior_identities


def test_manifests_and_direction():
    manifests = {stage:design(stage) for stage in STAGES}
    prior, _ = prior_identities()
    disjoint(manifests,pickup_grid(),prior)
    assert SELECT["negative_wins"]=="OI" and SELECT["positive_wins"]=="IO"
    for name,n in (("development",4),("locked",8)):
        assert len(manifests[name]) == n
        for session in manifests[name]:
            assert len({tuple(j["reset_jitter"]) for j in session["jobs"]})==1
            for j in session["jobs"]:
                assert (j["negative_guide_abs_mm"],j["positive_guide_abs_mm"]) == (
                    (35,24) if j["setting"]=="OI" else (24,35))


def test_split_membership():
    split=original_and_practice()
    ids=[set(split[key]) for key in ("original_train","original_development","new_train","excluded_26_33")]
    assert [len(current) for current in ids]==[96,48,64,64]
    assert len(set.union(*ids))==sum(map(len,ids))


def test_freeze_and_exact_tie():
    bundle,_=original_bundle(0,torch.device("cpu"))
    frozen=tensor_hashes(bundle)
    head = SeatingHead(bundle,nest_only=True).eval().requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=.0003)
    nest=torch.rand(1,3,128,128).expand(2,-1,-1,-1).contiguous()
    logits=head(torch.tensor([[-1.,.4,.2,0],[1.,-.2,.7,0]]),nest)
    assert logits[0].item()==logits[1].item()
    logits.sum().backward()
    opt.step()
    assert tensor_hashes(bundle)==frozen
    assert reversal_score([[.2,.3],[.4,.5]])==1
    assert reversal_score([[.2,.3],[.4,0]])==0
    assert reversal_score([[.2,-.3],[.4,-.5]])==0


def test_prediction_or_scoring_reservation_is_single_use(tmp_path):
    reserve(tmp_path/"issued.json")
    with pytest.raises(FileExistsError):
        reserve(tmp_path/"issued.json")
