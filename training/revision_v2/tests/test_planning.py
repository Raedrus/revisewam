import torch
import pytest
from training.revision_v2.memory import EpisodicMemoryBank,Support
from training.revision_v2.planner import joint,tail,common_candidates
from training.revision_v2.contracts import DEST


def record(role="A_fit"):
    k=torch.zeros(12288,dtype=torch.double)
    k[0]=1
    return Support(role,"old","s",20,k,torch.tensor(DEST),torch.zeros(2),
                   torch.ones(2,4),torch.tensor([True,False]),"r","g","entry",frozenset())


def test_donor():
    kw=dict(reader_sha="r",prior_sha="g",permitted={"entry"},visual_scale=1.,action_scale=.4)
    r=record()
    with pytest.raises(ValueError):
        EpisodicMemoryBank([record("repair_verify")],**kw)
    bank=EpisodicMemoryBank([r],**kw)
    def get(group,sess,at):
        return bank.read(r.key,r.action[None],r.goal,group=group,session=sess,cutoff=at)[0]
    assert not get("old","other",22)[0].any()
    assert not get("new","s",22)[0].any()
    assert not get("new","ss",20)[0].any()
    a,b=get("new","ss",21)
    assert a[0,-1]==1 and not b.any()


def test_nonnegative_utility():
    values=tail(torch.tensor([.1,.9]),torch.full((2,8),.2),torch.full((2,8),.6),.25,1.)
    assert values[0]<values[1]<0
    assert float(joint(torch.zeros(1,3),torch.zeros(1,2)))==.03125


def test_candidates():
    c=common_candidates(68,525)
    assert c==common_candidates(68,525) and len(set(c))==68 and c[0].x==-12
