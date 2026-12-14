from dataclasses import replace
import pytest
import torch
from training.revision_v21.pools import Lineage,PickupPrefix,Hand,verify_split,deserialize
from training.revision_v21.forecast import ResidualBank,ExtensionForecast21,objective
from training.revision_v21.relabel import HandExport,fingerprint,relabel
from training.world_model.models_v21 import ResponseExtension21,Place21


def row(i,parent=None,role="A_fit"):
    return Lineage(str(i),str(i if parent is None else parent),role,10*i,10*i+4,f"{i:064x}")


def prefix(n):
    return PickupPrefix(*(torch.rand(n,k) for k in (12288,6,3,4,64,64)))


def test_past_only():
    earlier=[row(1)]
    past=[row(2),row(3),row(5)]
    x=prefix(3)
    y=torch.rand(3,4)
    y[1]=float("nan")
    bank=ResidualBank(earlier,past,x,y,torch.zeros_like(y),2.,10.)
    # Query 4 has only one admissible entry. Query 3 shares that parent.
    q=[row(4),row(3,2),row(6,5)]
    prior=torch.randn(3,4)
    d=bank.retrieve(q,x,prior)
    assert torch.equal(d["weights"],torch.tensor([[1.,0.,0.],[0.,0.,0.],[1.,0.,0.]]))
    assert torch.equal(d["revised"][1],prior[1]) and torch.equal(d["neighbor"][0],y[0])
    with pytest.raises(ValueError):
        ResidualBank([row(1,2)],past,x,y,torch.zeros_like(y),2.,1.)
    with pytest.raises(ValueError):
        verify_split([row(1),row(2,1,"B_old_fit")])
    with pytest.raises(ValueError):
        bank.retrieve([row(1),row(7),row(8)],x,prior)


def test_roles_and_prefix():
    x=prefix(3)
    y=prefix(3)
    q=replace(y,destination=x.destination,grip_prior=x.grip_prior)
    q.localized_intent[:,-2:]=x.localized_intent[:,-2:]
    m=ExtensionForecast21(True).eval()
    assert torch.equal(m(x)["arrival"],m(q)["arrival"])
    assert not torch.equal(ExtensionForecast21()(x)["arrival"],m(x)["arrival"])
    with pytest.raises(ValueError):
        deserialize(PickupPrefix,dict(fixture=torch.rand(3,64)))
    with pytest.raises(ValueError):
        replace(x,grip_prior=x.grip_prior.requires_grad_(True))
    pred=ExtensionForecast21()(q)
    a=torch.rand(3,4)
    costs=objective(pred,torch.full_like(a,float("nan")),a)
    assert costs["arrival"].item()>0 and costs["lift"].item()==costs["delta"].item()==0


def test_reader_is_only_export():
    x=Hand(torch.rand(2,3,128,128),torch.rand(2,4,5),torch.rand(2,16,384))
    r=ResponseExtension21(Place21())
    with pytest.raises(ValueError):
        HandExport(r)
    reader=HandExport(r.eval().requires_grad_(False))
    assert set(dict(reader.named_children()))=={"core","extra"}
    old=torch.full((3,4),float("nan"))
    keep=torch.tensor([True,False,True])
    old[keep]=reader.core(*x.triple())
    records=list(map(row,(1,2,3)))
    result,sources=relabel(reader,records,x,keep,old,fingerprint(reader))
    assert len(sources)==3 and result[1].isnan().all() and torch.equal(result[keep,:4],old[keep])
    old[0,1]+=1e-4
    with pytest.raises(ValueError,match="Old four"):
        relabel(reader,records,x,keep,old,fingerprint(reader))
