"""Typed views of archived experience. Keep row identity outside model inputs."""
from dataclasses import dataclass,fields
import torch
from training.revision_v2.contracts import check

A_ROLES=("A_fit","A_valid","A_access")
B_ROLES=("B_old_fit","B_old_valid","B_new_fit","B_new_valid")


@dataclass(frozen=True,slots=True)
class Lineage:
    slot: str
    parent: str
    role: str
    started: int
    finished: int
    source: str

    def __post_init__(self):
        check(self.role in A_ROLES+B_ROLES and 0<self.started<self.finished and self.slot and self.parent and
              len(self.source)==64 and all(c in "0123456789abcdef" for c in self.source),"Invalid provenance")


def verify_split(records):
    by_source=set()
    by_parent={}
    seen=set()
    for r in records:
        check(type(r) is Lineage and r.source not in by_source and r.slot not in seen,"Repeated source")
        check(by_parent.setdefault(r.parent,r.role)==r.role,"Sibling leakage")
        by_source.add(r.source)
        seen.add(r.slot)


def allow_fit(records,role):
    check(role in ("A_fit","B_old_fit","B_new_fit") and records and
          all(r.role==role for r in records),"No challenge training or cross-pool gradients")
    verify_split(records)


def detached(x,shape):
    check(type(x) is torch.Tensor and x.shape==shape and torch.isfinite(x).all() and not x.requires_grad,
          "Tensor carries gradients, invalid data or extra evidence")


@dataclass(frozen=True,slots=True)
class Hand:
    image: torch.Tensor
    finger: torch.Tensor
    patch: torch.Tensor

    def __post_init__(self):
        n=len(self.image)
        for k,shape in zip(self.triple(),((n,3,128,128),(n,4,5),(n,16,384)),strict=True):
            detached(k,shape)

    def triple(self):
        return self.image,self.finger,self.patch


@dataclass(frozen=True,slots=True)
class Placement:
    arrival: Hand
    local: torch.Tensor
    context: torch.Tensor
    predicted_place: torch.Tensor

    def __post_init__(self):
        check(type(self.arrival) is Hand,"No pickup history in B")
        n=len(self.arrival.image)
        detached(self.local,(n,3,128,192))
        detached(self.context,(n,16,24,384))
        detached(self.predicted_place,(n,64))

    def inputs(self):
        return self.arrival.triple(),(self.local,self.context),self.predicted_place


@dataclass(frozen=True,slots=True)
class PickupPrefix:
    pickup_key: torch.Tensor
    localized_intent: torch.Tensor
    destination: torch.Tensor
    grip_prior: torch.Tensor
    lift_summary: torch.Tensor
    carry_summary: torch.Tensor

    def __post_init__(self):
        n=len(self.pickup_key)
        for f,d in zip(fields(self),(12288,6,3,4,64,64),strict=True):
            detached(getattr(self,f.name),(n,d))

    def command(self):
        return torch.cat((self.localized_intent[:,-2:],self.destination),-1)


def deserialize(cls,data):
    check(cls in (Hand,PickupPrefix,Placement) and type(data) is dict and
          set(data)=={f.name for f in fields(cls)},"Extra or missing sensor fields")
    return cls(**data)
