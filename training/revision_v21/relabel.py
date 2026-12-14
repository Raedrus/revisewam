"""B to A transfer consists exclusively of an immutable hand reader."""
import copy
import hashlib
import torch
from torch import nn
from training.revision_v2.contracts import check
from training.world_model.models_v21 import Reader21,ResponseExtension21
from .pools import Hand,verify_split,A_ROLES


def fingerprint(module):
    h=hashlib.sha256()
    for name,x in sorted(module.state_dict().items()):
        h.update(repr((name,tuple(x.shape),str(x.dtype))).encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class HandExport(nn.Module):
    def __init__(self,revision):
        super().__init__()
        check(type(revision) is ResponseExtension21 and not revision.control,"Unapproved export")
        check(not revision.training and not any(p.requires_grad for p in revision.parameters()),"Mutable B reader")
        check(type(revision.extra) is Reader21 and type(revision.base.reader) is Reader21,"Changed encoder")
        self.core=copy.deepcopy(revision.base.reader)
        self.extra=copy.deepcopy(revision.extra)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self,hand):
        check(type(hand) is Hand and not self.training,"Only measured hand evidence")
        return torch.cat((self.core(*hand.triple()),self.extra(*hand.triple())),dim=1)


@torch.no_grad()
def relabel(reader,records,hand,valid,old,expected):
    check(type(reader) is HandExport and fingerprint(reader)==expected and
          not any(p.requires_grad for p in reader.parameters()),"Unsealed reader")
    verify_split(records)
    n=len(records)
    check(n>0 and all(r.role in A_ROLES for r in records) and len({r.role for r in records})==1,
          "Only one A role per read")
    check(valid.dtype==torch.bool and valid.shape==(n,) and old.shape==(n,4) and
          not old.requires_grad and len(hand.image)==int(valid.sum()),"Eligibility mismatch")
    out=old.new_full((n,8),float("nan"))
    if valid.any():
        code=reader(hand)
        check(torch.equal(old[valid],code[:,:4]),"Old four coordinates changed")
        out[valid]=code
    lineage=[dict(slot=r.slot,source=r.source,reader=expected,eligible=bool(valid[i]),
             old=out[i,:4].tolist() if valid[i] else None,new=out[i,4:].tolist() if valid[i] else None)
             for i,r in enumerate(records)]
    return out,lineage
