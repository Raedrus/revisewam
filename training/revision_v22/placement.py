"""One scorer at the decision boundary. No calls from pickup fitting."""
import torch
from training.revision_v2.contracts import check
from training.revision_v21.fit_place import Evidence
from training.world_model.models_v21 import Place21, ResponseExtension21
from .archive import Dictionary


def suffix(logits,observed):
    check(logits.size(-1)==3 and type(observed) is int and observed in (0,1,2,3),
          'Count only already confirmed factors')
    return logits[...,observed:].sigmoid().prod(-1)


@torch.no_grad()
def integrate(head,dictionary,fixture,summary,evidence,completed=0):
    """Evaluate the same actual paired holds under a fixed upgraded response."""
    check(type(head) in (Place21,ResponseExtension21) and type(dictionary) is Dictionary and
          not head.training and not any(p.requires_grad for p in head.parameters()),
          'Seal placement before composition')
    check(type(evidence) is Evidence and all(evidence.qualified[completed:]),'Unqualified outcome head')
    dictionary.verify()
    n=summary.shape[0]
    check(summary.shape==(n,64) and tuple(x.shape for x in fixture)==((n,4,32),(n,32)),
          'Fixture/summary layout')
    j,k,_=dictionary.pair.shape
    extended=type(head) is ResponseExtension21
    check(dictionary.pair.shape[-1]==(8 if extended else 4) and (extended or k==1),
          'Reader and archive versions do not match')
    codes=dictionary.pair.flatten(0,1).repeat(n,1)
    view=tuple(x.repeat_interleave(j*k,0) for x in fixture)
    readout=head.response if extended else head.score
    scores=readout(codes,view,summary.repeat_interleave(j*k,0))
    return suffix(evidence.logits(scores),completed).reshape(n,j,k)


@torch.no_grad()
def observed(head,hold,fixture,summary,evidence,completed=0):
    check(type(head) in (Place21,ResponseExtension21) and not head.training and
          not any(p.requires_grad for p in head.parameters()) and
          all(evidence.qualified[completed:]),'Unqualified reader')
    if type(head) is Place21:
        logits=head.score(head.reader(*hold),fixture,summary)
    else:
        logits=head.response(head.read(hold),fixture,summary)
    return suffix(evidence.logits(logits),completed)
