"""Learned P1 finish-versus-continue branch. No motion, timing, or stopping rules."""
import torch
from torch import nn
from training.revision_v2.contracts import HORIZON,check


def local(b):
    # Standard actor state. Absolute vertical pose, vertical velocity, fingers and prior finger targets.
    check(b.shape[-1]==64,'Expected the original sensor packet')
    return torch.cat((b[...,42:43],b[...,48:49],b[...,52:56]),dim=-1)


def compose(events,margin):
    """Factor the ensemble decision, preserving its exact abort boundary including ties."""
    check(events.shape==(*margin.shape,3) and events.shape[-2]==HORIZON and
          events.dtype==margin.dtype and events.device==margin.device,'Incompatible event shape')
    # Subtract the maximum non-abort logit. The other two logits now have max zero.
    # This is performed once AFTER averaging. Per-member re-centering changes vetoes.
    abort=events[...,2]-torch.maximum(events[...,0],events[...,1])
    return torch.stack((-torch.relu(margin),-torch.relu(-margin),abort),dim=-1)


class FinishReadout(nn.Module):
    """A separate fitted binary logit for each chunk position and each of three members."""
    def __init__(self):
        super().__init__()
        # Uninitialized buffers cannot be used as a default probability.
        for name,size in (('centre',6),('scale',6),('weight',6),('bias',1)):
            self.register_buffer(name,torch.full((3,HORIZON,size),float('nan')))

    def forward(self,b,events):
        check(b.shape[-2:]==(3,64) and events.shape==(*b.shape[:-2],HORIZON,3)
              and b.dtype==events.dtype==self.weight.dtype,'Different P1 interface')
        z=(local(b).unsqueeze(-2)-self.centre)/self.scale
        logits=(z*self.weight).sum(-1)+self.bias[...,0]
        return compose(events,logits.mean(-2))

    def validate(self):
        check(all(torch.isfinite(p).all().item() for p in self.buffers())
              and (self.scale>0).all().item(),'Missing or invalid finish model')
        return self

    def load_state_dict(self,state_dict,strict=True,assign=False):
        check(strict and not assign,'Strict immutable readout required')
        result=super().load_state_dict(state_dict,strict=True)
        self.validate()
        return result
