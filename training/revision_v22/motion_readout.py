"""Learned continuous observation features inside the first P1 decoder row."""
import torch
from torch import nn


def components(base_logit,temporal_logit,measured,previous):
    # Gap arguments are the total across fingers in metres.
    return torch.stack([torch.tanh(base_logit/6.),torch.tanh(temporal_logit/4.),
                        measured/.08,previous/.08,torch.ones_like(measured)],-1)


def decode(features,weights):
    """Return the ordinary bounded continuous P1 command, without an event gate."""
    z=(features*weights).sum(-1)
    logit=6.*(z-.5625)
    return .002+.038*torch.sigmoid(logit),logit


class JawFeature(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients=nn.Parameter(torch.tensor([1.,0.,0.,0.,.5625]))

    def forward(self,base_logit,temporal_logit,measured,previous):
        return decode(components(base_logit,temporal_logit,measured,previous),self.coefficients)
