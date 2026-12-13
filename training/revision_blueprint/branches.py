"""v1.0 §§7–11. Model inputs are sensor features, commands and frozen predictions."""
from math import log, pi, sqrt
import torch
from torch import nn
from torch.nn import functional as F


class Mixture(nn.Module):
    """I1. Optional arrival branch. One component is the likelihood control."""
    def __init__(self, hidden, components):
        super().__init__()
        if components < 1:
            raise ValueError("Empty mixture")
        self.projection = nn.Linear(hidden, components*5)

    def forward(self, state):
        slots = self.projection(state).reshape(len(state), -1, 5)
        return slots[..., 0], slots[..., 1:]

    @staticmethod
    def nll(logits, means, actual, scale):
        if scale <= 0 or means.shape != (*logits.shape,4) or actual.shape != (len(logits),4):
            raise ValueError("Invalid mixture targets")
        d = (means-actual.detach()[:,None]).square().sum(-1)
        terms = logits.log_softmax(1)-d/(2*scale**2)-2*log(2*pi*scale**2)
        return -terms.logsumexp(1).mean()

    @staticmethod
    def scores(logits, means, transport, score):
        # The callback must score every component against its own aligned fixture.
        if means.shape != (*logits.shape,4) or transport.shape != logits.shape[:1]:
            raise ValueError("Misaligned components")
        probability = score(means).sigmoid()
        if probability.shape != logits.shape:
            raise ValueError("Expected one score per component")
        weights = logits.softmax(1)
        entropy = -(weights*logits.log_softmax(1)).sum(1)
        return transport*(probability*weights).sum(1), entropy, entropy.exp()


def regions(grid):
    """Negative X, positive X, whole crop. Version 1 uses the rectified nest crop."""
    if grid.shape[1:] != (384,16,16):
        raise ValueError("Expected DINOv2 ViT-S/14 spatial tokens")
    return torch.stack([t.mean((2,3)) for t in (grid[:,:,:,:8],grid[:,:,:,8:],grid)],1)


class FixtureRegions(nn.Module):
    """I2. Return residual logits and the three region weights."""
    def __init__(self, mode):
        super().__init__()
        if mode not in ("fixed","attention"):
            raise ValueError(mode)
        self.mode = mode
        self.project = nn.Linear(384,32)
        self.position = nn.Parameter(torch.randn(3,32)*.02)
        self.fuse = nn.Linear(4,32) if mode=="attention" else nn.Linear(96,32)
        self.delta = nn.Sequential(nn.Linear(68,64),nn.SiLU(),nn.Linear(64,1))

    def score_from_tokens(self, code, tokens):
        if code.shape != (len(tokens),4) or tokens.shape[1:] != (3,384):
            raise ValueError("Unaligned fixture tokens")
        v = self.project(tokens) + self.position
        if self.mode=="attention":
            weights = ((self.fuse(code)[:,None]*v).sum(2)/sqrt(32)).softmax(1)
            pooled = (weights[:,:,None]*v).sum(1)
        else:
            weights = None
            pooled = self.fuse(v.flatten(1))
        delta = self.delta(torch.cat((code,pooled,pooled*code.repeat(1,8)),1))
        return delta.flatten(), weights

    def forward(self, code, tokens):
        return self.score_from_tokens(code,tokens)[0]


class Feasibility(nn.Module):
    """I3. Optional set predictor. It cannot alter the forced choice."""
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(7,16),nn.SiLU())
        self.classify = nn.Sequential(nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self, commands, code, transport, seat, mask):
        if (commands.ndim!=2 or commands.shape[1]!=3 or code.shape!=(*commands.shape,4)
                or any(v.shape!=commands.shape for v in (transport,seat,mask))
                or mask.dtype!=torch.bool or not mask.all()
                or not (commands.sort(1).values==commands.new_tensor([-12,12,32])).all()):
            raise ValueError("Expected the complete public menu")
        x = torch.cat(((commands/32.)[...,None],code,transport[...,None],seat[...,None]),-1)
        if not torch.isfinite(x).all() or not all(((v>=0)&(v<=1)).all() for v in (transport,seat)):
            raise ValueError("Invalid candidate predictions")
        h = self.phi(x.detach())
        return self.classify(torch.cat((h.amax(1),h.mean(1)),1)).flatten()


def forced_choice(scores):
    if scores.ndim!=2 or scores.shape[1]!=3 or not ((scores>=0)&(scores<=1)).all():
        raise ValueError("Incomplete or invalid command scores")
    best, index = scores.max(1)
    return scores.new_tensor([-12,12,32])[index], 1-best


def attribution(forecast, observed, transport, predicted_logits, measured_logits, labels):
    """I4. Offline only. Both sides use the same scorer and transport."""
    if (forecast.shape != observed.shape or forecast.shape != (*transport.shape,4)
            or any(v.shape!=transport.shape for v in (predicted_logits,measured_logits,labels))
            or not ((labels==0)|(labels==1)).all()):
        raise ValueError("Require complete matched groups")
    sf, so = [transport*x.sigmoid() for x in (predicted_logits,measured_logits)]
    f, risk = forced_choice(sf)
    o, _ = forced_choice(so)
    lookup = lambda x: labels.gather(1,x.argmax(1,keepdim=True)).flatten()
    return dict(first=f, substitution=o, risk=risk, opportunity=labels.amax(1),
                effect=lookup(so)-lookup(sf), forecast_error=(forecast-observed).norm(dim=2),
                observed_brier=(measured_logits.sigmoid()-labels).square(),
                margin=sf[:,1]-sf[:,2], measured_margin=so[:,1]-so[:,2])


def sensitivity(scorer, target, nests, valid):
    """I5. Differentiate only a copy of the teacher's measured hand."""
    if any(p.requires_grad for p in scorer.parameters()) or scorer.training:
        raise ValueError("Teacher must be frozen in eval mode")
    if nests.shape!=(len(target),2,32) or valid.shape!=(len(target),) or valid.dtype!=torch.bool:
        raise ValueError("Expected a pair of supported fixtures per eligible pickup")
    weights = torch.ones_like(target)
    if valid.any():
        c = target[valid].detach().repeat_interleave(2,0).requires_grad_(True)
        q = scorer(c,nests[valid].detach().flatten(0,1))
        grad, = torch.autograd.grad(q.sum(),c)
        b = grad.square().view(-1,2,4).mean(1)+1e-6
        w = (b/b.mean(1,keepdim=True)).clamp(.25,4.)
        weights[valid] = w/w.mean(1,keepdim=True)
    return weights.detach()


def contrast(scorer, predicted, nests, target_delta, valid):
    if not valid.any():
        return predicted.sum()*0
    q = scorer(predicted[valid].repeat_interleave(2,0),nests[valid].detach().flatten(0,1))
    a,b = q.view(-1,2).unbind(1)
    return F.smooth_l1_loss(a-b,target_delta[valid].detach())
