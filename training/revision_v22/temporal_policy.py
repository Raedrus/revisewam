"""Causal P1 first-row decoder. No episode IDs, timers, teacher or simulator interfaces."""
import numpy as np
import torch
from torch import nn
from training.revision_v2.contracts import check,verify,load
from .motion_readout import components,decode
from .release_actor import predicted_frame


def measured_feature(pos,prior,reference):
    # Match the frozen offline sensor transform, including float64 differencing.
    current=np.asarray(pos,np.float64)
    error=current-reference
    change=np.linalg.norm(current[:3]-np.asarray(prior,np.float64)[:3])
    x=np.r_[np.linalg.norm(error[:2])*1000.,abs(error[2])*1000.,
            np.rad2deg(np.linalg.norm(error[3:])),change*10000.]
    check(x.shape==(4,) and np.isfinite(x).all(),'Unresolved observation')
    return np.arcsinh(x).astype(np.float32)


def advance(window,item):
    check(item.shape==(4,) and item.dtype==np.float32,'Wrong observation')
    if window is None:return np.repeat(item[None],8,axis=0)
    check(window.shape==(8,4) and window.dtype==np.float32,'Invalid causal history')
    return np.concatenate((window[1:],item[None]))


class MotionDecoder(nn.Module):
    """One learned sensor estimate, three independent P1 preactivations and bounded outputs."""
    def __init__(self,states,coefficients):
        super().__init__()
        check(len(states)==3 and all(set(s)=={'location','log_scale'} for s in states)
              and coefficients.shape==(3,5),'Incompatible sensor model')
        for name in ('location','log_scale'):
            values=torch.stack([s[name] for s in states])
            check(values.shape==(3,8,4) and torch.isfinite(values).all(),'Invalid sensor parameters')
            self.register_buffer(name,values)
        check(torch.isfinite(coefficients).all(),'Invalid readout')
        self.register_buffer('weights',coefficients)

    def evidence(self,window):
        check(window.shape[-2:]==(8,4),'Invalid history')
        cost=self.log_scale.clamp(-2.,5.55).exp()*(window.unsqueeze(-3)-self.location)
        prob=(-torch.logsumexp(cost,dim=(-2,-1))).sigmoid().mean(-1,keepdim=True)
        return torch.logit(prob,eps=1.e-6)

    def forward(self,window,prior,measured,previous):
        signal=self.evidence(window).expand_as(prior)
        x=components(prior,signal,measured.expand_as(prior),previous.expand_as(prior))
        return decode(x,self.weights)[0]


class MotionContext:
    def __init__(self,directory):
        manifest=load(directory/'bundle.json')
        verify(directory,manifest)
        check(set(manifest)=={'0.pt','1.pt','2.pt','readout.pt','reference.json'},'Untested feature version')
        self.reference=load(directory/'reference.json')
        def tensor(name):return torch.load(directory/name,weights_only=True,map_location='cpu')
        self.decoder=MotionDecoder([tensor(f'{k}.pt') for k in range(3)],tensor('readout.pt')).eval().cuda()
        self.window=self.frame=None

    def observe(self,pos,prior,entry,goal):
        if entry is not None:
            self.frame=predicted_frame(self.reference,entry,goal)
            self.window=None
        check(self.frame is not None,'No optical entry')
        self.window=advance(self.window,measured_feature(pos,prior,self.frame))
        return torch.as_tensor(self.window,device='cuda')
