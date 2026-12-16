"""Report parameter counts by role. This introspection never changes the deployed modules."""
import torch
import numpy as np
from .common import *
from . import models as m,packets,fit,port
from training.revision_v224 import worker
from training.revision_v22.invocation import Bank


def total(module):return sum(p.numel() for p in module.parameters())


def elements(x):
    if isinstance(x,torch.Tensor):return x.numel()
    if isinstance(x,dict):return sum(elements(y) for y in x.values())
    if isinstance(x,(tuple,list)):return sum(elements(y) for y in x)
    return 0


def describe():
    lock=fit.checkpoints()
    identity,paths=port.production()
    service=worker.Service()
    bank=Bank(paths['actor'],paths['p1'])
    actors=[[total(a) for a in g] for g in bank.live.actors]
    motion={str(index):dict(short=total(net),slow_tensors=elements(forecast)) for index,(net,forecast) in service.fits.items()}
    active={}
    for seed in lock['seeds']:
        weights=packets.read(fit.MODEL/(seed+'.pt'))
        response=m.frozen(m.Response,weights['response']['both'])
        router=m.frozen(m.Router,weights['router'])
        g=m.frozen(m.GraspForecast,weights['forecast'],len(weights['forecast']['centres']))
        direct=m.frozen(m.Direct,weights['direct'])
        active[seed]=dict(response=total(response),pickup=total(g),option_and_belief=total(router),
                          direct_rival=total(direct),retrieval_scalars=elements(weights['memory']))
    return dict(bundle=identity,trainable_at_inference=0,backbone=total(service.net),motor=actors,
        local_predictors=motion,seeds=active,scope='Module sizes per copy. Motor and visual checkpoints may be replicated across isolated workers. Slow tensors include cached keys, fitted maps and buffers. Do not add them as independent learned parameters. The response module retains its unused seating output. The RGB reviewer is outside the inference bundle.')


if __name__=='__main__':
    torch.set_num_threads(1)
    output=REPORT/'profile.json'
    x=describe()
    if output.exists():check(x==load(output),'Changed dimensions')
    else:publish(output,x)
