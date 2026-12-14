"""Training-only servo perturbation check on recorded contacts and camera features.

Linearize around each demonstration. This is a stress diagnostic, not an execution,
world-model result, prospective forecast or qualification signal.
"""
import argparse
import numpy as np
import torch
from .contracts import OUT,load,check
from .precompute import cached
from .registry import scheduled
from .imitate import assemble,mini
from .policy import models


@torch.no_grad()
def stress(model,episodes,noise=0.,seed=598,verbose=False):
    device=next(model.parameters()).device
    data=assemble(episodes,device)
    n=len(episodes)
    valid=data["mask"][:,:,0]
    length=valid.int().sum(-1)
    N=valid.shape[1]
    visual=model.encode_vision(data["desc"],data["spatial"])[data["idx"]]
    ctx=model.context(data["pixel"],data["xyz"][:,0],data["goal"])
    torch.manual_seed(seed)
    drift=torch.randn((n,7),device=device)*noise
    prev=data["prev"][:,0]
    dhat=torch.zeros_like(drift)
    delta_prev=torch.zeros_like(data["velocity"][:,0])
    hidden=None
    points,opening,events=[],[],[]
    for i in range(N):
        q=data["q"][:,i].clone()
        q[:,:7]+=drift
        dx=(data["j"][:,i]@drift[...,None]).squeeze(-1)
        xyz=data["xyz"][:,i]+dx
        dq=data["dq"][:,i].clone()
        dq[:,:7]+=dhat
        vel=data["velocity"][:,i]+dx-delta_prev
        b,hidden=model.observe(q[:,None],prev[:,None],xyz[:,None],vel[:,None],dq[:,None],
                               data["age"][:,i,None],visual[:,i,None],ctx[:,None],hidden)
        a,e=model.decode(b[:,0],data["goal"],data["pinv"][:,i])
        predicted=a[:,0,:7].clamp(-.09,.09)
        jaw=a[:,0,7:].clamp(0,.04)
        prev=torch.cat((q[:,:7]+predicted,jaw,jaw),-1)
        # Mean action response measured on old-task demonstration records.
        dhat=.15*(predicted-data["chunk"][:,i,0,:7])
        drift=drift+dhat
        delta_prev=dx
        points.append(dx)
        opening.append(jaw[:,0])
        events.append(e[:,0].argmax(-1))
    error=torch.stack(points,1)[:,:,:3].norm(dim=-1)*1000
    jawerr=(torch.stack(opening,1)-data["chunk"][:,:,0,7]).abs()*1000
    end=torch.stack(events,1)
    tt=torch.arange(N,device=device)
    first=torch.where((end==1)&valid,tt,4096).min(1).values+1
    where=(first-1).minimum(length-1)
    final=error[torch.arange(n),where]
    if verbose:
        changes=torch.stack(points,1)*1000
        for i in range(0,N,10):
            sel=valid[:,i]
            t=changes[sel,i,:3].median(0).values
            print(i,np.round(t.tolist(),2),round(float(error[sel,i].median()),2),
                  "jaw",round(float(jawerr[sel,i].median()),2))
    return dict(episodes=n,median_peak_mm=float((error*valid).max(1).values.median()),mae_mm=float(error[valid].mean()),
                median_end_mm=float(final.median()),worst_end_mm=float(final.max()),
                jaw_mae_mm=float(jawerr[valid].mean()),missing=int((first>length).sum()),
                early=int((first<length-8).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--start",type=int,default=4)
    p.add_argument("--stop",type=int,default=6)
    p.add_argument("--profile",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    net=models(OUT/"actors"/args.bundle)
    rows=[r for r in scheduled() if r["role"]=="demo_fit" and args.start<=r["draw"]<args.stop]
    for j,actor in enumerate(net):
        if args.profile is not None and j!=args.profile:
            continue
        samples=[cached(r,j) for r in rows]
        print(j,stress(actor,[x for x in samples if x],verbose=args.profile is not None),flush=True)
