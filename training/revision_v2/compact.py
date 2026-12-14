"""Lossless repack of PyTorch tensors for deployment, preserving all original receipts.

Individual support entries are views. PyTorch can serialize the entire backing
allocation even for one row. Copy only the visible elements. Compare typed
logical bytes (including unknown-value NaN bit patterns) before deployment.
"""
import argparse
import hashlib
import io
from collections import OrderedDict
import torch
from .contracts import OUT,REPORT,digest,check,serial,load,publish
from .cohorts import receipt
from .bundle import load_core

ORIGINAL=OUT/"k0"
COMPACT=OUT/"k0-compact"


def visible(x):
    if isinstance(x,torch.Tensor):
        return x.detach().cpu().clone(memory_format=torch.contiguous_format)
    if isinstance(x,dict):
        return type(x)((k,visible(v)) for k,v in x.items())
    if type(x) in (list,tuple):
        return type(x)(visible(v) for v in x)
    check(x is None or type(x) in (str,bool,int,float),"Invalid serialized type")
    return x


def content(x):
    acc=hashlib.sha256()
    def update(v):
        data=serial(v)
        acc.update(len(data).to_bytes(8,"little"))
        acc.update(data)
    def visit(s):
        if isinstance(s,torch.Tensor):
            t=s.detach().cpu()
            update(["tensor",str(t.dtype),list(t.shape)])
            acc.update(t.contiguous().numpy().tobytes())
        elif isinstance(s,dict):
            update(["dict",list(s)])
            for v in s.values():
                visit(v)
        elif type(s) in (list,tuple):
            update([type(s).__name__,len(s)])
            for v in s:
                visit(v)
        else:
            update([type(s).__name__,s])
    visit(x)
    return acc.hexdigest()


def manifest(seed):
    return REPORT/f"compact-{seed}.json"


def validate(seed):
    rec=load(manifest(seed))
    parent=ORIGINAL/str(seed)
    folder=COMPACT/str(seed)
    old=load(parent/"core.json")
    new=load(folder/"core.json")
    check(old["payload"]==rec["original"] and new["payload"]==rec["compact"] and
          old|{"payload":new["payload"]}==new and new["signature"]==rec["weights"] and
          digest(folder/"core.pt")==new["payload"],"Invalid repack chain")
    return folder


def run(seed):
    torch.set_num_threads(1)
    parent=ORIGINAL/str(seed)
    folder=COMPACT/str(seed)
    old=load(parent/"core.json")
    p=parent/"core.pt"
    check(old["meta"]["seed"]==seed and old["payload"]==digest(p),"Different original")
    source=torch.load(p,mmap=True,map_location="cpu",weights_only=True)
    sha=content(source)
    if not (folder/"core.pt").exists():
        stream=io.BytesIO()
        torch.save(visible(source),stream)
        publish(folder/"core.pt",stream.getvalue())
    compact=folder/"core.pt"
    check(content(torch.load(compact,map_location="cpu",weights_only=True))==sha,"Changed logical content")
    new=old|dict(payload=digest(compact))
    receipt(folder/"core.json",new)
    _,_,meta=load_core(folder,"cpu")
    check(meta==new,"Round-trip receipt")
    record=dict(seed=seed,original=old["payload"],compact=new["payload"],weights=old["signature"],
        logical_content=sha,original_bytes=p.stat().st_size,deployed_bytes=compact.stat().st_size)
    receipt(manifest(seed),record)
    validate(seed)
    print("Verified",seed,record["original_bytes"],record["deployed_bytes"],sha,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("seeds",nargs="+",type=int)
    for seed in cli.parse_args().seeds:
        run(seed)
