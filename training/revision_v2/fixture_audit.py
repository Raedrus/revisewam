"""Sensitivity of the frozen downstream scorer to legal evidence on held-out B.

The pairing key is only for auditor bookkeeping outside the model. Both arms
read actual RGB. A swap has no assigned outcome and never receives task credit.
"""
import numpy as np
import torch
from .compact import validate
from .contracts import REPORT,digest,check,load
from .effects import ARCHIVE
from .cohorts import receipt,locked
from .study import data_for
from .targets import downstream
from .fit import observed_code
from .bundle import load_core


def mapping(rows,swap):
    ids={(r["draw"],r["layout"],tuple(r["goal"])):i for i,r in enumerate(rows)}
    check(len(ids)==len(rows),"Multiple records in a matched old-task cell")
    out=[]
    for r in rows:
        draw,layout,goal=r["draw"],r["layout"],tuple(r["goal"])
        if swap=="nest":
            layout={"IO":"OI","OI":"IO"}[layout]
        elif swap=="hand":
            # A full cycle over the four registered commands, with fixed fixture.
            goal={(-12,13):(12,13),(12,13):(32,13),(32,13):(0,13),(0,13):(-12,13)}[goal]
        else:
            raise ValueError("Pairing")
        out.append(ids[draw,layout,goal])
    return out


def measure(y,x):
    err=(y-x).abs()
    return dict(mad=err.mean(0).tolist(),maximum=err.amax(0).tolist(),
                flips=((y>.5)!=(x>.5)).sum(0).tolist())


@torch.no_grad()
def run():
    check((REPORT/"audit_only/choice-analysis.json").exists(),"After comparison only")
    torch.set_num_threads(1)
    archive=locked("archive")
    rows,examples,key=data_for(archive["rows"],"B_old_valid")
    d=downstream(examples,"cuda")
    ix,iy=mapping(rows,"nest"),mapping(rows,"hand")
    obs=d["entered"]&d["entered"][iy]
    check(obs.any(),"No matched evidence")
    report={}
    for s in load(ARCHIVE)["train"]["seeds"]:
        net,_,rec=load_core(validate(s),"cuda")
        c=observed_code(net["reader"],d)
        v=net["fixture"](d["nest"])
        def prob(code,nest):
            q=net["score"](code,nest,d["g"])["logits"].double().sigmoid()
            return torch.column_stack((q,q.prod(1)))[obs]
        y=prob(c,v)
        rgb=(d["nest"]-d["nest"][ix]).abs()
        report[str(s)]=dict(model=rec["signature"],n=int(obs.sum()),
            nest_rgb_mean_change=float(rgb[obs].mean()),v_change=float((v-v[ix])[obs].abs().mean()),
            nest=measure(y,prob(c,v[ix])),hand=measure(y,prob(c[iy],v)),
            observed_mean=y.mean(0).tolist())
        print(s,report[str(s)]["nest"]["mad"],report[str(s)]["hand"]["mad"])
    receipt(REPORT/"audit_only/fixture-response.json",dict(held=key,diagnostic_only=True,
            columns=["opening","conditional","joint"],seeds=report))


if __name__=="__main__":
    run()
