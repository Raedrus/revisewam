"""Held-out diagnostics only. No tuning, no filtering by an evaluator result."""
import numpy as np
import torch
from .contracts import check,REPORT,OUT,load,digest
from .cohorts import receipt,path,locked
from .effects import ARCHIVE
from .compact import COMPACT,validate as compact_folder
from .study import STUDY,data_for
from .bundle import load_core
from .targets import upstream,downstream,relabel
from .fit import observed_code
from .forecast import contexts,sessions,empty,inputs,evaluate


def summarize(probability,outcome):
    p=np.asarray(probability,float)
    y=np.asarray(outcome,float)
    check(p.shape==y.shape and np.isfinite(p).all() and np.logical_and(p>=0,p<=1).all(),"Probability")
    valid=(y==0)|(y==1)
    check((valid|(y==-1)).all(),"Unknown label")
    bins=[]
    for i in range(5):
        use=valid & (np.minimum(4,(p*5).astype(int))==i)
        if use.any():
            bins.append(dict(bin=i,n=int(use.sum()),observed=float(y[use].mean()),predicted=float(p[use].mean())))
    n=int(valid.sum())
    low=np.minimum(p*p,(1-p)**2)
    high=np.maximum(p*p,(1-p)**2)
    err=np.square(p-y)
    return dict(n=n,unknown=len(p)-n,positives=int((y==1).sum()),bins=bins,
          mean=float(p[valid].mean()) if n else None,brier=float(err[valid].mean()) if n else None,
          arbitrary_missing_bounds=[float(np.where(valid,err,d).mean()) for d in (low,high)],
          ece=sum(b["n"]*abs(b["observed"]-b["predicted"]) for b in bins)/n if n else None)


def summarize_link(logits,observed,names):
    p=logits.double().sigmoid().cpu().numpy()
    y=observed.cpu().numpy()
    result={}
    mask=np.ones(len(y),bool)
    for j,k in enumerate(names):
        if not mask.any():
            result[k]=None
        else:
            result[k]=summarize(p[mask,j],y[mask,j])
        mask=mask&(y[:,j]==1)
    target=np.where((y==0).any(1),0,np.where((y==1).all(1),1,-1))
    result["joint"]=summarize(p.prod(1),target)
    return result


def records(split,episodes):
    out=dict(episodes=len(episodes),transitions=[])
    for j in range(3):
        rows=[r[f"step{j}_x"] for r in episodes if f"step{j}_x" in r]
        out["transitions"].append(dict(segments=len(rows),commands=sum(map(len,rows))))
    if split.startswith("A_"):
        y=np.stack([r["transport"] for r in episodes])
        out.update(lift=int((y[:,0]==1).sum()),carry_started=int((y[:,1]==1).sum()),
             arrival=int((y[:,2]==1).sum()),missing_arrival_on_carry=int(((y[:,1]==1)&(y[:,2]==-1)).sum()),
             placements=int(out["transitions"][2]["segments"]))
    else:
        y=np.stack([r["outcome"] for r in episodes])
        out.update(entered=out["transitions"][2]["segments"],release=int((y[:,0]==1).sum()),
             conditional=int((y[:,1]>=0).sum()),completion=int((y[:,1]==1).sum()),
             withheld=int((y[:,0]==0).sum()),unknown=int((y[:,0]<0).sum()+((y[:,0]==1)&(y[:,1]<0)).sum()))
    return out


def prior_support(records,slots,held):
    by_id={r.token:r for r in records}
    check(len(set(slots))==len(slots) and set(slots)<=set(by_id),"Unregistered simple controls")
    rows=[by_id[k] for k in slots]
    check(all(r.role=="A_fit" for r in rows) and all(r.role=="A_valid" for r in held),"Control roles")
    return [[i for i,r in enumerate(rows) if r.end<h.start and r.group!=h.group] for h in held]


@torch.no_grad()
def inspect_seed(modules,banks,up,down,held,permitted):
    b=modules["base"]
    result=b(up["x0"],up["a"],up["g"])
    transport=summarize_link(result["survival"],up["y"],["lift","carry","arrival"])
    hand=observed_code(modules["reader"],down)
    v=modules["fixture"](down["nest"])
    mask=down["entered"]
    placement={}
    for name,logits in (("rollout",modules["score"](hand,v,down["g"])["logits"]),
                       ("direct",modules["direct_q"](hand,v))):
        placement[name]=summarize_link(logits[mask],down["y"][mask],["release","seat"])
    target=relabel(modules["reader"],up)
    x=inputs(b,up)
    eta,donors=contexts(banks["forecast"],held,x,up,torch.arange(len(held),device=up["x0"].device))
    y=evaluate(modules["forecast"],x,eta)
    direct_eta,_=contexts(banks["direct"],held,x,up,torch.arange(len(held),device=up["x0"].device))
    direct=modules["direct"](up["view"],x[-2],x[-1],direct_eta[0])
    scale=modules["forecast"].branches[0].codes.scale
    observed=target["arrival"]
    valid=target["okA"]
    mae={}
    pred={"forecast":y["arrival"],"direct":direct["arrival"],
          "empty":evaluate(modules["forecast"],x,empty(x[0]))["arrival"]}
    simple=banks["forecast"][0]
    # The two collectors can cross a draw boundary at different wall times.
    # For historical validation, restrict even the substitution and mean controls
    # to donors already closed before the query. Do not alter the deployed bank.
    from .controls import SimpleBank
    baseline=[]
    full=modules["simple"]
    for k,a,allowed in zip(up["key"],x[-2],permitted,strict=True):
        check(allowed,"No previous support for a reference query")
        view=SimpleBank(len(allowed)).to(a.device)
        for key in ("keys","commands","values"):
            getattr(view,key).copy_(getattr(full,key)[allowed])
        baseline.append(view(k,a[None],simple.k,simple.a))
    for j,name in enumerate(("mean","retrieval")):
        pred[name]=torch.cat([r[j] for r in baseline])
    for name,value in pred.items():
        e=(value[valid]-observed[valid])/scale
        mae[name]=dict(n=len(e),mse=float(e.square().mean()),mae=float(e.abs().mean()))
    return dict(transport=transport,placement=placement,forecast=mae,
        simple_donors={h.token:len(z) for h,z in zip(held,permitted)},
        eligible_support={str(j):sum(int(eta[0][j][i,-1]) for i in range(len(held))) for j in (0,1)})


def run():
    cfg=load(ARCHIVE)
    rows=locked("archive")["rows"]
    details={}
    for role in ("A_fit","A_valid","B_old_fit","B_old_valid"):
        rr,samples,key=data_for(rows,role)
        details[role]=records(role,samples)|dict(digest=key)
        if role=="A_fit":
            support=sessions(rr)
        if role=="A_valid":
            up=upstream(samples,"cuda")
            held=sessions(rr)
        if role=="B_old_valid":
            down=downstream(samples,"cuda")
    receipt(REPORT/"archive-summary.json",dict(archive=digest(path("archive")),splits=details))
    report={}
    for s in cfg["train"]["seeds"]:
        modules,banks,meta=load_core(compact_folder(s),"cuda")
        eligible=prior_support(support,meta["meta"]["retrieval"],held)
        report[str(s)]=inspect_seed(modules,banks,up,down,held,eligible)|dict(model=meta["signature"])
    receipt(REPORT/"held-out.json",report)
    for s,r in report.items():
        print(s,{k:round(v["mse"],5) for k,v in r["forecast"].items()},
              "Q Brier",r["placement"]["rollout"]["joint"]["brier"])


if __name__=="__main__":
    run()
