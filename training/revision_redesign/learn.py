"""Matched reader updates on session-held-out placements and pickup predictions."""
from statistics import fmean
import torch
from torch.nn import functional as F

from training.revision_discovery.models import OldState, train_steps, supervised
from training.revision_blueprint.discovery import brier
from .common import require
from .model import (Baseline,Detail,Transport,Direct,Calibration,norm,stats,operator,
                    fold_operator,features,compile_map,predict,forecast_loss,feedback)

DETAILS={f"{kind}{width}":(kind if kind in ("generic","finger","wrist") else "joint",width)
         for width in (1,2) for kind in ("sequential","detached","coupled","generic","finger","wrist")}
CANDIDATES=("coupled1","coupled2")
CONTROLS=("baseline","old","wide")


def optimize(net,objective):
    trace=train_steps(net,objective,steps=120)
    return dict(count=sum(p.numel() for p in net.parameters()),trace=trace)


def operators(a):
    js=stats(a["joints"][:144],.001)
    x=features(a,js)
    cell=a["cell"]
    def dev(z):
        return operator(z[:144],cell[:144],z[144:],cell[144:])
    oof=fold_operator(x[:144],cell[:144],a["folds"][:144])
    require((oof[a["folds"][:144,None]==a["folds"][None,:144]]==0).all(),"Cross fold contamination")
    d=dev(x)
    rng=torch.Generator().manual_seed(478103)
    perm=torch.arange(144)
    for k in range(6):
        ix=(cell[:144]==k).nonzero().flatten()
        perm[ix]=ix[torch.randperm(len(ix),generator=rng)]
    lookup=(cell[144:,None]==cell[None,:144]).float()/24
    return dict(js=js,x=x,cell=cell,fold=oof,eval=dict(dino=d,rgb=dev(a["rgb"]),
                command=lookup,mean=torch.ones_like(d)/144,shuffled=d[:,perm]))


def transfer(ops,y):
    train,dev=y[:144].detach(),y[144:].detach()
    sd=train.std(0,unbiased=False)
    errors={k:(((w@train-dev)/sd.clamp_min(.01))**2).mean(1) for k,w in ops["eval"].items()}
    mse={k:float(v.mean()) for k,v in errors.items()}
    ref=min(v for k,v in mse.items() if k!="dino")
    return dict(std=sd.tolist(),mse=mse,gain=1-mse["dino"]/max(1e-12,ref),
        within={k:[float(v[ops["cell"][144:]==j].mean()) for j in range(6)] for k,v in errors.items()})


def normalize_inputs(p,a,fit):
    scales={k:stats(p[k][fit],floor) for k,floor in (("tokens",.04),("hand",.04),("f",.00005))}
    def hand(b):
        return norm(b["hand"],scales["hand"]),norm(b["f"],scales["f"])
    return scales,hand(p),hand(a),norm(p["bright"],scales["hand"]),norm(p["tokens"],scales["tokens"])


def baseline(seed,hybrid,teacher,fit,p,a,h,arch,bright,n,objective):
    torch.manual_seed(480000+seed)
    if hybrid is not None:
        return (hybrid["c"],hybrid["v"],hybrid["q"],hybrid["archive"]),None,None
    net=Baseline()
    def loss():
        c=net.hand(h[0][fit],h[1][fit])
        v=net.nest(n[fit])
        z=net.logits(c,v)
        return objective(z)+.1*(net.hand(bright[fit],h[1][fit])-c).square().mean()
    log=optimize(net,loss)
    c,v=net.hand(*h),net.nest(n)
    return (c,v,net.logits(c,v),net.hand(*arch)),net.state_dict(),log


def fit_fold(seed,pack,ops,fold,hybrid=None,teacher=None,stream=None):
    p,a=pack["placement"],pack["archive"]
    fit=((p["folds"]>=0)&(p["folds"]!=fold)).nonzero().flatten()
    held=(p["folds"]==fold).nonzero().flatten()
    require(set(p["sessions"][fit].tolist()).isdisjoint(p["sessions"][held].tolist()),"Session leak")
    positions=torch.full((len(p["y"]),),-1)
    positions[fit]=torch.arange(len(fit))
    pairs=positions[p["pairs"]]
    pairs=pairs[(pairs>=0).all(1)]
    def criterion(z):
        return supervised(z,p["y"][fit],pairs)
    scales,h,arch,bright,n=normalize_inputs(p,a,fit)
    logs,weights,drift,trans,maps={},{},{},{},{}
    (c,v,q,ca),base,logs["baseline"]=baseline(seed,hybrid,teacher,fit,p,a,h,arch,bright,n,criterion)
    cstat,vstat=stats(c[fit],.02),stats(v[fit],.02)
    cn,vn=norm(c,cstat),norm(v,vstat)
    scales.update(c=cstat,v=vstat)
    scores={"baseline":q}
    heads={}
    for mode in ("old","wide"):
        torch.manual_seed(480100+seed)
        head=OldState(mode=="wide")
        parent=q if mode=="old" else scores["old"]
        logs[mode]=optimize(head,lambda:criterion(parent[fit]+head(cn[fit],vn[fit])))
        scores[mode]=parent+head(cn,vn)
        weights[mode]=head.state_dict()
        heads[mode]=head
    # Archive labels used in the gradient path come exclusively from the 144 TRAIN rows.
    aw,af=arch[0][:144],arch[1][:144]
    state=dict(scales=scales,base=base,heads=weights,maps=maps,hybrid=hybrid is not None,js=ops["js"])
    if fold==-1:
        maps["baseline"]=compile_map(ops["x"][:144],a["cell"][:144],ca[:144])
        trans["baseline"]=transfer(ops,ca)
    if stream is not None:
        require(fold==-1,"Feedback only on the full placement training pool")
        incoming=stream(state,heads)
    for name,(kind,width) in DETAILS.items():
        torch.manual_seed(480200+seed)
        reader=Detail(width,kind)
        coupled=name.startswith(("coupled","wrist","finger"))
        model=torch.nn.ModuleDict({"reader":reader})
        if stream is not None:
            model["cal"]=Calibration()
        def loss():
            r=reader.hand(h[0][fit],h[1][fit])
            changed=reader.hand(bright[fit],h[1][fit])
            err=criterion(scores["old"][fit]+reader.term(r,vn[fit]))+.1*(changed-r).square().mean()
            y=reader.hand(aw,af)
            if not name.startswith("sequential"):
                err=err+.25*forecast_loss(ops["fold"],y,stop=not coupled)
            if stream is not None:
                predicted=incoming["op"]@(y if coupled else y.detach())
                z=incoming["old"]+reader.term(predicted,incoming["vn"])
                logit=model["cal"](incoming["t"]*z.sigmoid()).reshape(-1,4,3)
                task,pair=feedback(logit,incoming["labels"])
                err=err+task+.25*pair
            return err
        logs[name]=optimize(model,loss)
        weights[name]=reader.state_dict()
        if stream is not None:
            state.setdefault("cal",{})[name]=model["cal"].state_dict()
        r=reader.hand(*h)
        scores[name]=scores["old"]+reader.term(r,vn)
        amp=r[fit].std(0,unbiased=False).square().mean().sqrt()
        change=reader.hand(bright[held],h[1][held])-r[held]
        drift[name]=float(change.square().mean().sqrt()/amp) if amp>1e-4 else 1e6
        if fold==-1:
            y=reader.hand(*arch)
            trans[name]=transfer(ops,y)
            maps[name]=compile_map(ops["x"][:144],a["cell"][:144],y[:144])
            actual=predict(maps[name],ops["x"][144:],a["cell"][144:])
            torch.testing.assert_close(actual,ops["eval"]["dino"]@y[:144],atol=2e-5,rtol=1e-5)
    for k in (1,2):
        if stream is None:
            torch.testing.assert_close(scores[f"sequential{k}"],scores[f"detached{k}"],atol=0,rtol=0)
    if fold==-1:
        i,j=pack["cross"].T
        qt=teacher.head.scorer(ca[i],v[j]).flatten() if hybrid is not None else None
        if hybrid is None:
            ref=Baseline()
            ref.load_state_dict(base)
            qt=ref.eval().requires_grad_(False).logits(ca[i],v[j])
        qt=qt+heads["old"](norm(ca[i],cstat),vn[j])
        crops=ops["x"][:144,:12288].reshape(-1,2,16,384).mean(2).flatten(1)[i]
        joint=ops["x"][:144,12288:][i]
        for name in ("direct","direct_aux"):
            torch.manual_seed(480300+seed)
            net=Direct()
            def direct_loss():
                out=net.compact(crops,joint,a["cell"][i],vn[j])
                err=F.binary_cross_entropy_with_logits(out[:,0],qt.detach().sigmoid())
                if name=="direct_aux":
                    err=err+.25*F.mse_loss(out[:,1:],ca[i].detach())
                return err
            logs[name]=optimize(net,direct_loss)
            weights[name]=net.state_dict()
        if stream is not None:
            state["feedback"],logs["feedback"]=fit_direct(incoming,seed)
    result=dict(fit=fit.tolist(),held=held.tolist(),pairs=len(pairs),drift=drift,transfer=trans,logs=logs,
                logits={k:z[held].tolist() for k,z in scores.items()})
    return state,result


def fit_direct(b,seed):
    """Paired task-only and task + hand controls. Third arm bypasses archive mapping."""
    results,logs={},{}
    for name in ("outcome","outcome_aux","no_archive"):
        torch.manual_seed(480300+seed)
        net=Direct()
        model=torch.nn.ModuleDict({"net":net,"cal":Calibration()})
        def loss():
            out=net(b["x"],b["cell"],b["vn"])
            z=out[:,0]+(b["old"] if name=="no_archive" else 0)
            logits=model["cal"](b["t"]*z.sigmoid()).reshape(-1,4,3)
            task,pair=feedback(logits,b["labels"])
            aux=F.mse_loss(out[b["arrived"],1:],b["observed"][b["arrived"]]) if name=="outcome_aux" else 0
            return task+.25*pair+.25*aux
        logs[name]=optimize(model,loss)
        results[name]=model.state_dict()
    return results,logs


def summarize(records,p):
    out={}
    for split,parts in (("folds",records[:-1]),("development",records[-1:])):
        indices=[i for r in parts for i in r["held"]]
        if not indices:
            continue
        require(sorted(indices)==list(range(260) if split=="folds" else range(260,356)),"Wrong held rows")
        out[split]={k:brier([v for r in parts for v in r["logits"][k]],p["y"][indices],
                           p["sessions"][indices].tolist()) for k in parts[0]["logits"]}
    out["drift"]={k:max(r["drift"][k] for r in records) for k in DETAILS}
    out["transfer"]=records[-1]["transfer"]
    return out


def screen(records):
    out={}
    for name in CANDIDATES:
        controls=(*CONTROLS,"generic"+name[-1],"sequential"+name[-1])
        gaps={k:[min(r[k][x] for x in controls)-r[k][name] for r in records] for k in ("folds","development")}
        gains=[r["transfer"][name]["gain"] for r in records]
        drift=max(r["drift"][name] for r in records)
        stable=all(min(r["transfer"][name]["std"])>1e-4 for r in records)
        placement=drift<.25 and all(fmean(v)>=.005 and sum(x>0 for x in v)>=2 for v in gaps.values())
        archive=stable and fmean(gains)>=.05 and sum(x>0 for x in gains)>=2
        out[name]=dict(gaps=gaps,gain=gains,drift=drift,placement=placement,archive=archive,
                       eligible=placement and archive)
    return out
