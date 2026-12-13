"""Independent grouped placement checks and coefficient removals for interaction learning."""
import sys
import torch
from torch import nn
from training.revision_study.registry import load_teacher
from training.revision_study.fit import configure
from training.revision_discovery.models import supervised,OldState
from .common import OUT,HERE,read,write,load,save,require,digest,hashes,verify,ROOT
from .learn import fit_fold,operators,optimize,normalize_inputs,summarize,screen
from .feedback import builder
from .infer import frozen,allowed
from .model import (Detail,Transport,Baseline,Calibration,feedback,forecast_loss,features,
                    compile_map,predict,norm)

CHECK=OUT/"checks"


def ablations(seed,teacher,legacy,pack,ops,state,stream):
    p,a=pack["placement"],pack["archive"]
    fit=torch.arange(260)
    _,h,arch,bright,n=normalize_inputs(p,a,fit)
    scales=state["scales"]
    old=frozen(OldState(),state["heads"]["old"])
    batch=stream(state,dict(old=old))
    dev=allowed(load(OUT/"dev/inputs.pt"),legacy,seed)
    dx=features(dev,state["js"])
    dc=predict(state["maps"]["baseline"],dx,dev["cell"])
    if legacy:
        source=pack["hybrid"][seed]
        c,v,q=source["c"],source["v"],source["q"]
        dv=teacher.head.fixture(dev["nest"])
        dq=teacher.head.scorer(dc,dv).flatten()
    else:
        base=frozen(Baseline(),state["base"])
        c,v=base.hand(*h),base.nest(n)
        q=base.logits(c,v)
        dv=base.nest(norm(dev["tokens"],scales["tokens"]))
        dq=base.logits(dc,dv)
    vn=norm(v,scales["v"])
    dvn=norm(dv,scales["v"])
    parent=q+old(norm(c,scales["c"]),vn)
    dparent=dq+old(norm(dc,scales["c"]),dvn)
    aw,af=arch[0][:144],arch[1][:144]
    out={}
    for width in (1,2):
        for name,task_weight,pair_weight in (("both",1,.25),("no_task",0,.25),("no_pair",1,0)):
            torch.manual_seed(480200+seed)
            r=Detail(width,"joint")
            model=nn.ModuleDict({"reader":r,"cal":Calibration()})
            def loss():
                z=r.hand(h[0][fit],h[1][fit])
                changed=r.hand(bright[fit],h[1][fit])
                err=supervised(parent[fit]+r.term(z,vn[fit]),p["y"][fit],p["pairs"])+.1*(changed-z).square().mean()
                y=r.hand(aw,af)
                err=err+.25*forecast_loss(ops["fold"],y)
                pred=batch["old"]+r.term(batch["op"]@y,batch["vn"])
                logit=model["cal"](batch["t"]*pred.sigmoid()).reshape(-1,4,3)
                task,pair=feedback(logit,batch["labels"])
                return err+task_weight*task+pair_weight*pair
            info=optimize(model,loss)
            if name=="both":
                torch.testing.assert_close(r.state_dict(),state["heads"][f"coupled{width}"],atol=0,rtol=0)
            mapping=compile_map(ops["x"][:144],a["cell"][:144],r.hand(aw,af))
            detail=predict(mapping,dx,dev["cell"])
            out[name+str(width)]=dict(logits=(dparent+r.term(detail,dvn)).tolist(),trace=info["trace"])
    return out


def run(seed,mode):
    configure("cpu")
    verify(ROOT,read(CHECK/"protocol.json")["sources"])
    verify(OUT/"B",read(OUT/"B/seal.json"))
    pack=load(OUT/"cache.pt")
    ops=operators(pack["archive"])
    t=load_teacher(seed)
    transport=frozen(Transport(),load(OUT/f"B/seed-{seed}/transport.pt"))
    for arm in ("dino","hybrid"):
        legacy=arm=="hybrid"
        stream=builder(seed,ops,t,legacy,transport)
        path=OUT/f"B/seed-{seed}"/arm
        folder=CHECK/f"seed-{seed}"/arm
        if mode=="ablate":
            state=load(path/"export.pt")
            out=ablations(seed,t,legacy,pack,ops,state,stream)
            write(folder/"ablate.json",out)
            continue
        records=[]
        for k in range(4):
            # The same refit algorithm sees only the other three folds. Keep the
            # ordinary development rows out of this auxiliary score calculation.
            folds=pack["placement"]["folds"].clone()
            folds[folds==-1]=-2
            folds[folds==k]=-1
            subset=pack | dict(placement=pack["placement"]|dict(folds=folds))
            ix=pack["cross"]
            subset["cross"]=ix[folds[ix[:,1]]>=0]
            _,result=fit_fold(seed,subset,ops,-1,pack["hybrid"][seed] if legacy else None,
                              t if legacy else None,stream)
            require(len(result["held"])==65 and len(result["fit"])==195,"Wrong fold sizes")
            write(folder/f"fold-{k}.json",result)
            records.append(result)
            print(seed,arm,k,flush=True)
        records.append(read(path/"-1.json"))
        write(folder/"summary.json",summarize(records,pack["placement"]))
        t.assert_frozen()


if __name__=="__main__":
    if sys.argv[1]=="lock":
        write(CHECK/"protocol.json",dict(sources=hashes([HERE/"interaction_checks.py",HERE/"feedback.py",
            HERE/"review.py",HERE/"model.py",HERE/"learn.py",HERE/"infer.py",HERE/"fit.py",
            OUT/"train/inputs.pt",OUT/"train/decisions.sha256.json"])))
    elif sys.argv[1]=="close":
        write(CHECK/"screen.json",{arm:screen([read(CHECK/f"seed-{s}"/arm/"summary.json")
               for s in range(3)]) for arm in ("hybrid","dino")})
        write(CHECK/"seal.json",hashes([p for p in CHECK.rglob("*") if p.is_file()],CHECK))
    else:
        run(int(sys.argv[1]),sys.argv[2])
