"""Grouped placement training, fixed endpoints and independent sensor validation."""
import io
from time import perf_counter
import cv2
import numpy as np
import torch

from training.revision_study.receipts import write, publish
from training.revision_study.fit import configure
from training.revision_study.registry import SEEDS, load_teacher
from training.fixture_b_zeroshot.common import seal
from .data import (ROOT, CODE, OUT, PLAN, EXTENDED, ZOOM, read, require, digest, verify,
                   read_hand, inventory, reviewed, image, grouped_pairs, folds)
from .models import Interaction, OldState, ARMS, DIAGNOSTICS, UPDATES, normalize, train_steps, supervised, thumb
from .views import tab_only, bounds, crop


def pack(path,obj):
    buf=io.BytesIO()
    torch.save(obj,buf)
    publish(path,buf.getvalue())


def visual_controls(path):
    rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    outside=rgb.copy()
    # Constant exclusion covers the maximum central tab width, independent of its contour.
    outside[:,int(.40*rgb.shape[1]):int(.60*rgb.shape[1])]=0
    imgs=[crop(rgb,ZOOM),crop(rgb,EXTENDED),crop(tab_only(rgb),EXTENDED),crop(outside,EXTENDED)]
    return torch.from_numpy(np.stack(imgs).transpose(0,3,1,2)).float()/255.


def observations(rows):
    hands=[read_hand(r.folder) for r in rows]
    wrist=torch.stack([h.wrist for h in hands])
    finger=torch.stack([h.fingers for h in hands])
    nest=torch.stack([image(r.folder/"prepickup-nest-crop.png") for r in rows])
    variants=torch.stack([visual_controls(r.folder/"arrival-wrist.png") for r in rows])
    pixels={"reader":thumb(wrist)}
    pixels.update({k:thumb(variants[:,i]) for i,k in enumerate(DIAGNOSTICS)})
    return wrist,finger,nest,pixels


@torch.no_grad()
def frozen(t,wrist,finger,nest):
    code=torch.cat([t.reader(x,f) for x,f in zip(wrist.split(32),finger.split(32),strict=True)])
    v=torch.cat([t.head.fixture(n) for n in nest.split(32)])
    q=t.head.scorer(code,v).flatten()
    require(torch.allclose(q,t.head(code,nest),atol=1e-5,rtol=1e-5),"Head composition")
    return code,v,q


def record(model,fn):
    start=perf_counter()
    log=train_steps(model,fn)
    return dict(seconds=perf_counter()-start,trainable=[n for n,p in model.named_parameters()],
                count=sum(p.numel() for p in model.parameters()),trace=log)


def fit_fold(t,rows,y,meta,pixels,finger,base,fit_idx,test_idx,name):
    require(not set(fit_idx)&set(test_idx),"Overlapping validation")
    require(all(rows[i].split=="train" for i in fit_idx),"Non-training placement")
    require(not {rows[i].session for i in fit_idx}&{rows[i].session for i in test_idx},"Session leakage")
    train=torch.tensor(fit_idx,dtype=torch.long)
    test=torch.tensor(test_idx,dtype=torch.long)
    pairs=torch.tensor(grouped_pairs([meta[i] for i in fit_idx],y[train]),dtype=torch.long)
    c,v,q=base
    c,cm,cs=normalize(c,train,.02)
    v,vm,vs=normalize(v,train,.02)
    f,fm,fs=normalize(finger,train,.00005)
    stats={k:normalize(value,train,.04) for k,value in pixels.items()}
    states={"norm":dict(cm=cm,cs=cs,vm=vm,vs=vs,fm=fm,fs=fs,pm=stats["reader"][1],ps=stats["reader"][2])}
    log={}
    scores={"keep":q}
    drift={}
    for arm in ("old",*ARMS):
        torch.manual_seed(3100+t.seed)
        parent=q if arm=="old" else scores["old"]
        def criterion(delta):
            return supervised(parent[train]+delta,y[train],pairs)
        if arm in ("old","old_plus"):
            model=OldState(arm=="old_plus")
            log[arm]=record(model,lambda:criterion(model(c[train],v[train])))
            scores[arm]=parent+model(c,v)
        else:
            model=Interaction(arm)
            x,mu,std=stats[arm if arm in DIAGNOSTICS else "reader"]
            changed=(x+.01/std).clamp(-6,6)
            xf,ff,vf=x[train],f[train],v[train]
            bright=changed[train]
            def loss():
                h=model.measure(xf,ff)
                h2=model.measure(bright,ff)
                return criterion(model.term(h,vf))+.1*(h2-h).square().mean()
            log[arm]=record(model,loss)
            h=model.measure(x,f)
            scores[arm]=parent+model.term(h,v)
            effect=(h[test]-model.measure(changed[test],f[test])).square().mean().sqrt()
            scale=h[train].std(0,unbiased=False).square().mean().sqrt()
            drift[arm]=float(effect/scale.clamp_min(1e-6)) if scale.item()>.0001 else 1e6
            states["norm"][arm+"_mu"]=h[train].mean(0)
            states["norm"][arm+"_std"]=h[train].std(0,unbiased=False).clamp_min(1e-6)
            if arm in DIAGNOSTICS:
                states["norm"][arm+"_pixel_mean"]=mu
                states["norm"][arm+"_pixel_std"]=std
        require(torch.isfinite(scores[arm]).all().item(),"Invalid score")
        states[arm]=model.state_dict()
    t.assert_frozen()
    path=OUT/f"seed-{t.seed}"/name
    pack(path/"models.pt",dict(seed=t.seed,teacher=t.digest,states=states))
    write(path/"optimization.json",log)
    write(path/"predictions.json",dict(teacher=t.digest,seed=t.seed,fold=name,
          train=[rows[i].trial_id for i in fit_idx],held=[rows[i].trial_id for i in test_idx],
          pairs=len(pairs),drift=drift,logits={k:v[test].tolist() for k,v in scores.items()}))
    print(t.seed,name,len(train),len(test),len(pairs),flush=True)


def run():
    configure("cpu")
    data=inventory()
    rows=sorted(data.nests.values(),key=lambda r:(r.split!="train",r.trial_id))
    n=sum(r.split=="train" for r in rows)
    require((n,len(rows)-n)==(224,96),"Unexpected placement inventory")
    fold=folds(rows[:n])
    y,meta,labels=reviewed(rows)
    paths=[PLAN,*[CODE/k for k in ("__init__.py","models.py","data.py","views.py","fit.py")],
           ROOT/"training/guide_reversal/observations.py",ROOT/"training/revision_study/fit.py",
           ROOT/"training/rack_skills.py",ROOT/"training/revision_study/registry.py"]
    sources=seal(ROOT,[p.relative_to(ROOT) for p in paths])
    OUT.mkdir()
    write(OUT/"protocol.json",dict(sources=sources,labels=labels,inventory=data.summary()["digest"],
        seeds=list(SEEDS),steps=UPDATES,folds=fold.tolist(),train=[r.trial_id for r in rows[:n]],
        development=[r.trial_id for r in rows[n:]],parent=digest(ROOT/"REVISEWAM_ARCHITECTURE_MASTER.md"),
        settings=dict(device="cpu",lr=.001,weight_decay=.0001,clip=5,batch="full train fold")))
    write(OUT/"plan.sha256.json",seal(OUT,["protocol.json"]))
    wrist,finger,nest,pixels=observations(rows)
    for seed in SEEDS:
        t=load_teacher(seed)
        t.assert_frozen()
        initial=t.hashes()
        base=frozen(t,wrist,finger,nest)
        for k in range(4):
            fit_fold(t,rows,y,meta,pixels,finger,base,np.flatnonzero(fold!=k).tolist(),
                     np.flatnonzero(fold==k).tolist(),f"fold-{k}")
        fit_fold(t,rows,y,meta,pixels,finger,base,list(range(n)),list(range(n,len(rows))),"refit")
        t.assert_frozen()
        write(OUT/f"seed-{seed}"/"teacher.json",dict(before=initial,after=t.hashes(),provenance=t.provenance))
    verify(ROOT,sources|labels)
    write(OUT/"fit.json",seal(OUT,sorted(p.relative_to(OUT) for p in OUT.rglob("*") if p.is_file())))


if __name__=="__main__":
    run()
