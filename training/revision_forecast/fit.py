"""Fit only start-to-grip readouts. No executed test outcome is a fitting target."""
import io
import sys
from time import perf_counter

import torch
from training.fixture_b_zeroshot.common import seal
from training.revision_study.receipts import publish
from training.revision_study.fit import named_hashes
from training.revision_placement.fit import module,load_panel,_arrival,inventory,reviewed,verify_fit,image,read_hand
from training.revision_encoders import features as enc
from training.revision_internals.fit import ordered
from training.revision_sliding.sensors import load
from .study import (OUT,ROOT,REPORT,HERE,PLAN,BASE,Forecast,read,verify,write,digest,require,COMMANDS)

METHODS=("mean","lookup","rgb","shuffled","dino","code","aware")


def parents():
    enc.check_parents()
    verify(enc.OUT,read(enc.OUT/"fit.json"))
    verify(enc.REPO,read(enc.OUT/"protocol.json")["repo"])
    verify(BASE,read(BASE/"fit.json"))
    verify(ROOT,read(BASE/"fit-plan.json")["sources"])
    require(digest(enc.CKPT)==enc.SHA,"Unpinned encoder")


class Frozen:
    def __init__(self,entry):
        self.t=entry.teacher
        ck=torch.load(BASE/f"models/seed-{self.t.seed}-full.pt",map_location="cpu",weights_only=True)
        require(ck["seed"]==self.t.seed and ck["teacher"]==self.t.digest,"Unpaired model")
        self.heads=[]
        for key in ("scorer","capacity"):
            m=module(key)
            m.load_state_dict(ck["states"][key])
            self.heads.append(m.eval().requires_grad_(False))
        self.norm=ck["states"]["norm"]
        self.initial=[named_hashes(m) for m in self.heads]

    def check(self):
        require(self.initial==[named_hashes(m) for m in self.heads],"Correction drift")
        self.t.assert_frozen()

    def __call__(self,c,v):
        def norm(a,k):
            mu,scale=self.norm[k]
            return ((a-mu)/scale).clamp(-6,6)
        out=self.t.head.scorer(c,v).flatten()
        for m in self.heads:
            out=out+m(norm(c,"c"),norm(v,"v"))
        return out


def bank(data):
    old=[data.nests[i] for i in verify_fit()["train"]]
    require(len(old)==224 and all(r.split=="train" for r in old),"Wrong placement split")
    _,keys,_=reviewed(old)
    pools={k:[] for k in ("IO","OI","near")}
    for t,(_,fixture,_) in zip(old,keys,strict=True):
        if t.side=="right" and fixture[3] in ("IO","OI"):
            pools[fixture[3]].append((t.trial_id,t.session,read_hand(t.folder),image(t.folder/"prepickup-nest-crop.png")))
    base=BASE/"train"
    for j in read(base/"manifest.json")["scenes"]:
        start=base/"starts"/j["scene_id"]
        verify(start,read(start/"receipt.json"))
        nest=load(start).nest_crop
        for h in COMMANDS:
            tid=j["branches"][str(h)]
            checks=read(base/"audit/attempts"/tid/"receipt.json")["files_sha256"]
            verify(base,{k:checks[k] for k in (f"trials/{tid}/arrival-wrist.png",f"trials/{tid}/encoders.npz")})
            pools["near"].append((tid,j["session_id"],_arrival(base/"trials"/tid),nest))
    require([len(pools[k]) for k in ("IO","OI","near")]==[48,48,36] and
            {r[0] for r in pools["near"]}==set(read(BASE/"fit-plan.json")["ids"]),"Wrong reference bank")
    return pools


def radius(c,sessions):
    d=torch.cdist(c.double(),c.double())
    same=torch.tensor([[i==j for j in sessions] for i in sessions])
    minima=d.masked_fill(same,torch.inf).amin(1)
    require(torch.isfinite(minima).all(),"Missing other-session comparison")
    return float(torch.quantile(minima,.95))


@torch.no_grad()
def cross(head,rows,y,pools):
    provenance=[]
    ids,views=[],[]
    for key,items in pools.items():
        hands=[r[2] for r in items]
        c=head.t.reader(torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]))
        v=head.t.head.fixture(torch.stack([r[3] for r in items]))
        threshold=radius(c,[r[1] for r in items])
        nearest,index=torch.cdist(y.double(),c.double()).min(1)
        for i,row in enumerate(rows):
            if (row.side=="left")!=(key=="near"):
                continue
            k=int(index[i])
            ok=float(nearest[i])<=threshold
            provenance.append(dict(pickup=row.trial_id,command=row.command,station=row.side,setting=key,
                reference=items[k][0],distance=float(nearest[i]),radius=threshold,included=ok))
            if ok:
                ids.append(i)
                views.append(v[k])
    require(len(provenance)==216 and len(ids)>0,"Support missing")
    ix=torch.tensor(ids)
    v=torch.stack(views)
    return (ix,v,head(y[ix],v).sigmoid()),provenance


def kernels(train,groups):
    offsets=[]
    blocks=[]
    for key in groups:
        x=train[groups[key]].flatten(1).double()
        center=x.mean(0)
        a=x-center
        scale=a.square().sum(1).mean().clamp_min(1e-15)
        offsets.append((center,a/scale))
        blocks.append(a@a.T/scale)
    return torch.stack(blocks),offsets


def solve(k,y):
    return torch.linalg.solve(k+.1*torch.eye(k.shape[-1],dtype=k.dtype),y-y.mean(1,keepdim=True))


def compile_map(bias,alpha,offsets):
    weights=torch.stack([a.T@b for (_,a),b in zip(offsets,alpha,strict=True)])
    mu=torch.stack([m for m,_ in offsets])
    return weights,bias-(mu.unsqueeze(2)*weights).sum(1)


def optimize(k,init,targets,order,crosses,head,aware):
    ix,v,p=crosses
    idx=torch.argsort(order.flatten())
    alpha=torch.nn.Parameter(init.clone())
    opt=torch.optim.AdamW([alpha],lr=.001,weight_decay=0)
    trace=[]
    center=targets.mean(1,keepdim=True)
    for step in range(160):
        opt.zero_grad(set_to_none=True)
        residual=k@alpha
        pred=center+residual
        fit=(pred-targets).square().sum()+.1*(alpha*residual).sum()
        seat=head(pred.flatten(0,1)[idx][ix].float(),v).sigmoid()
        aux=(seat-p).square().sum()
        loss=fit+float(aware)*aux
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_([alpha],5,error_if_nonfinite=True)
        trace.append([float(fit.detach()),float(aux.detach()),float(g)])
        opt.step()
    return alpha.detach(),trace


def run(check=False):
    enc.configure("cpu")
    parents()
    Forecast().plan()
    paths=[HERE/"fit.py",HERE/"study.py",PLAN,BASE/"fit.json",enc.OUT/"fit.json",enc.OUT/"train.pt",
           enc.OUT/"protocol.json",ROOT/"training/revision_internals/fit.py",ROOT/"training/revision_encoders/features.py"]
    data=inventory()
    train=ordered(data,"train")
    pools=bank(data)
    ids=[r.trial_id for r in train]
    require(ids==read(enc.OUT/"protocol.json")["order"] and len(set(t.session for t in train))==8,"Training order")
    groups={(side,c):[i for i,r in enumerate(train) if r.side==side and r.command==c]
            for side in ("left","right") for c in COMMANDS}
    order=torch.tensor(list(groups.values()))
    require(order.shape==(6,24) and len(order.unique())==144,"Archive cells")
    source=torch.load(enc.OUT/"train.pt",map_location="cpu",weights_only=True)
    k,off=kernels(source["dino"],groups)
    kr,roff=kernels(source["rgb"],groups)
    hands=[_arrival(r.folder) for r in train]
    w,f=torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands])
    generator=torch.Generator().manual_seed(477202)
    shuffled=torch.stack([cell[torch.randperm(24,generator=generator)] for cell in order])
    plan=dict(ids=ids,sessions=[r.session for r in train],order=order.tolist(),permutation=shuffled.tolist(),
              sources=seal(ROOT,[p.relative_to(ROOT) for p in paths]),models=list(METHODS))
    if check:
        verify(OUT,read(OUT/"fit.json"))
        require(plan==read(OUT/"fit-plan.json"),"Plan drift")
    else:
        write(OUT/"fit-plan.json",plan)
    files=["fit-plan.json"]
    for s,e in load_panel().items():
        start=perf_counter()
        head=Frozen(e)
        with torch.no_grad():
            y=e.teacher.reader(w,f)
        targets=y[order].double()
        crosses,log=cross(head,train,y,pools)
        generate=solve(k,targets)
        center=targets.mean(1)
        maps={"mean":y.mean(0),"lookup":center.float(),"rgb":compile_map(center,solve(kr,targets),roff),
              "shuffled":compile_map(center,solve(k,y[shuffled].double()),off),"dino":compile_map(center,generate,off)}
        traces={}
        for arm in ("code","aware"):
            a,traces[arm]=optimize(k,generate,targets,order,crosses,head,arm=="aware")
            maps[arm]=compile_map(center,a,off)
        head.check()
        e.assert_frozen()
        model=dict(seed=s,teacher=e.teacher.digest,maps=maps)
        receipt=dict(support=log,soft=crosses[2].tolist(),traces=traces,reader=y.tolist(),params=generate.numel())
        path=f"seed-{s}"
        if check:
            old=torch.load(OUT/(path+".pt"),map_location="cpu",weights_only=True)
            torch.testing.assert_close(model,old,atol=0,rtol=0)
            require(receipt==read(OUT/(path+".json")),"Fit replay drift")
        else:
            buf=io.BytesIO()
            torch.save(model,buf)
            publish(OUT/(path+".pt"),buf.getvalue())
            write(OUT/(path+".json"),receipt)
        files.extend([path+".pt",path+".json"])
        print("seed",s,"crosses",len(crosses[0]),"elapsed",round(perf_counter()-start,3),flush=True)
    if not check:
        write(OUT/"fit.json",seal(OUT,files))


if __name__=="__main__":
    run("check" in sys.argv)
