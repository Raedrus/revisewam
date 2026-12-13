"""Interaction training. Import only reviewed RGB labels and recorded hand sensors."""
import sys
import torch
from training.revision_stage2.predict import _arrival
from training.revision_blueprint.discovery import wrist
from training.revision_encoders import features as enc
from .common import OUT,read,verify,digest,save,require,load,COMMANDS,write
from .model import Baseline,features,norm,operator,predict
from .infer import allowed,frozen


def data(stage):
    root=OUT/stage
    verify(root,read(root/"decisions.sha256.json"))
    verify(root,read(root/"blind.json"))
    review=read(root/"review.json")
    require(review["panels"]==digest(root/"blind.json"),"Unsealed labels")
    jobs=read(root/"manifest.json")["scenes"]
    ids=[j["branches"][str(c)] for j in jobs for c in COMMANDS]
    require(set(ids)==set(review["labels"]) and len(set(ids))==len(ids),"Wrong trials")
    y=torch.tensor([review["labels"][t] for t in ids],dtype=torch.float32).reshape(-1,4,3)
    return ids,y


def qualify(y):
    winners=(y==1).any(1)
    discordant=((y==1).any(2)&(y==0).any(2)).any(1)
    return dict(readable=int((y>=0).sum()),seated=(y==1).sum((0,1)).tolist(),
                commands=int(winners.any(0).sum()),discordant=int(discordant.sum()),
                supported=bool(winners.any(0).sum()>=2 and discordant.sum()>=4))


def stage():
    root=OUT/"train"
    require(not (root/"evaluated.json").exists(),"No physical grade in fit")
    ids,y=data("train")
    enc.configure("cuda")
    net=enc.vit()
    hands=[]
    arrived=[]
    for tid in ids:
        rec=read(root/"audit/attempts"/tid/"receipt.json")
        for k in ("arrival-wrist.png","encoders.npz"):
            f=f"trials/{tid}/{k}"
            verify(root,{f:rec["files_sha256"][f]})
        hands.append(_arrival(root/"trials"/tid))
        # A recorded PLACE stream certifies entry into PLACE. It supplies no terminal label.
        import numpy as np
        with np.load(root/"audit/instrumentation"/tid/"sensors.npz",allow_pickle=False) as a:
            arrived.append("q_place" in a)
    w=torch.stack([r.wrist for r in hands])
    save(root/"hand.pt",dict(image=w,patches=wrist(net,w),f=torch.stack([r.fingers for r in hands]),
            arrived=torch.tensor(arrived)))
    q=qualify(y)
    write(root/"support.json",dict(**q,review=digest(root/"review.json"),hand=digest(root/"hand.pt")))
    print(q)


def builder(seed,ops,teacher,legacy,net):
    root=OUT/"train"
    info=read(root/"support.json")
    verify(root,{"hand.pt":info["hand"],"review.json":info["review"]})
    _,labels=data("train")
    batch=allowed(load(root/"inputs.pt"),legacy,seed)
    hand=load(root/"hand.pt")
    @torch.no_grad()
    def build(state,heads):
        x=features(batch,state["js"])
        cell=batch["cell"]
        op=operator(ops["x"][:144],ops["cell"][:144],x,cell)
        c=predict(state["maps"]["baseline"],x,cell)
        sc=state["scales"]
        if legacy:
            v=teacher.head.fixture(batch["nest"])
            q=teacher.head.scorer(c,v).flatten()
            obs=teacher.reader(hand["image"],hand["f"])
            t=batch["legacy_t"]
        else:
            base=frozen(Baseline(),state["base"])
            v=base.nest(norm(batch["tokens"],sc["tokens"]))
            q=base.logits(c,v)
            obs=base.hand(norm(hand["patches"],sc["hand"]),norm(hand["f"],sc["f"]))
            t=net(x,cell).sigmoid().prod(1)
        vn=norm(v,sc["v"])
        return dict(op=op,old=q+heads["old"](norm(c,sc["c"]),vn),vn=vn,
                    observed=obs,arrived=hand["arrived"],t=t,x=x,cell=cell,labels=labels)
    return build


if __name__=="__main__":
    stage()
