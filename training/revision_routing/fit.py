"""One-scalar positive control. Forecasts use public starts and TRAIN neighbors only."""
from pathlib import Path
import time
import torch
from torch import nn
from training.revision_discovery.data import (ROOT, read, require, verify, digest, inventory,
    reviewed, grouped_pairs, image, read_hand)
from training.revision_discovery.models import Interaction, dense, thumb, train_steps, supervised
from training.revision_discovery.fit import pack
from training.revision_discovery.forecast import starts
from training.revision_study.registry import SEEDS
from training.revision_study.fit import configure
from training.revision_study.receipts import write
from training.revision_stage2.predict import load_panel
from training.revision_qualification.old_heads import _verify
from training.breakaway_hold_repair_v3.pickup_policy import load_models
from training.fixture_b_zeroshot.common import seal

CODE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-routing-20261212-v1"
REPORT=ROOT/"reports/revision-routing-20261212"
PLAN=ROOT/"plans/revision-routing.md"


class Scalar(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader=Interaction("joint_1")
        self.bias=dense(32,16,1)

    def measure(self,p,f):
        return self.reader.measure(p,f).tanh()

    def score(self,h,v):
        return self.bias(v).flatten()+self.reader.term(h,v)


def prepare(hands):
    return thumb(torch.stack([h.wrist for h in hands])),torch.stack([h.fingers for h in hands])


def normalize(v,floor):
    return v.mean(0),v.std(0,unbiased=False).clamp_min(floor)


def apply(v,parameters):
    mean,std=parameters
    return ((v-mean)/std).clamp(-6.,6.)


def legacy(seed):
    _,methods=load_models(seed,"cpu")
    q,r,g=methods["original"]
    prev,pr,pg=methods["prev-vq"]
    require(g is pg and all(torch.equal(w,pr.state_dict()[k]) for k,w in r.state_dict().items()),
            "Historical scorer repair changed the reader or forecaster")
    return tuple(v.eval().requires_grad_(False) for v in (q,r,g,prev))


def run():
    configure("cpu")
    _verify()
    data=inventory()
    panel=load_panel()
    placements=[v for v in data.nests.values() if v.split=="train"]
    trials=[v for v in data.pickups.values() if v.split=="train"]
    require((len(placements),len(trials))==(224,144),"Incorrect membership")
    y,meta,labels=reviewed(placements)
    pairs=torch.tensor(grouped_pairs(meta,y))
    write(OUT/"train.json",dict(placements=[v.trial_id for v in placements],pickups=[v.trial_id for v in trials],
          inventory=data.summary()["digest"],labels=labels,pairs=len(pairs),goal=digest(PLAN),
          sources=seal(ROOT,[p.relative_to(ROOT) for p in [Path(__file__).resolve(),
                         ROOT/"training/revision_discovery/models.py",ROOT/"training/revision_discovery/data.py",
                         ROOT/"training/revision_discovery/forecast.py",ROOT/"training/revision_discovery/fit.py"]]),
          updates=300,neighbors=3,seeds=list(SEEDS)))
    p,f=prepare([read_hand(v.folder) for v in placements])
    nest=torch.stack([image(v.folder/"prepickup-nest-crop.png") for v in placements])
    hand=[read_hand(v.folder) for v in trials]
    ap,af=prepare(hand)
    ws,wr,q,tip,u,goal=starts(trials)
    for s,e in panel.items():
        t=e.teacher
        before=t.hashes()
        _,reader,_,_=legacy(s)
        with torch.no_grad():
            v=torch.cat([t.head.fixture(x) for x in nest.split(32)])
            codes=[]
            for r in (t.reader,reader):
                codes.append(torch.cat([r(torch.stack([h.wrist for h in hand[i:i+32]]),af[i:i+32])
                                         for i in range(0,len(hand),32)]))
        norms=[normalize(x,a) for x,a in [(p,.04),(f,.00005),(v,.02)]]
        pp,ff,vv=[apply(x,n) for x,n in zip((p,f,v),norms,strict=True)]
        torch.manual_seed(553001+s)
        model=Scalar()
        def loss():
            h=model.measure(pp,ff)
            bright=model.measure((pp+.01/norms[0][1]).clamp(-6,6),ff)
            return supervised(model.score(h,vv),y,pairs)+.1*(bright-h).square().mean()
        start=time.perf_counter()
        log=train_steps(model,loss,steps=300)
        scalar=model.measure(apply(ap,norms[0]),apply(af,norms[1]))
        e.assert_frozen()
        require(before==t.hashes(),"Changed teacher")
        pack(OUT/f"seed-{s}.pt",dict(seed=s,teacher=t.digest,model=model.state_dict(),norms=norms,code=codes,
            scalar=scalar,workspace=thumb(ws),wrist=thumb(wr),cmd=u,goal=goal))
        write(OUT/f"seed-{s}.json",dict(log=log,seconds=time.perf_counter()-start,
              before=before,after=t.hashes(),parameters=sum(p.numel() for p in model.parameters())))
        print(s,log[0],log[-1],flush=True)
    write(OUT/"fit.json",seal(OUT,["goal.md","train.json",*[f"seed-{s}.{k}" for s in SEEDS for k in ("pt","json")]]))


if __name__=="__main__":
    run()
