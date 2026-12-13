"""Start-only scoring and immutable pre-motion decisions for each version."""
import sys,time
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from training.revision_study.fit import named_hashes
from training.revision_stage2.predict import load_panel,_score_seed
from training.revision_sliding.sensors import start
from training.revision_sliding.audit import camera,no_files
from training.revision_encoders import features as enc
from training.revision_blueprint.branches import regions
from training.revision_discovery.models import OldState
from .common import HERE,OUT,ROOT,COMMANDS,require,read,write,verify,digest,hashes,load,save
from .collect import checked
from .model import Baseline,Transport,Detail,Direct,Calibration,features,norm,predict
from .learn import DETAILS


def frozen(model,weights):
    model.load_state_dict(weights,strict=True)
    return model.eval().requires_grad_(False)


class Policy(nn.Module):
    def __init__(self,state,transport,teacher=None):
        super().__init__()
        self.state=state
        require((teacher is not None)==state["hybrid"],"Mixed encoder path")
        self.legacy=teacher is not None
        self.base=teacher.head if self.legacy else frozen(Baseline(),state["base"])
        self.transport=None if self.legacy else frozen(Transport(),transport)
        heads=state["heads"]
        self.old=frozen(OldState(),heads["old"])
        self.wide=frozen(OldState(True),heads["wide"])
        self.details=nn.ModuleDict({k:frozen(Detail(width,mode),heads[k]) for k,(mode,width) in DETAILS.items()})
        self.direct=nn.ModuleDict({k:frozen(Direct(),heads[k]) for k in ("direct","direct_aux")})
        self.feedback=nn.ModuleDict({k:frozen(nn.ModuleDict({"net":Direct(),"cal":Calibration()}),v)
                                     for k,v in state.get("feedback",{}).items()})
        self.eval().requires_grad_(False)
        if not self.legacy:
            require(not any("coordconv" in type(m).__name__.lower() for m in self.modules()),"CoordConv dependency")

    def inputs(self,b):
        st=self.state
        x=features(b,st["js"])
        cell=b["cell"]
        c=predict(st["maps"]["baseline"],x,cell)
        sc=st["scales"]
        if self.legacy:
            v=self.base.fixture(b["nest"])
            q=self.base.scorer(c,v).flatten()
            t=b["legacy_t"]
        else:
            v=self.base.nest(norm(b["tokens"],sc["tokens"]))
            q=self.base.logits(c,v)
            t=self.transport(x,cell).sigmoid().prod(1)
        cn,vn=norm(c,sc["c"]),norm(v,sc["v"])
        return dict(x=x,cell=cell,vn=vn,cn=cn,t=t,baseline=q,old=q+self.old(cn,vn))

    def forward(self,b):
        h=self.inputs(b)
        x,cell,v,t=h["x"],h["cell"],h["vn"],h["t"]
        logits=dict(baseline=h["baseline"],old=h["old"],wide=h["old"]+self.wide(h["cn"],v))
        for name,m in self.details.items():
            r=predict(self.state["maps"][name],x,cell)
            logits[name]=h["old"]+m.term(r,v)
        for name,m in self.direct.items():
            logits[name]=m(x,cell,v)[:,0]
        for name,m in self.feedback.items():
            logits[name]=m["net"](x,cell,v)[:,0]+(h["old"] if name=="no_archive" else 0)
        # Each fitted calibration is strictly increasing. Keep raw ranking scores for parity.
        return {name:(t*z.sigmoid()).view(-1,3) for name,z in logits.items()}


def allowed(b,hybrid,seed):
    packet={k:b[k] for k in ("ws","wr","joints","tokens","cell")}
    if hybrid:
        packet.update(nest=b["nest"],legacy_t=b["transport"][seed])
    return packet


@torch.no_grad()
def encode(views,q,net,panel):
    obs=start(*views,q)
    grid=enc.extract(net,torch.stack((obs.ws_pickup,obs.wr_start,obs.nest_crop)))[0]
    ws,wr=F.avg_pool2d(grid[:2],4).flatten(1)
    station=3 if float(obs.carry_goal[1])>0 else 0
    prior={s:_score_seed(e,obs) for s,e in panel.items()}
    return dict(ws=ws,wr=wr,joints=torch.cat((obs.q_start,obs.tip_start)),
                tokens=regions(grid[2:])[0],nest=obs.nest_crop,station=station,prior=prior)


def bank(records):
    b={k:torch.stack([r[k] for r in records]).repeat_interleave(3,0)
       for k in ("ws","wr","joints","tokens","nest")}
    b["cell"]=torch.tensor([r["station"]+k for r in records for k in range(3)])
    b["transport"]={s:torch.tensor([r["prior"][s]["incumbent"]["transport"] for r in records]).flatten()
                    for s in range(3)}
    return b


def policies(tracks,panel):
    out={}
    for track in tracks:
        path=OUT/track
        verify(path,read(path/"seal.json"))
        verify(ROOT,read(path/"lock.json")["sources"])
        for s in range(3):
            folder=path/f"seed-{s}"
            t=load(folder/"transport.pt")
            for arm in ("dino","hybrid"):
                state=load(folder/arm/"export.pt")
                out[track,arm,s]=Policy(state,t,panel[s].teacher if arm=="hybrid" else None)
    return out


@torch.no_grad()
def score(net,panel,models,packets):
    rows=[]
    for views,q in packets:
        with no_files():
            rows.append(encode(views,q,net,panel))
    b=bank(rows)
    result=[{} for _ in rows]
    for i,r in enumerate(rows):
        for seed,prior in r["prior"].items():
            result[i][f"v3/{seed}"]=prior["incumbent"]["weighted"]
    with no_files():
        for (track,arm,s),policy in models.items():
            for name,scores in policy(allowed(b,arm=="hybrid",s)).items():
                require(torch.isfinite(scores).all() and scores.shape==(len(rows),3),"Invalid scores")
                for r,row in zip(result,scores.tolist(),strict=True):
                    r[f"{track}/{arm}/{name}/{s}"]=row
    return result,b


def sensor(path):
    verify(path,read(path/"receipt.json"))
    views=[camera(path/f"start-{v}.png") for v in ("workspace","wrist")]
    with np.load(path/"encoders.npz",allow_pickle=False) as a:
        return views,a["q_start"].copy()


def issue(stage):
    enc.configure("cuda")
    m=checked(stage)
    root=OUT/stage
    tracks=("A",) if stage=="train" else ("A","B")
    panel=load_panel()
    models=policies(tracks,panel)
    net=enc.vit()
    initial=named_hashes(net)
    enc.extract(net,torch.zeros(3,3,128,128))
    ids=[j["scene_id"] for j in m["scenes"]]
    require(not (root/"audit/attempts").exists(),"Decision already used")
    def run(keys):
        records,b=score(net,panel,models,[sensor(root/"starts"/sid) for sid in keys])
        return dict(zip(keys,records,strict=True)),b
    decisions,b=run(ids)
    # Fresh reads in reverse order without metadata entering any model.
    check,_=run(ids[::-1])
    for sid in ids:
        for key,scores in decisions[sid].items():
            v=check[sid][key]
            require(int(np.argmax(scores))==int(np.argmax(v)) and np.allclose(scores,v,atol=2e-6,rtol=0),
                    "Reversed read differs")
    require(initial==named_hashes(net),"DINO drift")
    for e in panel.values():
        e.assert_frozen()
    save(root/"inputs.pt",b)
    write(root/"decisions.json",dict(commands_mm=list(COMMANDS),scenes=decisions))
    write(root/"decisions-issued.json",dict(issued_ns=time.time_ns(),count=len(ids)))
    files=[OUT/t/"seal.json" for t in tracks]+[HERE/"infer.py",root/"inputs.pt"]
    write(root/"lock.json",dict(files=hashes(files),encoder=enc.SHA,tracks=tracks))
    members=[root/k for k in ("decisions.json","decisions-issued.json","precommit.sha256.json","lock.json")]
    members+=[root/"starts"/s/"receipt.json" for s in ids]
    members+=[root/"audit/capture-geometry"/(s+".json") for s in ids]
    write(root/"decisions.sha256.json",hashes(members,root))
    write(root/"readback.json",dict(seal=digest(root/"decisions.sha256.json"),exact=check==decisions,
         winner_parity=True,verified_ns=time.time_ns(),sensors=["workspace","wrist","q_start"]))
    print(stage,len(ids),"predictions locked",check==decisions,flush=True)


if __name__=="__main__":
    issue(sys.argv[1])
