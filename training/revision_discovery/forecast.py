"""Freeze a single TRAIN refit per arm, relabel the pickup archive and forecast it."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.revision_study.contracts import command,check
from training.revision_study.fit import configure
from training.revision_study.registry import SEEDS,load_teacher
from training.revision_study.receipts import write
from training.fixture_b_zeroshot.common import seal
from training.world_model.dataset import PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC
from .data import (ROOT, CODE, OUT, PILOT, read_hand, image, inventory, read, verify,
                   digest, require)
from .models import Interaction, CANDIDATES, normalize, thumb
from .fit import pack, record


def verify_fit():
    verify(OUT,read(OUT/"fit.json"))
    verify(OUT,read(OUT/"plan.sha256.json"))
    protocol=read(OUT/"protocol.json")
    verify(ROOT,protocol["sources"]|protocol["labels"])
    return protocol


def load_refit(t):
    state=torch.load(OUT/f"seed-{t.seed}/refit/models.pt",map_location="cpu",weights_only=True)
    require(state["teacher"]==t.digest and state["seed"]==t.seed,"Unpaired teacher")
    return state["states"]


def starts(rows):
    """No arrival, nest, action outcomes or poses are accessible through this interface."""
    ws,wr,q,tip,cmd,goal=[],[],[],[],[],[]
    for r in rows:
        ws.append(image(r.folder/"start-workspace.png",PICKUP_WS_CROP_FRAC))
        wr.append(image(r.folder/"start-wrist.png",WRIST_START_CROP_FRAC))
        with np.load(r.folder/"encoders.npz",allow_pickle=False) as enc:
            q.append(torch.from_numpy(enc["q_start"]))
            tip.append(torch.from_numpy(enc["tip_start"]))
        cmd.append(command(r.command))
        goal.append(torch.tensor(r.goal))
    xs=tuple(torch.stack(x) for x in (ws,wr,q,tip,cmd,goal))
    for i,(x,shape) in enumerate(zip(xs,((3,128,128),(3,128,128),(9,),(3,),(1,),(3,)),strict=True)):
        check(x,(len(rows),*shape),unit=i<2)
    return xs


@torch.no_grad()
def features(t,x):
    ws,wr,q,tip,u,goal=x
    z=torch.cat([t.base.encode_start(*batch) for batch in zip(*(v.split(32) for v in x[:4]),strict=True)])
    base=t.base.rollout(z,u,goal)
    # Alternate views are assessed outside this path. Only public starts enter predictions.
    low=torch.cat([F.avg_pool2d(im,16).flatten(1) for im in (ws,wr)],1)
    sensor=torch.cat((low,q,tip,u,goal),1)
    return torch.cat((sensor,z,base["z_lift"]),1),sensor


def readout(states,arm,wrist,fingers):
    model=Interaction(arm)
    model.load_state_dict(states[arm])
    model.eval().requires_grad_(False)
    n=states["norm"]
    p=((thumb(wrist)-n["pm"])/n["ps"]).clamp(-6,6)
    f=((fingers-n["fm"])/n["fs"]).clamp(-6,6)
    return model,model.measure(p,f)


def mlp(n,k):
    return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,k))


def compare(features,sensor,targets,rows,n,seed):
    require(all(r.split=="train" for r in rows[:n]) and all(r.split=="development" for r in rows[n:]),
            "Forecast partition drift")
    y,mu,scale=normalize(targets,slice(0,n),1e-6)
    # No clipping of held-out targets when measuring transfer.
    y=(targets-mu)/scale
    x,xm,xs=normalize(features,slice(0,n),.01)
    simple,_,_=normalize(sensor,slice(0,n),.01)
    cat=[(r.command,r.goal) for r in rows]
    lookup=torch.stack([y[[j for j in range(n) if cat[j]==c]].mean(0) for c in cat])
    require(torch.isfinite(lookup).all(),"Unseen command or goal")
    # Fixed ridge control with standardized public sensor features.
    a=simple[:n].double()
    ridge=(simple.double()@a.T@torch.linalg.solve(a@a.T+torch.eye(n,dtype=a.dtype),y[:n].double())).float()
    torch.manual_seed(seed+831)
    net=mlp(x.shape[1],y.shape[1])
    log=record(net,lambda:F.mse_loss(net(x[:n]),y[:n]))
    pred={"mean":torch.zeros_like(y),"command_goal":lookup,"sensor":ridge,"forecast":net(x)}
    mse={}
    for k,p in pred.items():
        diff=(y[n:]-p[n:]).square().mean(1)
        require(torch.isfinite(diff).all(),"Nonfinite prediction")
        mse[k]=float(diff.mean())
    within={str(c):{k:float((y[n:][mask]-p[n:][mask]).square().mean()) for k,p in pred.items()}
            for c in (-12,12,32) for mask in [[r.command==c for r in rows[n:]]]}
    return dict(mse=mse,within=within,scale=scale.tolist()),dict(model=net.state_dict(),xm=xm,xs=xs,mu=mu,scale=scale),log,pred["forecast"]*scale+mu


@torch.no_grad()
def effects(t,m,states,nests,actual,pred):
    """Score change on one supported archived nest per pickup, never a fabricated outcome."""
    v=t.head.fixture(nests)
    norm=states["norm"]
    v=((v-norm["vm"])/norm["vs"]).clamp(-6,6)
    a,b=m.term(actual,v),m.term(pred,v)
    return dict(term_mse=float((a-b).square().mean()),removed_mse=float(a.square().mean()),pairs=len(v))


def run():
    configure("cpu")
    protocol=verify_fit()
    data=inventory()
    require(data.summary()["digest"]==protocol["inventory"],"Archive changed")
    rows=sorted(data.pickups.values(),key=lambda r:(r.split!="train",r.trial_id))
    n=144
    require(len(rows)==180,"Unexpected membership")
    support=read(PILOT/"support.json")
    ids=[i for i in range(n,len(rows)) if support["pickups"][rows[i].trial_id]["eligible"]]
    require(len(ids)==27,"Development support changed")
    chosen=[data.nests[support["pickups"][rows[i].trial_id]["reference_id"]] for i in ids]
    require(all(r.split=="train" and r.stratum==rows[i].stratum for r,i in zip(chosen,ids,strict=True)),
            "Unqualified nest pairing")
    path=OUT/"transfer"
    write(path/"protocol.json",dict(fit=digest(OUT/"fit.json"),source=digest(CODE/"forecast.py"),
          train=[r.trial_id for r in rows[:n]],development=[r.trial_id for r in rows[n:]],
          effects=[(rows[i].trial_id,r.trial_id) for i,r in zip(ids,chosen,strict=True)]))
    x=starts(rows)
    hands=[read_hand(r.folder) for r in rows]
    wrist=torch.stack([h.wrist for h in hands])
    fingers=torch.stack([h.fingers for h in hands])
    nests=torch.stack([image(r.folder/"prepickup-nest-crop.png") for r in chosen])
    for s in SEEDS:
        t=load_teacher(s)
        states=load_refit(t)
        f,baseline=features(t,x)
        results,models,logs={},{},{}
        for arm in CANDIDATES:
            model,target=readout(states,arm,wrist,fingers)
            stats,weights,log,forecast=compare(f,baseline,target,rows,n,s)
            stats["effect"]=effects(t,model,states,nests,target[ids],forecast[ids])
            results[arm]=stats
            logs[arm]=log
            models[arm]=dict(weights=weights,targets=target,forecast=forecast)
        t.assert_frozen()
        pack(path/f"seed-{s}.pt",dict(teacher=t.digest,seed=s,arms=models))
        write(path/f"seed-{s}.json",dict(results=results,logs=logs))
        print("Transferred",s,flush=True)
    write(OUT/"transfer.json",seal(OUT,sorted(p.relative_to(OUT) for p in path.iterdir())))


if __name__=="__main__":
    run()
