"""Post-hoc camera comparison with the same frozen target, splits, capacity and optimizer."""
import torch
import numpy as np
from torch.nn import functional as F
from training.revision_study.registry import SEEDS,load_teacher
from training.revision_study.fit import configure
from training.revision_study.receipts import write
from training.fixture_b_zeroshot.common import seal
from .data import (OUT, ROOT, CODE, PILOT, read, read_hand, inventory, table, digest, require, image)
from .views import CROPS
from .forecast import starts, mlp, normalize, record, pack

CASES=("no_rgb","workspace","wrist","both","zoom_workspace","zoom_wrist","zoom_both","sham")


def inputs(case,views,other,order):
    require(case in CASES,"Unknown arm")
    w,r,zw,zr=views
    if case.startswith("zoom"):
        w,r=zw,zr
    if case in ("wrist","zoom_wrist","no_rgb"):
        w=torch.zeros_like(w)
    if case in ("workspace","zoom_workspace","no_rgb"):
        r=torch.zeros_like(r)
    if case=="sham":
        w,r=w[order],r[order]
    return torch.cat((w,r,other),dim=1)


def run():
    configure("cpu")
    data=inventory()
    rows=sorted(data.pickups.values(),key=lambda r:(r.split!="train",r.trial_id))
    train=[r.trial_id for r in rows if r.split=="train"]
    dev=[r.trial_id for r in rows if r.split=="development"]
    require(len(train)==144 and len(dev)==36,"Split changed")
    out=OUT/"camera"
    write(out/"protocol.json",dict(cases=list(CASES),train=train,dev=dev,source=digest(CODE/"pickup_views.py"),
          goal="frozen four-coordinate arrival code",pixels="16x16 average of each 128 input",
          steps=120,diagnostic_only=True))
    ws,wr,q,tip,u,g=starts(rows)
    zws=torch.stack([image(t.folder/"start-workspace.png",CROPS["workspace_zoom"]) for t in rows])
    zwr=torch.stack([image(t.folder/"start-wrist.png",CROPS["start_wrist_zoom"]) for t in rows])
    views=[F.avg_pool2d(v,8).flatten(1) for v in (ws,wr,zws,zwr)]
    extra=torch.cat((u,g,q,tip),1)
    h=[read_hand(r.folder) for r in rows]
    wrist=torch.stack([k.wrist for k in h])
    fingers=torch.stack([k.fingers for k in h])
    n=len(train)
    ledger=[]
    for s in SEEDS:
        t=load_teacher(s)
        with torch.no_grad():
            y=torch.cat([t.reader(w,f) for w,f in zip(wrist.split(32),fingers.split(32),strict=True)])
        checkpoints={}
        order=list(range(len(rows)))
        rng=np.random.default_rng(961+s)
        for split in ("train","development"):
            for side in ("left","right"):
                for cmd in (-12,12,32):
                    idx=[i for i,k in enumerate(rows) if (k.split,k.side,k.command)==(split,side,cmd)]
                    rng.shuffle(idx)
                    for i,j in zip(idx,idx[1:]+idx[:1],strict=True):
                        order[i]=j
        require(all(i!=j and rows[i].split==rows[j].split for i,j in enumerate(order)),"Invalid sham")
        logs={}
        for case in CASES:
            x=inputs(case,views,extra,order)
            x,mu,std=normalize(x,slice(n),.03)
            torch.manual_seed(100+s)
            net=mlp(x.shape[1],4)
            logs[case]=record(net,lambda:F.mse_loss(net(x[:n]),y[:n]))
            pred=net(x[n:])
            err=(y[n:]-pred).square().mean(1)
            require(torch.isfinite(err).all().item(),"Bad camera predictions")
            for i,r in enumerate(rows[n:]):
                ledger.append(dict(trial=r.trial_id,session=r.session,command=r.command,seed=s,view=case,mse=float(err[i])))
            checkpoints[case]=dict(model=net.state_dict(),mu=mu,std=std,development=pred)
        pack(out/f"seed-{s}.pt",dict(teacher=t.digest,order=order,arms=checkpoints))
        write(out/f"seed-{s}.json",logs)
        t.assert_frozen()
    table("pickup-views.csv",ledger)
    write(OUT/"camera.json",seal(OUT,[p.relative_to(OUT) for p in sorted(out.iterdir())]))
    for name in CASES:
        print(name,[round(float(np.mean([v["mse"] for v in ledger if v["seed"]==s and v["view"]==name])),5) for s in SEEDS])


if __name__=="__main__":
    run()
