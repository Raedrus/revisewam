"""Evaluate prediction of the original reader on disjoint rack-free pickup sessions."""
import csv
import io
from collections import Counter
import torch
from torch.nn import functional as F
from training.revision_discovery.data import checked_save
from training.revision_internals.trace import archive,replay
from training.revision_internals.evaluate import decode as baseline
from .fit import inventory,ordered,enc,METHODS
from .predict import decode,models
from .study import OUT,REPORT,COMMANDS,read,require


def save(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/(name+".csv"),buf.getvalue().encode())


def support():
    stats=[]
    for s in range(3):
        pairs=read(OUT/f"seed-{s}.json")["support"]
        for setting in ("near","IO","OI"):
            for cmd in COMMANDS:
                rows=[r for r in pairs if r["setting"]==setting and r["command"]==cmd]
                require(len(rows)==24,"Missing cell")
                stats.append(dict(seed=s,setting=setting,command=cmd,total=len(rows),
                                  included=sum(r["included"] for r in rows),radius=rows[0]["radius"]))
    save("support",stats)


def errors(c,y):
    d=(c-y).double()
    triplets=d.reshape(-1,3,4)
    return dict(mse=float(d.square().mean()),within=float((d-d.mean(0)).square().mean()),
                close_free=float((triplets[:,0]-triplets[:,2]).square().mean()))


@torch.no_grad()
def run():
    bundle=models()
    data=inventory()
    train,dev=[archive(data,p) for p in ("train","development")]
    split=read(OUT/"fit-plan.json")
    rows=ordered(data,"development")
    require(split["ids"]==train.ids and not set(dev.ids)&set(train.ids) and
            not set(split["sessions"])&{r.session for r in rows},"Archive overlap")
    net=enc.vit()
    source=torch.load(enc.OUT/"train.pt",map_location="cpu",weights_only=True)
    require(torch.equal(source["dino"],enc.extract(net,train.x[0])[0]),"Archive cache drift")
    x={"dino":enc.extract(net,dev.x[0])[0],"rgb":F.avg_pool2d(dev.x[0],8)}
    ix=[3*int(side=="right")+COMMANDS.index(h) for h,side in dev.keys]
    require(Counter(ix)=={i:6 for i in range(6)},"Wrong development membership")
    result=[]
    percell=[]
    for seed,(e,head,maps) in bundle.items():
        z=replay(e,dev)
        y=z["target"]
        predictions=decode(maps,x,ix)|{"original":z["forecast"]}
        target=e.teacher.reader(train.wrist,train.fingers)
        for name in ("dino","rgb"):
            old=baseline(train.keys,dev.keys,source[name].flatten(1),target,x[name].flatten(1))
            torch.testing.assert_close(predictions[name],old,atol=2e-6,rtol=0)
        for arm,c in predictions.items():
            groups=[]
            for cell in range(6):
                indexes=[i for i,t in enumerate(ix) if t==cell]
                score=errors(c[indexes],y[indexes])
                percell.append(dict(seed=seed,arm=arm,command=COMMANDS[cell%3],
                                    station=("left","right")[cell//3],**score))
                groups.append(score)
            result.append(dict(seed=seed,arm=arm,**{k:sum(r[k] for r in groups)/6 for k in groups[0]}))
        head.check()
        e.assert_frozen()
    save("archive",result)
    save("archive-cells",percell)
    support()


if __name__=="__main__":
    run()
