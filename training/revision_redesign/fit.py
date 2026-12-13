"""Versioned locks for offline and interaction training. Never load simulator grades."""
import sys,time
import torch
from torch.nn import functional as F
from training.revision_study.registry import load_teacher
from training.revision_study.fit import configure
from .common import OUT,ROOT,HERE,CONTRACT,PLAN,PRIOR,hashes,read,write,save,load,verify,require,digest
from .model import Transport
from .learn import optimize,fit_fold,summarize,screen,operators


def lock(track):
    path=OUT/track
    files=[HERE/k for k in ("common.py","model.py","learn.py","fit.py","prepare.py")]
    files+=[OUT/"cache.json",CONTRACT,PLAN,PRIOR/"shadow/fit.json"]
    if track=="B":
        files+=[OUT/"A/seal.json",OUT/"train/review.json",OUT/"train/inputs.pt",
                OUT/"train/decisions.sha256.json",HERE/"feedback.py",HERE/"infer.py"]
    verify(ROOT,read(OUT/"cache.json")["files"])
    write(path/"lock.json",dict(sources=hashes(files),seeds=[0,1,2],steps=120,
          track=track,lr=.001,decay=.0001,clip=5,archive_weight=.25,preference_weight=.25))
    print("Lock",track,digest(path/"lock.json"),flush=True)


def run(track,seed):
    configure("cpu")
    root=OUT/track
    start=time.monotonic()
    verify(ROOT,read(root/"lock.json")["sources"])
    verify(ROOT,read(OUT/"cache.json")["files"])
    pack=load(OUT/"cache.pt")
    a=pack["archive"]
    ops=operators(a)
    path=root/f"seed-{seed}"
    torch.manual_seed(480400+seed)
    net=Transport()
    transport=optimize(net,lambda:F.binary_cross_entropy_with_logits(
        net(ops["x"][:144],a["cell"][:144]),a["flags"][:144]))
    transport["dev_mse"]=float(F.mse_loss(net(ops["x"][144:],a["cell"][144:]).sigmoid(),a["flags"][144:]))
    save(path/"transport.pt",net.state_dict())
    write(path/"transport.json",transport)
    teacher=load_teacher(seed)
    summary={}
    for arm in ("hybrid","dino"):
        legacy=arm=="hybrid"
        stream=None
        if track=="B":
            from .feedback import builder
            stream=builder(seed,ops,teacher,legacy,net)
        records=[]
        for fold in ((0,1,2,3,-1) if track=="A" else (-1,)):
            state,record=fit_fold(seed,pack,ops,fold,pack["hybrid"][seed] if legacy else None,
                                  teacher if legacy else None,stream)
            teacher.assert_frozen()
            write(path/arm/f"{fold}.json",record)
            if fold==-1:
                save(path/arm/"export.pt",state)
            records.append(record)
            print(track,seed,arm,fold,round(time.monotonic()-start,1),flush=True)
        summary[arm]=summarize(records,pack["placement"])
    verify(ROOT,read(root/"lock.json")["sources"])
    write(path/"results.json",dict(elapsed=time.monotonic()-start,teacher=teacher.digest,metrics=summary))


def close(track):
    root=OUT/track
    verify(ROOT,read(root/"lock.json")["sources"])
    seeds=[read(root/f"seed-{s}/results.json")["metrics"] for s in range(3)]
    if track=="A":
        write(root/"screen.json",{k:screen([r[k] for r in seeds]) for k in seeds[0]})
    write(root/"seal.json",hashes([p for p in root.rglob("*") if p.is_file()],root))
    print("Fit sealed",digest(root/"seal.json"))


if __name__=="__main__":
    track,mode=sys.argv[1:]
    require(track in ("A","B"),"Unknown track")
    if mode=="lock":
        lock(track)
    elif mode=="close":
        close(track)
    else:
        run(track,int(mode))
