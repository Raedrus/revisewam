"""Read only the approved visual practice and rack-free pickup archives."""
from collections import Counter
import torch
from torch.nn import functional as F
from training.revision_blueprint import discovery, archive
from training.revision_forecast.fit import parents, load_panel, enc
from training.revision_internals.fit import ordered, named_hashes
from training.revision_stage2.predict import PILOT
from .common import OUT,PRIOR,HERE,ROOT,PLAN,read,require,save,write,hashes,verify


def main():
    enc.configure("cuda")
    parents()
    verify(PRIOR/"shadow",read(PRIOR/"shadow/fit.json"))
    verify(ROOT,read(PRIOR/"shadow/protocol.json")["sources"])
    inv=discovery.data.inventory()
    net=enc.vit()
    initial=named_hashes(net)
    require(initial==read(enc.OUT/"features.json")["weights"][0],"Backbone mismatch")
    b=discovery.placement(net,inv)
    a=archive.packets(inv,net)
    rows=ordered(inv,"train")+ordered(inv,"development")
    sessions=[r.session for r in rows]
    train=sorted(set(sessions[:144]))
    folds=torch.tensor([train.index(s)//2 if s in train else -1 for s in sessions])
    flags=torch.tensor([[float(read(t.folder/"record.json")[k]) for k in
                  ("lifted_encoder","arrived_encoder")] for t in rows])
    require((flags[:,1]<=flags[:,0]).all() and len(train)==8,"Invalid flags or split")
    ws,wr,q,tip,_,_=tuple(torch.cat(v) for v in zip(a["train"].x,a["dev"].x))
    grid=lambda x:F.avg_pool2d(x,4).flatten(1)
    pickup=dict(ws=grid(a["dino"]),wr=grid(enc.extract(net,wr)[0]),
                rgb=torch.cat([F.avg_pool2d(x,8).flatten(1) for x in (ws,wr)],1),
                joints=torch.cat([q,tip],1),hand=a["patches"],f=a["fingers"],flags=flags,
                cell=a["group"],folds=folds)
    require(torch.equal(folds.bincount() if folds.min()>=0 else folds[:144].bincount(),torch.full((4,),36)),"Unbalanced archive")
    pack={k:b[k] for k in ("hand","bright","f","tokens","folds","y")}
    pairs=torch.tensor(discovery.data.grouped_pairs(b["keys"][:260],b["y"][:260]),dtype=torch.long)
    pack.update(pairs=pairs,sessions=torch.tensor([sorted(set(b["sessions"])).index(s) for s in b["sessions"]]))
    meta=read(PRIOR/"shadow/protocol.json")
    require(meta["placement"]==b["ids"] and meta["archive"]==a["ids"],"Changed membership")
    panel=load_panel()
    teacher={}
    for seed,entry in panel.items():
        with torch.no_grad():
            raw=discovery.prepare(b,entry.teacher)
            old=entry.teacher.reader(torch.cat([a["train"].wrist,a["dev"].wrist]),a["fingers"])
            teacher[seed]=dict(c=raw["c"],v=raw["v"],q=raw["q"],archive=old)
        entry.assert_frozen()
    # Use previously supported training-only pickup/nest crosses, no fictional physical outcomes.
    cross=read(PILOT/"seed-0/train.json")["rows"]
    paired=sorted({(a["ids"].index(r["pickup_id"]),b["ids"].index(r["nest_id"])) for r in cross})
    require(all(i<144 and j<224 for i,j in paired),"Nontraining cross")
    require(named_hashes(net)==initial,"Encoder drift")
    save(OUT/"cache.pt",dict(placement=pack,archive=pickup,hybrid=teacher,cross=torch.tensor(paired)))
    write(OUT/"cache.json",dict(files=hashes([OUT/"cache.pt",HERE/"prepare.py",HERE/"common.py",PLAN,
              PRIOR/"shadow/fit.json",PRIOR/"shadow/protocol.json",PILOT/"seed-0/train.json"]),
              dino=enc.SHA,training_flags=flags[:144].sum(0).tolist(),pickup_ids=a["ids"],
              pickup_sessions=sessions,placement_ids=b["ids"],placement_sessions=b["sessions"],
              pairs=len(pairs),supported_crosses=len(paired)))
    print("Cache verified",flags[:144].sum(0),len(paired),Counter(sessions),flush=True)


if __name__=="__main__":
    main()
