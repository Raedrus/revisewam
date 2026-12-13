"""Original comparison with sliding arrivals, grouped by whole resets."""
import io
import torch
from training.fixture_b_zeroshot.common import seal
from training.revision_study.receipts import publish
from training.revision_placement.fit import (verify_fit,inventory,reviewed,read_hand,image,_arrival,
                                             configure,load_panel,frozen,train)
from .study import Sliding, BASE, ROOT, HERE, read, write, verify, require, COMMANDS
from .review import labels
from .sensors import load


def eligible(jobs,visual,arrived):
    result=[]
    for j in sorted(jobs,key=lambda row:row["reset"]):
        ids=[j["branches"][str(h)] for h in COMMANDS]
        if all(arrived[i] and visual[i] is not None for i in ids):
            result.append((j,ids))
    require(len(result)>=10 and sum(visual[a]==1 and visual[b]==0 for _,(a,b,_) in result)>=4,
            "Insufficient complete or solvable training sessions")
    return result


def inputs():
    study=Sliding("train")
    plan=study.plan()
    sha,_=study.choices(plan)
    visual=labels()
    arrived={}
    for j in plan["scenes"]:
        for tid in j["branches"].values():
            receipt=read(study.out/"audit/attempts"/tid/"receipt.json")
            require(receipt["decision_seal_sha256"]==sha,"Unpaired arrival")
            paths=receipt["files_sha256"]
            for name in ("arrival-wrist.png","encoders.npz"):
                key=f"trials/{tid}/{name}"
                verify(study.out,{key:paths[key]})
            # The controller entered PLACE iff carry succeeded. No grade or pose is used.
            trace=read(study.out/"audit/instrumentation"/tid/"trace.json")
            require(trace["decision_hash"]==sha and trace["trial_id"]==tid,"Trace mismatch")
            arrived[tid]=trace["place"] is not None
    pool=eligible(plan["scenes"],visual,arrived)
    meta=verify_fit()
    inv=inventory()
    old=[inv.nests[i] for i in meta["train"]]
    require(len(old)==224 and all(t.split=="train" for t in old),"Old placement split")
    y,keys,_=reviewed(old)
    hands=[read_hand(r.folder) for r in old]
    nests=[image(r.folder/"prepickup-nest-crop.png") for r in old]
    new=[]
    for j,ids in pool:
        obs=load(study.start(j))
        for cmd,tid in zip(COMMANDS,ids,strict=True):
            hands.append(_arrival(study.out/"trials"/tid))
            nests.append(obs.nest_crop)
            keys.append((j["session_id"],j["scene_id"],cmd))
            # Reuse the two-group fold implementation, combining two consecutive sessions per group.
            new.append((dict(reset=j["reset"]//2),cmd,tid,visual[tid]))
    y=torch.cat((y,torch.tensor([r[3] for r in new],dtype=y.dtype)))
    return (torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]),
            torch.stack(nests),y,keys,new)


def run():
    configure("cpu")
    require(not (BASE/"train/results").exists(),"Fit before joining train physical outcomes")
    w,f,n,y,keys,new=inputs()
    paths=[HERE/s for s in ("fit.py","review.py","sensors.py","study.py","evaluate.py")]
    paths+=[ROOT/"training/revision_placement/fit.py",ROOT/"training/revision_discovery/models.py",
            ROOT/"training/revision_discovery/fit.py",ROOT/"plans/revision-sliding.md"]
    write(BASE/"fit-plan.json",dict(sources=seal(ROOT,[p.relative_to(ROOT) for p in paths]),
          ids=[t[2] for t in new],labels=labels(),sessions=[a for a,_,_ in keys[224:]]))
    for s,e in load_panel().items():
        c,v,q=frozen(e.teacher,w,f,n)
        for fold in (0,1,2,None):
            states,log=train(s,c,v,q,w,f,y,keys,new,fold)
            name=f"seed-{s}-"+("full" if fold is None else f"fold-{fold}")
            buf=io.BytesIO()
            torch.save(dict(teacher=e.teacher.digest,seed=s,states=states),buf)
            publish(BASE/f"models/{name}.pt",buf.getvalue())
            write(BASE/f"models/{name}.json",log)
            print(name,len(log["fit"]),len(log["held"]),flush=True)
        e.assert_frozen()
    write(BASE/"fit.json",seal(BASE,["fit-plan.json","visual.json","train/decisions.sha256.json",
          *sorted(p.relative_to(BASE) for p in (BASE/"models").iterdir())]))


if __name__=="__main__":
    run()
