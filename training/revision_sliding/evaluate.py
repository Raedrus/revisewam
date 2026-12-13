"""Lock arrival readouts before joining terminal grades. Never used to issue grasps."""
import torch
from training.fixture_b_zeroshot.common import seal
from training.revision_placement.fit import (OUT as STRAIGHT, load_panel, verify_fit, inventory,
                                             image, frozen, tensors, evaluate, _arrival, configure)
from training.revision_placement.collect import PARENT
from .study import Sliding, BASE, ROOT, read, write, verify, require, COMMANDS
from .sensors import load


def sensor_rows():
    rows=[]
    for source,folder,jobs in (
            ("sliding",BASE/"development",Sliding("development").plan()["scenes"]),
            ("guide",PARENT,[j for j in read(PARENT/"manifest.json")["scenes"] if j["layout"] in ("IO","OI")])):
        for j in jobs:
            start=folder/"starts"/j["scene_id"]
            verify(start,read(start/"receipt.json"))
            nest=load(start).nest_crop
            for h in COMMANDS:
                tid=j["branches"][str(h)]
                trial=folder/"trials"/tid
                rows.append((source,tid,trial,nest))
    inv=inventory()
    for tid in verify_fit()["development"]:
        t=inv.nests[tid]
        require(t.split=="development","Historical split")
        rows.append(("historical",tid,t.folder,image(t.folder/"prepickup-nest-crop.png")))
    require(len(rows)==len({r[1] for r in rows})==132,"Unexpected scoring cohort")
    hands=[_arrival(r[2]) for r in rows]
    obs=(torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]),
         torch.stack([r[3] for r in rows]))
    return rows,obs


@torch.no_grad()
def score():
    configure("cpu")
    for folder in (BASE,STRAIGHT):
        verify(folder,read(folder/"fit.json"))
        verify(ROOT,read(folder/"fit-plan.json")["sources"])
    rows,(w,f,n)=sensor_rows()
    pred={}
    for s,e in load_panel().items():
        c,v,q=frozen(e.teacher,w,f,n)
        logits={}
        for prefix,folder in (("",BASE),("straight_",STRAIGHT)):
            ck=torch.load(folder/f"models/seed-{s}-full.pt",map_location="cpu",weights_only=True)
            require(ck["teacher"]==e.teacher.digest and ck["seed"]==s,"Teacher drift")
            x,_=tensors(c,v,w,f,stats=ck["states"]["norm"])
            out=evaluate(ck["states"],x,q)
            require(torch.equal(out["removed"],out["scorer"]),"Removal mismatch")
            logits.update({prefix+k:z for k,z in out.items() if not prefix or k!="v3"})
        require(all(torch.isfinite(z).all() for z in logits.values()),"Nonfinite outputs")
        pred[str(s)]={tid:dict(source=source,code=c[i].tolist(),logits={k:float(z[i]) for k,z in logits.items()})
                      for i,(source,tid,*_) in enumerate(rows)}
        e.assert_frozen()
    paths=[p.relative_to(ROOT) for _,_,d,_ in rows for p in (d/"arrival-wrist.png",d/"encoders.npz")]
    data=dict(inputs=seal(ROOT,paths+[p.relative_to(ROOT) for p in (BASE/"fit.json",STRAIGHT/"fit.json")]),
              predictions=pred)
    if (BASE/"scores.json").exists():
        verify(BASE,read(BASE/"scores-lock.json"))
        require(data==read(BASE/"scores.json"),"Readout drift")
        print("Exact numerical replay")
    else:
        require(not (BASE/"development/results").exists(),"Outcomes already joined")
        write(BASE/"scores.json",data)
        write(BASE/"scores-lock.json",seal(BASE,["scores.json","development/decisions.sha256.json","fit.json"]))
        print("Arrival records locked",len(rows))


if __name__=="__main__":
    score()
