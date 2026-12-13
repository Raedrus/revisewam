"""Score observed arrivals before the development terminal evidence is joined."""
import sys
import torch
from .collect import OUT,ROOT,require,read,verify,write,seal,digest,load,PARENT,HOLDS,CODE
from .fit import evaluate,tensors,load_panel,frozen,configure,image,_arrival
from training.revision_discovery.data import inventory,read_hand
from training.revision_discovery.forecast import verify_fit
from training.revision_study.contracts import COMMANDS


def inputs():
    _,jobs = load("development")
    rows = []
    for j in jobs:
        for h in HOLDS:
            tid = j["branches"][str(h)]
            rows.append(("development",tid,OUT/"development/trials"/tid,
                         OUT/"development/starts"/j["scene_id"]/"prepickup-nest-crop.png"))
    for j in read(PARENT/"manifest.json")["scenes"]:
        for h in COMMANDS:
            tid = j["branches"][str(h)]
            rows.append(("sliding",tid,PARENT/"trials"/tid,PARENT/"starts"/j["scene_id"]/"prepickup-nest-crop.png"))
    inv = inventory()
    for tid in verify_fit()["development"]:
        t = inv.nests[tid]
        require(t.split=="development","Unexpected placement")
        rows.append(("historical",tid,t.folder,t.folder/"prepickup-nest-crop.png"))
    require(len(rows)==len({t[1] for t in rows})==156,"Incomplete scoring panel")
    hands = [_arrival(d) for _,_,d,_ in rows]
    paths = [p.relative_to(ROOT) for _,_,d,n in rows for p in (d/"arrival-wrist.png",d/"encoders.npz",n)]
    return rows,(torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]),
                 torch.stack([image(n) for _,_,_,n in rows])),paths


@torch.no_grad()
def run():
    configure("cpu")
    verify(OUT,read(OUT/"fit.json"))
    verify(ROOT,read(OUT/"fit-plan.json")["sources"])
    rows,(w,f,n),paths=inputs()
    out = {}
    for seed,e in load_panel().items():
        t=e.teacher
        ck=torch.load(OUT/f"models/seed-{seed}-full.pt",map_location="cpu",weights_only=True)
        require(ck["teacher"]==t.digest and ck["seed"]==seed,"Teacher pairing")
        c,v,q = frozen(t,w,f,n)
        x,_=tensors(c,v,w,f,stats=ck["states"]["norm"])
        pred=evaluate(ck["states"],x,q)
        require(all(torch.isfinite(v).all() for v in pred.values()),"Missing logit")
        out[str(seed)]={tid:dict(source=src,code=c[i].tolist(),logits={a:float(z[i]) for a,z in pred.items()})
                        for i,(src,tid,_,_) in enumerate(rows)}
        e.assert_frozen()
    index = dict(inputs=seal(ROOT,paths+[ (CODE/"score.py").relative_to(ROOT)]),
                 fit=digest(OUT/"fit.json"),forecasts=out)
    if (OUT/"scores.json").exists():
        require(index==read(OUT/"scores.json"),"Logit or input drift")
        verify(OUT,read(OUT/"score-lock.json"))
        print("Exact score replay")
    else:
        require(not (OUT/"development/grade.json").exists(),"Premature evaluation")
        write(OUT/"scores.json",index)
        write(OUT/"score-lock.json",seal(OUT,["scores.json","fit.json"]))
        print("Locked all scores",len(rows))


if __name__=="__main__":
    run()
