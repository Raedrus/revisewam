"""Post-decision diagnostic on measured hand evidence, never an executable policy."""
from collections import Counter
import numpy as np
import torch
from .contracts import OUT,REPORT,check,load,digest,DEST
from .cohorts import receipt,locked
from .compact import COMPACT,validate as compact_folder
from .study import STUDY
from .choice import issued,NAME
from .features import dino,patches
from .dataset import checkpoint
from .replay import unpack
from .bundle import load_core
from .planner import joint


def observation(row,net):
    if row["arrival"] is not True:
        return None
    path=OUT/"slots"/row["slot"]
    check(digest(path/"seal.json")==row["trial_seal"],"Different trial")
    seals=load(path/"seal.json")
    for k in ("images.npz","motion.npz","outcome.json"):
        check(digest(path/k)==seals[k],"Changed observation")
    m=unpack(path/"motion.npz")
    c=unpack(path/"images.npz")["crops"]
    at=load(path/"outcome.json")["boundaries"]["arrival"]
    obs=checkpoint(m,c,at)
    hand=obs["hand"][None]
    def image(x):
        return torch.tensor(x,device="cuda").permute(0,3,1,2).float()/255.
    finger=torch.tensor(obs["finger"][None],device="cuda",dtype=torch.float32)
    return image(hand),finger,patches(net,hand).permute(0,2,3,1).reshape(1,16,384),image(c[0:1,3])


def score(seed,model,plan,sensed,i):
    hand,finger,tokens,nest=sensed
    c=model["reader"](hand,finger,tokens)
    v=model["fixture"](nest)
    x=plan["trace"][seed]["core"]
    pred=c.new_tensor(x["grip"]["arrival"][i:i+1])
    transport=c.new_tensor(x["base"]["survival"][i:i+1])
    t=c.new_tensor(DEST)[None]
    scale=model["forecast"].branches[0].codes.scale
    def evaluate(z):
        q=model["score"](z,v,t)
        p=q["logits"].double().sigmoid()[0]
        value=joint(transport,q["logits"]).item()
        if q["place"]["aborted"].item() or any(x["base"][k]["aborted"][i] for k in ("grasp","carry")):
            value=0.
        return dict(release=p[0].item(),seat=p[1].item(),conditional=float(p.prod()),utility=value)
    frozen=evaluate(pred)
    difference=abs(frozen["utility"]-x["utility"][i])
    check(difference<.0002,"Inconsistent forecast replay or nest")
    return dict(forecast=frozen,measured=evaluate(c),replay_difference=difference,
         standardized_mse=float(((pred-c)/scale).square().mean()))


def errors(rows):
    ds=[r for r in rows if r["scores"] is not None]
    out={}
    for k in ("forecast","measured"):
        def mse(name,target):
            data=[(r["mean"][k][name]-float(r[target]))**2 for r in ds if r[target] is not None]
            return dict(n=len(data),brier=float(np.mean(data)) if data else None)
        out[k]=dict(release=mse("release","opening"),seat=mse("seat","seat"),
                    conditional=mse("conditional","placement"),physical=mse("utility","physical"))
    return out


@torch.inference_mode()
def run():
    # This file is an audit sink. All physical control rights have already expired.
    torch.set_num_threads(1)
    closure=load(REPORT/"audit_only/choice-analysis.json")
    check(closure["decisions"]==digest(REPORT/"choice.json"),"Must close first")
    source=load(REPORT/"choice.json")
    d=locked(NAME)["description"]
    models=[load_core(compact_folder(s),"cuda") for s in d["seeds"]]
    catalogue={r["slot"]:r for r in source["rows"]}
    net=dino()
    results=[]
    panels=[]
    for panel in source["panels"]:
        trials=[catalogue[k] for k in panel["slots"]]
        p=issued(trials[0])
        plan=load(p)
        check(plan["models"]==[r[2]["signature"] for r in models] and
              panel["decision"]==digest(p),"Wrong planner")
        data=[]
        for i,r in enumerate(trials):
            x=observation(r,net) if panel["matched"] else None
            scores=[score(j,m,plan,x,i) for j,(m,_,_) in enumerate(models)] if x is not None else None
            avg={k:{a:float(np.mean([v[k][a] for v in scores])) for a in scores[0][k]}
                 for k in ("forecast","measured")} if scores else None
            data.append(dict(slot=r["slot"],opening=r["opening"],seat=r["seat_given_opening"],
                   placement=r["placement"],scores=scores,mean=avg))
        if all(r["scores"] for r in data):
            measured=[r["mean"]["measured"]["utility"] for r in data]
            forecast=panel["scores"]["core"]
            panels.append(dict(draw=panel["draw"],layout=panel["layout"],slots=panel["slots"],
                     live=panel["indices"]["core"],diagnostic=int(np.argmax(measured)),
                     measured=measured,forecast=forecast))
        results.extend(data)
    # Freeze all predictions before joining grades even in this diagnostic.
    receipt(REPORT/"audit_only/late-hand-predictions.json",dict(rows=results,panels=panels,
        decisions=closure["decisions"],diagnostic_only=True))
    grades={x["slot"]:x["unaided"] for x in load(REPORT/"audit_only/choice.json")["rows"]}
    rows=[r|dict(physical=grades[r["slot"]]) for r in results]
    seen=[(grades[r["slots"][r["live"]]],grades[r["slots"][r["diagnostic"]]]) for r in panels]
    report=dict(n=len(panels),attempts=len(results),usable=sum(r["scores"] is not None for r in rows),
             forecast=sum(a for a,b in seen),late_diagnostic=sum(b for a,b in seen),
             changes=sum(p["live"]!=p["diagnostic"] for p in panels),brier=errors(rows),
             gains=sum(b and not a for a,b in seen),losses=sum(a and not b for a,b in seen),
             parent=digest(REPORT/"audit_only/late-hand-predictions.json"))
    receipt(REPORT/"audit_only/late-hand.json",report)
    print(report)


if __name__=="__main__":
    run()
