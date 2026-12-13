"""Fresh-process replay of shadow fits, archived transfer and diagnostic camera heads."""
from collections import defaultdict
import csv
import torch
import numpy as np
from torch.nn import functional as F
from training.revision_study.fit import configure
from training.revision_study.registry import SEEDS,load_teacher
from training.fixture_b_zeroshot.common import seal
from .data import (CODE, OUT, ROOT, REPORT, PLAN, read, require, json, checked_save, inventory,
                   verify, digest, read_hand, image, reviewed)
from .fit import observations,frozen
from .forecast import verify_fit,starts,features,mlp,load_refit,readout
from .models import Interaction,OldState,ARMS,UPDATES,DIAGNOSTICS,CANDIDATES
from .pickup_views import CASES,inputs
from .views import CROPS


def equal(a,b):
    require(torch.equal(a,b),"Fresh endpoint scores differ")


@torch.no_grad()
def run():
    configure("cpu")
    protocol=verify_fit()
    for name in ("transfer","camera"):
        verify(OUT,read(OUT/(name+".json")))
    require(digest(CODE/"forecast.py")==read(OUT/"transfer/protocol.json")["source"],"Forecast code changed")
    require(digest(CODE/"pickup_views.py")==read(OUT/"camera/protocol.json")["source"],"Camera code changed")
    data=inventory()
    require(protocol["inventory"]==data.summary()["digest"],"Membership drift")
    pp=read(OUT/"transfer/protocol.json")
    rows=[data.nests[k] for k in protocol["train"]+protocol["development"]]
    y,meta,labels=reviewed(rows)
    require(labels==protocol["labels"],"Review changed")
    index={r.trial_id:i for i,r in enumerate(rows)}
    w,f,n,pixels=observations(rows)
    pickups=[data.pickups[k] for k in pp["train"]+pp["development"]]
    hs=[read_hand(t.folder) for t in pickups]
    wrist=torch.stack([h.wrist for h in hs])
    fingers=torch.stack([h.fingers for h in hs])
    x=starts(pickups)
    zws=torch.stack([image(t.folder/"start-workspace.png",CROPS["workspace_zoom"]) for t in pickups])
    zwr=torch.stack([image(t.folder/"start-wrist.png",CROPS["start_wrist_zoom"]) for t in pickups])
    views=[F.avg_pool2d(v,8).flatten(1) for v in (*x[:2],zws,zwr)]
    extra=torch.cat((x[4],x[5],x[2],x[3]),1)
    ledger=[]
    for s in SEEDS:
        t=load_teacher(s)
        root=OUT/f"seed-{s}"
        hashes=read(root/"teacher.json")
        require(hashes["before"]==hashes["after"]==t.hashes(),"Teacher drift")
        code,v,keep=frozen(t,w,f,n)
        for label in [*(f"fold-{i}" for i in range(4)),"refit"]:
            folder=root/label
            checkpoint=torch.load(folder/"models.pt",weights_only=True,map_location="cpu")
            require(checkpoint["seed"]==s and checkpoint["teacher"]==t.digest,"Incompatible shadow")
            state=checkpoint["states"]
            norm=state["norm"]
            scores=read(folder/"predictions.json")
            held=[index[i] for i in scores["held"]]
            def scale(x,k):
                return ((x-norm[k+"m"])/norm[k+"s"]).clamp(-6,6)
            cc,vv,ff=scale(code,"c"),scale(v,"v"),scale(f,"f")
            equal(keep[held],torch.tensor(scores["logits"]["keep"]))
            pred={"keep":keep}
            for arm in ("old",*ARMS):
                model=OldState(arm=="old_plus") if arm in ("old","old_plus") else Interaction(arm)
                model.load_state_dict(state[arm])
                if arm in ("old","old_plus"):
                    delta=model(cc,vv)
                else:
                    if arm in DIAGNOSTICS:
                        xx=((pixels[arm]-norm[arm+"_pixel_mean"])/norm[arm+"_pixel_std"]).clamp(-6,6)
                    else:
                        xx=scale(pixels["reader"],"p")
                    delta=model.term(model.measure(xx,ff),vv)
                pred[arm]=(keep if arm=="old" else pred["old"])+delta
                equal(pred[arm][held],torch.tensor(scores["logits"][arm]))
            ledger.append(("placement",s,label,read(folder/"optimization.json")))
        models=torch.load(OUT/f"transfer/seed-{s}.pt",weights_only=True,map_location="cpu")
        require(models["teacher"]==t.digest and models["seed"]==s,"Transfer pairing")
        z,_=features(t,x)
        for arm in CANDIDATES:
            saved=models["arms"][arm]
            _,targets=readout(load_refit(t),arm,wrist,fingers)
            equal(targets,saved["targets"])
            weights=saved["weights"]
            net=mlp(z.shape[1],targets.shape[1])
            net.load_state_dict(weights["model"])
            actual=net(((z-weights["xm"])/weights["xs"]).clamp(-6,6))*weights["scale"]+weights["mu"]
            equal(actual,saved["forecast"])
        ledger.append(("transfer",s,"train",read(OUT/f"transfer/seed-{s}.json")["logs"]))
        cam=torch.load(OUT/f"camera/seed-{s}.pt",weights_only=True,map_location="cpu")
        require(cam["teacher"]==t.digest,"Camera pairing")
        for case in CASES:
            params=cam["arms"][case]
            xx=inputs(case,views,extra,cam["order"])
            net=mlp(xx.shape[1],4)
            net.load_state_dict(params["model"])
            equal(net(((xx[144:]-params["mu"])/params["std"]).clamp(-6,6)),params["development"])
        ledger.append(("camera",s,"train",read(OUT/f"camera/seed-{s}.json")))
        t.assert_frozen()
    costs=[]
    for stage,s,fold,logs in ledger:
        for arm,d in logs.items():
            require(len(d["trace"])==UPDATES and np.isfinite(d["trace"]).all(),"Bad optimization record")
            costs.append(dict(stage=stage,seed=s,fold=fold,arm=arm,parameters=d["count"],steps=UPDATES,
                              seconds=d["seconds"],first_loss=d["trace"][0][0],last_loss=d["trace"][-1][0]))
    from .data import table
    table("costs.csv",costs)
    decision=read(REPORT/"decision.json")
    require(decision["offline"]==digest(OUT/"offline.json"),"Offline decisions changed")
    require(len(costs)==3*(5*(len(ARMS)+1)+len(CANDIDATES)+len(CASES)),"Fit missing")
    record=dict(teacher_hashes_unchanged=True,placement_sessions=len(set(r.session for r in rows)),
        fit_count=len(costs),updates=sum(r["steps"] for r in costs),optimizer_seconds=sum(r["seconds"] for r in costs),
        placement_scores_replayed=len(rows)*3*(len(ARMS)+2),transfer_endpoints=len(CANDIDATES)*3,
        camera_endpoints=len(CASES)*3,artifacts=seal(OUT,["fit.json","camera.json","transfer.json","offline.json"]))
    checked_save(REPORT/"verification.json",(json.dumps(record,indent=2,sort_keys=True)+"\n").encode())
    print(record)


if __name__=="__main__":
    run()
