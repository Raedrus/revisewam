"""Independent ridge implementation and exploratory controls for spatial transfer."""
import csv
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F

from training.revision_qualification.protocol import Study
from training.revision_clearance.panel import PARENTS
from training.revision_study.contracts import COMMANDS, load_start
from training.revision_stage2.predict import _arrival
from .fit import OUT, ROOT, REPORT, configure, load_panel, inventory, verify, read, require
from .trace import SETS, archive, rack, replay
from .evaluate import save


def representations(ws):
    rgb = F.avg_pool2d(ws,8).flatten(1).numpy()
    ordered = []
    for image in ws.permute(0,2,3,1).numpy():
        x = image.reshape(-1,3)
        order = np.lexsort((x[:,2],x[:,1],x[:,0]))
        ordered.append(x[order].reshape(256,64,3).mean(1).flatten())
    return {"rgb16":rgb,"ordered_color":np.stack(ordered),"mean_color":ws.mean((2,3)).numpy()}


def fit_predict(a,b,y):
    # Solve with singular values, independently of the dual-system implementation.
    a,b,y = [np.asarray(x,dtype=np.float64) for x in (a,b,y)]
    b = b-a.mean(0)
    a = a-a.mean(0)
    u,d,vt = np.linalg.svd(a,full_matrices=False)
    weight = d/(d*d+.1*max(np.square(a).sum()/len(a),1e-15))
    return y.mean(0)+((b@vt.T)*weight)@(u.T@(y-y.mean(0)))


def prior(k):
    study = Study(k)
    out = study.out
    verify(out,{"closed.json":PARENTS[k]})
    verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    _,issued = study.choices(study.plan())
    jobs = read(out/"results/rows.json")
    xs,nests,hands = [],[],[]
    for j in jobs:
        require(j["seeds"]==issued["scenes"][j["scene_id"]]["seeds"],"Prediction mismatch")
        d = study.start(j)
        a = load_start(d,j["carry_goal_pose"],d)
        xs.append(a.ws_pickup)
        nests.append(a.nest_crop)
        for i,c in enumerate(COMMANDS):
            tid = j["branches"][str(c)]
            require(j["outcomes"][i]["arrived"] and j["outcomes"][i]["trial_id"]==tid,"Missing arrival")
            verify(out,read(out/"audit/attempts"/tid/"receipt.json")["files_sha256"])
            require(read(out/"audit/trials"/tid/"ground-truth.json")["verdict"]["status"]==j["status"][i],
                    "Different outcome")
            hands.append(_arrival(out/"trials"/tid))
    return jobs,torch.stack(xs),torch.stack(nests),torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands])


@torch.no_grad()
def run():
    configure("cpu")
    verify(OUT,read(OUT/"fit.json"))
    verify(ROOT,read(OUT/"fit-plan.json")["sources"])
    data = inventory()
    train = archive(data,"train")
    src = representations(train.x[0])
    with (REPORT/"readout-choices.csv").open() as f:
        ref = {(int(r["seed"]),r["scene"]):int(r["choice"]) for r in csv.DictReader(f) if r["layer"]=="rgb16"}
    inputs = {}
    for k in SETS:
        sample = rack(k)
        inputs[k] = (sample.jobs,sample.x[0][::3],sample.nest[::3],sample.wrist,sample.fingers)
    for k in PARENTS:
        inputs[k] = prior(k)
    require(len({j["scene_id"] for jobs,*_ in inputs.values() for j in jobs})==84,"Overlapping starts")
    items = {k:representations(x[1]) for k,x in inputs.items()}
    results = []
    for seed,e in load_panel().items():
        y = e.teacher.reader(train.wrist,train.fingers).numpy()
        shifted = np.roll(y.reshape(-1,3,4),1,axis=1).reshape(-1,4)
        for k,(jobs,ws,nest,wrist,fingers) in inputs.items():
            actual = e.teacher.reader(wrist,fingers).view(-1,3,4)
            torch.testing.assert_close(actual,torch.tensor([j["observed"][str(seed)]["code"] for j in jobs]),
                                       atol=1e-5,rtol=0)
            modes = dict(items[k],shifted_targets=items[k]["rgb16"])
            if k in ("alignment","local"):
                modes["swap"] = items[k]["rgb16"][np.arange(len(jobs))^1]
            for mode,test in modes.items():
                pred = np.empty((len(jobs),3,4))
                for side in sorted(set(j["side"] for j in jobs)):
                    it = [t for t,j in enumerate(jobs) if j["side"]==side]
                    for c,cmd in enumerate(COMMANDS):
                        ix = [i for i,key in enumerate(train.keys) if key==(cmd,side)]
                        require(len(ix)==24,"Training coverage mismatch")
                        pred[it,c] = fit_predict(src.get(mode,src["rgb16"])[ix],test[it],
                                                 (shifted if mode=="shifted_targets" else y)[ix])
                codes = torch.from_numpy(pred).float()
                logits = e.teacher.head(codes.flatten(0,1),nest.repeat_interleave(3,0)).reshape(-1,3)
                for i,j in enumerate(jobs):
                    old = j["seeds"][str(seed)]["incumbent"]
                    choice = int((logits[i].sigmoid()*torch.tensor(old["transport"])).argmax())
                    if mode=="rgb16" and k in SETS:
                        require(COMMANDS[choice]==ref[seed,j["scene_id"]],"Readout not reproduced")
                    results.append(dict(cohort=k,scene=j["scene_id"],side=j["side"],lip=j["lip"],
                        body=j.get("body_mm",""),reset=j["reset"],seed=seed,mode=mode,
                        choice=COMMANDS[choice],hit=int(j["status"][choice]=="seated"),
                        original=int(j["status"][COMMANDS.index(old["choices"]["weighted"])]=="seated"),
                        available=int("seated" in j["status"]),mse=float((codes[i]-actual[i]).square().mean())))
            print(seed,k,[(m,sum(r["hit"] for r in results if r["seed"]==seed and r["cohort"]==k
                      and r["mode"]==m)) for m in modes],flush=True)
        e.assert_frozen()
    save("controls",results)


if __name__=="__main__":
    run()
