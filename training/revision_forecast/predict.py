"""Forecast from a sensor packet and compiled model weights only."""
import torch
from torch.nn import functional as F
from training.revision_stage2.predict import _score_seed
from training.revision_study.decide import rank
from training.revision_sliding.sensors import load,correction
from training.revision_sliding.audit import no_files
from training.revision_study.contracts import GOALS
from .fit import parents,load_panel,enc,Frozen,METHODS,named_hashes
from .study import OUT,BASE,ROOT,COMMANDS,read,verify,require


def models():
    enc.configure("cuda")
    parents()
    verify(OUT,read(OUT/"fit.json"))
    verify(ROOT,read(OUT/"fit-plan.json")["sources"])
    result={}
    for s,e in load_panel().items():
        trained=torch.load(OUT/f"seed-{s}.pt",map_location="cpu",weights_only=True)
        require(trained["seed"]==s and trained["teacher"]==e.teacher.digest,"Unpaired student")
        result[s]=(e,Frozen(e),trained["maps"])
    return result


def cells(commands,goal):
    require(len(commands)==3 and set(commands)==set(COMMANDS),"Expected canonical menu")
    station=next(i for i,g in enumerate(GOALS) if torch.equal(goal,goal.new_tensor(g)))
    return [3*station+COMMANDS.index(h) for h in commands]


def decode(maps,x,ix):
    outputs={"mean":maps["mean"].expand(len(ix),4),"lookup":maps["lookup"][ix]}
    for arm in METHODS[2:]:
        w,b=maps[arm]
        z=x["rgb" if arm=="rgb" else "dino"].flatten(1).double()
        v=torch.bmm(z[:,None,:],w[ix])[:,0,:]+b[ix]
        outputs[arm]=v.float()
    require(all(v.shape==(len(ix),4) and torch.isfinite(v).all() for v in outputs.values()),"Bad forecast")
    return outputs


@torch.no_grad()
def infer(bundle,net,obs):
    ix=cells(COMMANDS,obs.carry_goal)
    ws=obs.ws_pickup.unsqueeze(0)
    grid=enc.extract(net,ws)[0]
    x=dict(dino=grid.expand(3,-1,-1,-1),rgb=F.avg_pool2d(ws,8).expand(3,-1,-1,-1))
    nest=obs.nest_crop.expand(3,-1,-1,-1)
    panel,results={},{}
    for s,(e,head,maps) in bundle.items():
        panel[str(s)]=_score_seed(e,obs)
        ref=panel[str(s)]["incumbent"]
        transport=torch.tensor(ref["transport"])
        codes=decode(maps,x,ix)
        codes["original"]=torch.tensor(ref["code"])
        v=e.teacher.head.fixture(nest)
        scores={}
        for arm,c in codes.items():
            scores[arm]=rank(COMMANDS,transport,head(c,v))|dict(code=c.tolist())
        dino=codes["dino"]
        scores["dino_v3"]=rank(COMMANDS,transport,e.teacher.head(dino,nest))|dict(code=dino.tolist())
        results[str(s)]=scores
    return dict(panel=panel,forecasts=results)


@torch.no_grad()
def predict_folders(paths):
    bundle=models()
    net=enc.vit()
    before=named_hashes(net)
    enc.extract(net,torch.zeros(1,3,128,128))
    checkpoints={s:torch.load(BASE/f"models/seed-{s}-full.pt",map_location="cpu",weights_only=True) for s in bundle}
    out={}
    for k,path in paths:
        obs=load(path)
        with no_files():
            record=infer(bundle,net,obs)
        for s,(e,head,_) in bundle.items():
            ref=record["panel"][str(s)]["incumbent"]
            legacy=correction(e,checkpoints[s],ref,obs.nest_crop)["capacity"]
            require(legacy=={a:b for a,b in record["forecasts"][str(s)]["original"].items() if a!="code"},
                    "Capacity head mismatch")
            head.check()
            e.assert_frozen()
        out[k]=record
    require(named_hashes(net)==before,"DINOv2 changed")
    return out


def issue(study,plan):
    return predict_folders([(j["scene_id"],study.start(j)) for j in plan["scenes"]])
