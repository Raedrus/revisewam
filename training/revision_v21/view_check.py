"""Image and operator checks only on learner training states. No B supervision."""
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,check,digest,load,fingers,verify
from training.revision_v2.replay import unpack,camera
from training.revision_v2.features import dino,patches,DINO_SHA
from training.revision_v2.sensors import images
from training.world_model.models_v21 import Place21,ResponseExtension21
from .contracts import OUT,REPORT,HERE,once
from .views import Views21,fixture_batch
from .roles import schedule,ROLES
from .recovery import SLOT


@torch.no_grad()
def run():
    cv2.setNumThreads(1)
    torch.manual_seed(210735)
    net=dino()
    model=Place21().cuda().eval().requires_grad_(False)
    expanded=ResponseExtension21(model).cuda().eval().requires_grad_(False)
    rows=[r for r in schedule(ROLES[0]) if r["slot"]!=SLOT]
    data=[]
    for i in range(0,len(rows),4):
        batch=rows[i:i+4]
        scene,hand,q=[],[],[]
        for row in batch:
            path=OUT/"slots"/row["slot"]
            files=load(path/"seal.json")
            verify(path,{k:files[k] for k in ("start-workspace.png","start-wrist.png","motion.npz",
                   "outcome.json","arrival-wrist.png","arrival-workspace.png")})
            obs=tuple(camera(path/("start-"+k+".png")) for k in ("workspace","wrist"))
            v=Views21.observe(*obs)
            check(np.array_equal(v.legacy(),images(*obs)),"Legacy camera mismatch")
            scene.append(v)
            # Pair actual arrival hands with the already visible start fixture
            # only for tensor checks. No command, receipt or outcome is a target.
            x=Views21.observe(*(camera(path/("arrival-"+k+".png")) for k in ("workspace","wrist")))
            hand.append(x.hand)
            t=load(path/"outcome.json")["boundaries"]["arrival"]
            q.append(fingers(unpack(path/"motion.npz")["q"][t-4:t+1],np.arange(t-4,t+1),t))
        grid=fixture_batch(net,scene)
        hand=np.stack(hand)
        h=(torch.as_tensor(hand,device="cuda").permute(0,3,1,2).float()/255,
           torch.as_tensor(np.stack(q),device="cuda"),patches(net,hand).flatten(2).transpose(1,2))
        base=model.reader(*h)
        feat=torch.zeros(len(hand),64,device="cuda")
        a=model(h,grid,feat)
        b,c=expanded(h,grid,feat)
        check(torch.equal(base,c[:,:4]) and torch.equal(a,b),"Frozen GPU identity violation")
        for row,v,ctx in zip(batch,scene,grid[1],strict=True):
            data.append(dict(slot=row["slot"],native=digest(v.nest.tobytes()),
                  homography=digest(v.homography.tobytes()),patch_std=float(ctx.std().item())))
    out=dict(role=ROLES[0],n=len(data),weights=DINO_SHA,legacy_exact=len(data),core_exact=len(data),
        logits_exact=len(data),patch_shape=list(grid[1].shape[1:]),fixture_parameters=sum(p.numel() for p in model.fixture.parameters()),
        total_k0=sum(p.numel() for p in model.parameters()),total_k1=sum(p.numel() for p in expanded.parameters()),
        code={str(f.relative_to(ROOT)):digest(f) for f in (HERE/"view_check.py",HERE/"views.py",ROOT/"training/world_model/models_v21.py")},
        scope="Random initial layers, real actor-training sensors, frozen DINOv2. Inference identity and shapes only. No fit, selection, outcome or transfer.",rows=data)
    once(REPORT/"view-check.json",out)
    print({k:v for k,v in out.items() if k not in ("rows","code")})


if __name__=="__main__":
    run()
