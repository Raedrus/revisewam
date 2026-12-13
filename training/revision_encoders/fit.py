"""Compare matched early pooling and spatial command conditioning on training pickups."""
import io
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from training.revision_internals.fit import (inventory,ordered,load_panel,train_data,batches,
                                             named_hashes,structured_loss)
from training.revision_study.students import StructuredStudent
from training.world_model.models import make_mlp
from .features import (OUT,ROOT,HERE,REPO,BASE,PLAN,PREV,CKPT,SHA,check_parents,vit,grids,
                       read,digest,require,configure,publish,write)

ARMS = ("rgb_early","rgb_spatial","dino_early","dino_spatial")


class GridGrip(nn.Module):
    def __init__(self,arm):
        super().__init__()
        require(arm in ARMS,"Unknown forecaster")
        self.early = arm.endswith("_early")
        self.rgb = arm.startswith("rgb_")
        old = StructuredStudent().adapter
        self.wrist = old.wrist_enc
        self.lift = old.lift_code_head
        self.carry = old.g_carry
        self.observed = old.carry_from_obs_lift
        self.norm = old.carry_obs_norm
        self.context = nn.Sequential(nn.Linear(32+9+64+1,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32))
        self.transition = nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1))
        self.compress = nn.Sequential(nn.AvgPool2d(4),nn.Flatten(),nn.Linear(16*16,48),nn.LayerNorm(48),nn.SiLU())
        self.combine = make_mlp(48+32,96,48)
        self.project = nn.Conv2d(3 if self.rgb else 384,16,1)

    def grasp(self,grid,wr,q,z,u):
        x = 2*grid-1 if self.rgb else grid
        if self.early:
            x = x.mean((2,3),keepdim=True).expand_as(x)
        x = self.project(x)
        ctx = self.context(torch.cat((self.wrist(wr),q,z,u),dim=1))
        gain,offset = ctx[:,:,None,None].chunk(2,dim=1)
        state = x+self.transition(F.silu(x*(1+gain)+offset))
        h = self.compress(state)
        return h+self.combine(torch.cat((h,ctx),dim=1))

    def forward(self,grid,wr,q,z,zl,u,goal):
        h = self.grasp(grid,wr,q,z,u)
        return dict(c_arr_hat=self.carry(torch.cat((h,zl,goal),dim=1)),c_lift_hat=self.lift(h))

    def from_lift(self,cl,obs,goal):
        return self.norm(cl+self.observed(torch.cat((cl,obs,goal),dim=1)))


def fit(arm,seed,samples,grid):
    torch.manual_seed(75500+seed)
    net = GridGrip(arm).cuda().train()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    initial = named_hashes(net)
    torch.manual_seed(75700+seed)
    losses = []
    schedule = batches(seed).cuda()
    torch.cuda.synchronize()
    begin = perf_counter()
    for groups in schedule:
        idx = (groups[:,None]*3+torch.arange(3,device="cuda")).flatten()
        wr,q,z,zl,u,goal,c,cl,obs = [v[idx] for v in samples[1:10]]
        out = net(grid[idx],wr,q,z,zl,u,goal)
        loss = structured_loss(out,c,cl,net.from_lift(cl,obs,goal))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    seconds = perf_counter()-begin
    log = torch.stack(losses).reshape(45,8).mean(1).tolist()
    print(seed,arm,round(log[-1],6),round(seconds,2),flush=True)
    return net.cpu(),dict(initial=initial,final=named_hashes(net),seconds=seconds,epochs=log,
                          parameters=sum(v.numel() for v in net.parameters()))


def run():
    configure("cuda")
    check_parents()
    data = inventory()
    rows = ordered(data,"train")
    prior = read(PREV/"fit-plan.json")
    require([r.trial_id for r in rows]==prior["train"] and prior["inventory"]==data.summary()["digest"],
            "Training inventory changed")
    panel = load_panel()
    files = [HERE/"features.py", HERE/"fit.py", PLAN,BASE,ROOT/"training/world_model/models.py",
             ROOT/"training/revision_study/objectives.py"]
    write(OUT/"protocol.json",dict(sources={str(p.relative_to(ROOT)):digest(p) for p in files},
          repo={str(p.relative_to(REPO)):digest(p) for p in sorted(REPO.rglob("*.py"))},
          ckpt=SHA,arms=ARMS,order=prior["train"],schedule=prior["schedule"],inventory=prior["inventory"],
          torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    nets = vit(),vit(False)
    hashes = [named_hashes(n) for n in nets]
    cache = None
    for seed,entry in panel.items():
        require(prior["schedule"][str(seed)]==batches(seed).tolist(),"Altered schedule")
        samples,_ = train_data(data,rows,entry,"cuda")
        if cache is None:
            t = perf_counter()
            ws = samples[0].cpu()
            features = grids(ws,nets)
            cache = {k:x.cuda() for k,x in features.items() if k in ("rgb","dino")}
            write(OUT/"features.json",dict(seconds=perf_counter()-t,
                  backbone_params=sum(p.numel() for p in nets[0].parameters()),
                  weights=hashes,train={k:list(x.shape) for k,x in features.items()}))
            buf = io.BytesIO()
            torch.save(features,buf)
            publish(OUT/"train.pt",buf.getvalue())
        require(torch.equal(samples[0].cpu(),ws),"Different views")
        first = {}
        for arm in ARMS:
            family = arm.split("_")[0]
            net,log = fit(arm,seed,samples,cache[family])
            require(first.setdefault(family,log["initial"])==log["initial"],"Unpaired initialization")
            entry.assert_frozen()
            buf = io.BytesIO()
            torch.save(dict(weights=net.state_dict(),seed=seed,arm=arm,teacher=entry.teacher.digest),buf)
            publish(OUT/f"{seed}-{arm}.pt",buf.getvalue())
            write(OUT/f"{seed}-{arm}.json",log)
    require(hashes==[named_hashes(n) for n in nets],"Changed ViT")
    write(OUT/"fit.json",{p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()})


if __name__=="__main__":
    run()
