"""Isolated offline architecture and loss comparisons. No rack executions."""
import copy
from collections import defaultdict
from pathlib import Path
import io
import time

import torch
from torch import nn
from torch.nn import functional as F

from training.revision_discovery.data import ROOT, inventory, read, require, digest, verify, image
from training.revision_discovery.forecast import starts
from training.revision_stage2.predict import PILOT, load_panel
from training.revision_study.contracts import load_supervision
from training.revision_study.fit import configure, named_hashes
from training.revision_study.objectives import structured_loss
from training.revision_study.receipts import write, publish
from training.revision_study.students import StructuredStudent

BASE = ROOT / "outputs/revision-study-baseline-v1.8-20261212"
OUT = ROOT / "outputs/revision-internals-20261212-v1"
REPORT = ROOT / "reports/revision-internals-20261212"
PLAN = ROOT / "plans/revision-internals.md"
MODES = ("standard", "no_xy", "grid_only", "fine_grid", "paired", "decision")


def ordered(data, split):
    jobs = {j["trial_id"]:j for s in read(ROOT/"outputs/pool-a-v1/audit/jobs.json")
            if s["split"]==split for j in s["jobs"]}
    groups = defaultdict(dict)
    for r in data.pickups.values():
        if r.split == split:
            groups[r.group][jobs[r.trial_id]["stop_condition"]] = r
    rows = []
    for key in sorted(groups):
        group = groups[key]
        triple = [group[k] for k in ("stop_close","stop_far","free")]
        require(len({(r.command,r.goal,r.session,tuple(jobs[r.trial_id]["reset_jitter"]))
                     for r in triple})==1, "Unmatched pickup triplet")
        rows.extend(triple)
    require(len(rows)==len(jobs)==(144 if split=="train" else 36), "Membership mismatch")
    return rows


def zero_xy(module, args):
    x, = args
    return (torch.cat([x[:,:-2],torch.zeros_like(x[:,-2:])],1),)


def model(mode):
    require(mode in MODES, "Unknown arm")
    m = StructuredStudent()
    stem = m.adapter.pickup_enc
    if mode in ("no_xy","grid_only"):
        stem.grid_proj.register_forward_pre_hook(zero_xy)
    if mode=="grid_only":
        stem.spatial.register_forward_hook(lambda mod,args,value: value*0)
    if mode=="fine_grid":
        stem.conv[-2].stride = (1,1)
        stem.grid_proj[-1] = nn.MaxPool2d(4,stride=4)
    return m


def paired(pred,y):
    residual = (pred-y.detach()).reshape(-1,3,4)
    return (residual-residual.roll(1,1)).square().mean()


def margin(scorer,c,v):
    q = scorer(c.repeat_interleave(2,0),v.flatten(0,1)).reshape(-1,2)
    return q[:,0]-q[:,1]


@torch.no_grad()
def train_data(data,rows,panel,device):
    teacher = panel.teacher
    ws,wr,q,tip,u,goal = starts(rows)
    z = teacher.base.encode_start(ws,wr,q,tip)
    zl = teacher.base.step_grasp(z,u)[0]
    hands,lifts = zip(*(load_supervision(r.folder) for r in rows))
    def codes(h):
        return teacher.reader(torch.stack([v.wrist for v in h]),torch.stack([v.fingers for v in h]))
    c = codes(hands)
    cl = codes([v.hand for v in lifts])
    obs = teacher.base.encode_lift(torch.stack([v.hand.wrist for v in lifts]),
                                   torch.stack([v.q for v in lifts]),torch.stack([v.tip for v in lifts]))
    old = read(PILOT/f"seed-{teacher.seed}/train.json")
    require(old["teacher_digest"]==teacher.digest and old["split"]=="train","Different TRAIN teacher")
    pool = defaultdict(list)
    cache = {}
    for r in old["rows"]:
        pid,nid = r["pickup_id"],r["nest_id"]
        p,n = data.pickups[pid],data.nests[nid]
        require(p.split==n.split=="train" and p.stratum==n.stratum,"Ineligible cross")
        if len(pool[pid])>=2:
            continue
        if nid not in cache:
            cache[nid] = image(n.folder/"prepickup-nest-crop.png")
        if not any(torch.equal(cache[k],cache[nid]) for k in pool[pid]):
            pool[pid].append(nid)
    require(len(pool)==103 and all(len(x)==2 for x in pool.values()),"Missing crosses")
    elig = torch.tensor([r.trial_id in pool for r in rows])
    v = torch.zeros(len(rows),2,32)
    images = torch.stack([cache[k] for r in rows if r.trial_id in pool for k in pool[r.trial_id]])
    v[elig] = teacher.head.fixture(images).reshape(-1,2,32)
    target = torch.zeros(len(rows))
    target[elig] = margin(teacher.head.scorer,c[elig],v[elig])
    return tuple(x.to(device) for x in (ws,wr,q,z,zl,u,goal,c,cl,obs,v,target,elig)),dict(pool)


def batches(seed):
    rng = torch.Generator().manual_seed(816000+seed)
    return torch.stack([torch.randperm(48,generator=rng) for _ in range(45)]).reshape(-1,6)


def train(seed,entry,samples,mode,device,schedule):
    torch.manual_seed(815000+seed)
    net = model(mode).to(device)
    initial = named_hashes(net)
    scorer = copy.deepcopy(entry.teacher.head.scorer).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    losses = []
    begin = time.perf_counter()
    for groups in schedule.to(device):
        i = (groups[:,None]*3+torch.arange(3,device=device)).flatten()
        *x,c,cl,obs,v,t,mask = [a[i] for a in samples]
        out = net(*x)
        y = out["c_arr_hat"]
        base = structured_loss(out,c,cl,net.observed_lift(cl,obs,x[-1]))
        loss = base
        if mode=="paired":
            loss = base + paired(y,c)
        if mode=="decision" and mask.any():
            loss = base + .1*F.smooth_l1_loss(margin(scorer,y[mask],v[mask]),t[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        losses.append(torch.stack((base.detach(),loss.detach())))
    log = torch.stack(losses).reshape(45,8,2).mean(1).cpu().tolist()
    require(all(x.grad is None for x in scorer.parameters()),"Scorer trained")
    entry.assert_frozen()
    print(seed,mode,log[-1],round(time.perf_counter()-begin,2),flush=True)
    return net.cpu(),initial,log


def run():
    configure("cuda")
    require(digest(PLAN)==digest(OUT/"goal.md"),"Goal changed")
    data = inventory()
    rows = ordered(data,"train")
    panel = load_panel()
    sources = [Path(__file__),PLAN,BASE/"REVISEWAM_ARCHITECTURE_MASTER.md",
               ROOT/"training/revision_study/objectives.py",ROOT/"training/revision_study/students.py",
               ROOT/"training/revision_discovery/forecast.py",ROOT/"training/world_model/models.py"]
    write(OUT/"fit-plan.json",dict(sources={str(p.relative_to(ROOT)):digest(p) for p in sources},
        train=[r.trial_id for r in rows], inventory=data.summary()["digest"], modes=MODES,
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),schedule={s:batches(s).tolist() for s in panel}))
    for s,e in panel.items():
        samples,crosses = train_data(data,rows,e,"cuda")
        write(OUT/f"cross-{s}.json",crosses)
        initial = None
        for mode in MODES:
            net,init,log = train(s,e,samples,mode,"cuda",batches(s))
            if initial is None:
                initial = init
            require(initial==init,"Initialization mismatch")
            buf = io.BytesIO()
            torch.save(dict(seed=s,teacher=e.teacher.digest,mode=mode,weights=net.state_dict()),buf)
            publish(OUT/f"{s}-{mode}.pt",buf.getvalue())
            write(OUT/f"{s}-{mode}.json",dict(log=log,initial=init,final=named_hashes(net),updates=360))
    write(OUT/"fit.json",{p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()})


if __name__=="__main__":
    run()
