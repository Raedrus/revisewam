"""Archive-only forecasting on public sensor data. No downstream physical grades."""
import copy
from statistics import fmean
import torch
from torch.nn import functional as F

from training.revision_internals.fit import ordered, train_data, batches, structured_loss, named_hashes
from training.revision_internals.trace import archive
from training.revision_encoders.fit import GridGrip
from training.revision_encoders import features as enc
from training.revision_forecast.fit import kernels, solve, compile_map
from .branches import sensitivity, contrast
from .discovery import READERS, scale, wrist, restore
from .repeat import require, COMMANDS


@torch.no_grad()
def packets(inv, net):
    a,b = [archive(inv,k) for k in ("train","development")]
    rows = ordered(inv,"train")+ordered(inv,"development")
    ids = a.ids+b.ids
    require([r.trial_id for r in rows]==ids and len(set(ids))==180,"Archive membership")
    require(not {r.session for r in rows[:144]} & {r.session for r in rows[144:]}, "Session leakage")
    groups = {(s,c):[i for i,r in enumerate(rows[:144]) if r.side==s and r.command==c]
              for s in ("left","right") for c in COMMANDS}
    group = torch.tensor([list(groups).index((r.side,r.command)) for r in rows])
    require(torch.tensor(list(groups.values())).shape==(6,24) and
            group[144:].bincount().tolist()==[6]*6, "Archive cells changed")
    ws = torch.cat((a.x[0],b.x[0]))
    g = enc.extract(net,ws)[0]
    cache = torch.load(enc.OUT/"train.pt",map_location="cpu",weights_only=True)
    require(read_order()==a.ids, "Cache pairing")
    torch.testing.assert_close(cache["dino"],g[:144],rtol=1e-5,atol=1e-5)
    return dict(ids=ids, groups=groups, group=group, train=a, dev=b,
                patches=wrist(net,torch.cat((a.wrist,b.wrist))),
                fingers=torch.cat((a.fingers,b.fingers)),dino=g,rgb=F.avg_pool2d(ws,8))


def read_order():
    return enc.read(enc.OUT/"protocol.json")["order"]


def linear_predict(mapping, features, index):
    weight,bias = mapping
    x = features.flatten(1).double()
    return torch.stack([v@weight[k]+bias[k] for v,k in zip(x,index.tolist(),strict=True)])


@torch.no_grad()
def transfer(bank, state):
    """Read each frozen, single-frame-of-reference candidate once for both splits."""
    models = restore(state)
    x = scale(bank["patches"],state["stats"],"hand")
    f = scale(bank["fingers"],state["stats"],"f")
    order = torch.tensor(list(bank["groups"].values()))
    generator = torch.Generator().manual_seed(477502)
    shuffled = torch.stack([cell[torch.randperm(24,generator=generator)] for cell in order])
    ops = {k:kernels(bank[k][:144],bank["groups"]) for k in ("rgb","dino")}
    idx = bank["group"][144:]
    metrics, maps = {},{}
    for name in READERS:
        values = models[name].measure(x,f).double()
        train,dev = values[:144],values[144:]
        std = train.std(0,unbiased=False).clamp_min(1e-6)
        pred = dict(mean=train.mean(0).expand_as(dev), command=train[order].mean(1)[idx])
        for mode in ("rgb","shuffled","dino"):
            feature = "rgb" if mode=="rgb" else "dino"
            kernel,offsets = ops[feature]
            target = train[shuffled if mode=="shuffled" else order]
            mapping = compile_map(target.mean(1),solve(kernel,target),offsets)
            pred[mode] = linear_predict(mapping,bank[feature][144:],idx)
            if mode=="dino":
                maps[name] = mapping
        err = {k:((p-dev)/std).square().mean(1) for k,p in pred.items()}
        score = {k:float(v.mean()) for k,v in err.items()}
        metrics[name] = dict(mse=score, cells={k:[float(v[idx==i].mean()) for i in range(6)] for k,v in err.items()},
                gain=1-score["dino"]/max(1e-12,min(v for k,v in score.items() if k!="dino")),
                min_std=float(std.min()))
    return metrics,maps


def admit(placement, records):
    gains = {k:[r[k]["gain"] for r in records] for k in READERS}
    support = [k for k,v in gains.items() if fmean(v)>=.05 and sum(x>0 for x in v)>=2
               and all(r[k]["min_std"]>1e-4 for r in records)]
    eligible = [k for k in READERS if k in support and k in placement]
    return dict(transfer=support, eligible=eligible, selected=eligible[0] if eligible else None)


def loss_for(mode, out, c, cl, from_lift, weights, scorer, nests, delta, valid):
    ref = structured_loss(out,c,cl,from_lift)
    if mode=="uniform":
        return ref
    if mode=="weighted":
        return ref+((weights-1)*(out["c_arr_hat"]-c.detach()).square()).mean()
    if mode=="contrast":
        return ref+.1*contrast(scorer,out["c_arr_hat"],nests,delta,valid)
    raise ValueError(mode)


def train_forecast(inv, bank, entry):
    """I5 on the original frozen teacher only. No downstream candidate involved."""
    seed, teacher = entry.teacher.seed, entry.teacher
    samples, provenance = train_data(inv,ordered(inv,"train"),entry,"cuda")
    x,wr,q,z,zl,u,goal,c,cl,obs,v,target,valid = samples
    require(valid.sum().item()==103, "Support drift")
    grid = bank["dino"][:144].cuda()
    scorer = copy.deepcopy(teacher.head.scorer).cuda().eval().requires_grad_(False)
    before = named_hashes(scorer)
    weights = sensitivity(scorer,c,v,valid)
    schedule = batches(seed).cuda()
    packet = bank["dev"]
    ws,wd,qd,tip,ud,gd = packet.x
    with torch.no_grad():
        zd = teacher.base.encode_start(ws,wd,qd,tip)
        zld = teacher.base.step_grasp(zd,ud)[0]
        inputs = [x.cuda() for x in (bank["dino"][144:],wd,qd,zd,zld,ud,gd)]
        y = teacher.reader(packet.wrist,packet.fingers)
    states,logs = {},{}
    for mode in ("uniform","weighted","contrast"):
        torch.manual_seed(75500+seed)
        model = GridGrip("dino_early").cuda().train()
        initial = named_hashes(model)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        torch.manual_seed(75700+seed)
        trace = []
        for groups in schedule:
            i = (groups[:,None]*3+torch.arange(3,device="cuda")).flatten()
            out = model(grid[i],wr[i],q[i],z[i],zl[i],u[i],goal[i])
            from_lift = model.from_lift(cl[i],obs[i],goal[i])
            loss = loss_for(mode,out,c[i],cl[i],from_lift,weights[i],scorer,v[i],target[i],valid[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            trace.append(loss.detach())
        model.eval().requires_grad_(False)
        pred = model(*inputs)["c_arr_hat"].cpu()
        logs[mode] = dict(initial=initial, mse=float((pred-y).square().mean()),
                          epochs=torch.stack(trace).view(45,8).mean(1).tolist())
        states[mode] = model.cpu().state_dict()
    require(all(v["initial"]==logs["uniform"]["initial"] for v in logs.values()),"Unmatched initialization")
    require(before==named_hashes(scorer) and all(p.grad is None for p in scorer.parameters()),"Teacher drift")
    entry.assert_frozen()
    return states,dict(logs=logs, supported=int(valid.sum()),pairs=provenance,
                       weights=weights.tolist(),delta=target.tolist(),schedule=schedule.tolist())
