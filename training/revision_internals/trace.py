"""Read public tensors, replay sealed v3 scores, and isolate the two image paths."""
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from training.revision_alignment.study import Alignment
from training.revision_routing.fresh import Fresh, Transfer
from training.revision_stage2.predict import _arrival
from training.revision_study.contracts import COMMANDS, command, load_start
from training.revision_study.decide import rank
from .fit import read, require, verify, digest, ordered, starts, named_hashes, OUT, model, MODES

SETS = {
    "alignment":(Alignment,12,"96f3d381ef66180fd61184af6c22be7654a431bcd6a6aaa180f2d33479e46057"),
    "local":(Transfer,3,"624437371abdc38338bb0a68e5913faefea9c8575fe7d8998a2a812020773cb7"),
    "right":(Fresh,3,"78e6c121cb39c3eca088bd84eb198fe9361a0b01e79991ca02c1c954287c4a7d"),
}


@dataclass
class Sample:
    x: tuple
    wrist: torch.Tensor
    fingers: torch.Tensor
    ids: list
    keys: list
    pairs: list
    jobs: list
    nest: torch.Tensor | None


def packets(x,hands,ids,keys,pairs,jobs=None,nest=None):
    require(len(hands)==len(set(ids))==len(ids)==len(keys)==len(x[0]),"Duplicate or dropped inputs")
    require(all(keys[i]==keys[j] for i,j in pairs),"Different commands or carry goals")
    return Sample(x,torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]),
                  ids,keys,pairs,jobs or [],nest)


def archive(data,split):
    rows = ordered(data,split)
    return packets(starts(rows),[_arrival(r.folder) for r in rows],[r.trial_id for r in rows],
                   [(r.command,r.side) for r in rows],[(i,i+2) for i in range(0,len(rows),3)])


def rack(name):
    cls,count,pin = SETS[name]
    study = cls()
    out = study.out
    verify(out,{"closed.json":pin})
    verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    _,issued = study.choices(study.plan())
    rows = sorted(read(out/"results/rows.json"),key=lambda j:(j["reset"],-j["body_mm"],j["scene_id"]))
    require(len(rows)==count*(4 if name=="right" else 2),"Incomplete cohort")
    xs,hands,ids,keys,pairs = [],[],[],[],[]
    for j in rows:
        start = study.start(j)
        require(j["seeds"]==issued["scenes"][j["scene_id"]]["seeds"],"Issued prediction mismatch")
        a = load_start(start,j["carry_goal_pose"],start)
        for k,c in enumerate(COMMANDS):
            tid = j["branches"][str(c)]
            require(j["outcomes"][k]["trial_id"]==tid and j["outcomes"][k]["arrived"],"No hand")
            receipt = read(out/"audit/attempts"/tid/"receipt.json")
            verify(out,receipt["files_sha256"])
            require(read(out/"audit/trials"/tid/"ground-truth.json")["verdict"]["status"]==j["status"][k],
                    "Terminal mismatch")
            ids.append(tid)
            hands.append(_arrival(out/"trials"/tid))
            keys.append((c,j["side"]))
            xs.append((a.ws_pickup,a.wr_start,a.q_start,a.tip_start,command(c),a.carry_goal,a.nest_crop))
    *x,nest = [torch.stack(t) for t in zip(*xs,strict=True)]
    # Restore the native HWC-backed input strides before expanding one read over three commands.
    for k in (0,1):
        x[k] = x[k].contiguous(memory_format=torch.channels_last)
    nest = nest.contiguous(memory_format=torch.channels_last)
    if name!="right":
        for i in range(count):
            a,b = rows[2*i:2*i+2]
            require(a["reset"]==b["reset"]==i and (a["body_mm"],b["body_mm"])==(142,104)
                    and a["reset_jitter"]==b["reset_jitter"],"Unmatched fixture")
            for k in range(3):
                j = 6*i+k
                require(all(torch.equal(x[t][j],x[t][j+3]) for t in (2,3,4,5)),"State changed")
                pairs.append((j,j+3))
    return packets(tuple(x),hands,ids,keys,pairs,rows,nest)


def layers(entry,x):
    ws,wr,q,tip,u,goal = x
    base = entry.teacher.base
    g = entry.models["incumbent"]
    stem = g.pickup_enc
    f = ws*2-1
    result = {"rgb16":F.avg_pool2d(ws,8).flatten(1)}
    for i,op in enumerate(stem.conv):
        f = op(f)
        if i==3:
            result["conv32"] = F.avg_pool2d(f,2).flatten(1)
        if i in (5,7):
            result[f"conv{f.shape[-1]}"] = f.flatten(1)
    joined = stem._append_coords(f)
    grid = stem.grid_proj(joined).flatten(1)
    kpts = stem.spatial(f)
    w = stem.head(torch.cat((grid,kpts),1))
    r = g.wrist_enc(wr)
    h = g.init_net(torch.cat((w,r,q),1))
    z = base.encode_start(ws,wr,q,tip)
    roll = base.rollout(z,u,goal)
    zl = roll["z_lift"]
    hl,cl = g.step_grasp(h,z,u)
    c = g.step_carry(hl,zl,goal)
    result.update(grid=grid,keypoints=kpts,workspace=w,wrist=r,fusion=h,base_start=z,
                  base_lift=zl,grasp=hl,lift_readout=cl,carry_input=torch.cat((hl,zl),1),
                  forecast=c,transport=(roll["logit_lift"].sigmoid()*roll["logit_arr"].sigmoid()).flatten())
    return result


def joined(parts):
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}


def batch_x(sample,take):
    return tuple(v[take] if not sample.jobs or k==4 else v[take][:1].expand(3,*v.shape[1:])
                 for k,v in enumerate(sample.x))


def replay(entry,sample):
    t = entry.teacher
    by = 3 if sample.jobs else 24
    parts = []
    for i in range(0,len(sample.ids),by):
        take = slice(i,i+by)
        f = layers(entry,batch_x(sample,take))
        actual = t.reader(sample.wrist[take],sample.fingers[take])
        if sample.jobs:
            j = sample.jobs[i//3]
            for code,record in ((f["forecast"],j["seeds"][str(t.seed)]["incumbent"]),
                                (actual,j["observed"][str(t.seed)])):
                require(code.tolist()==record["code"],"Code drift")
                result = rank(COMMANDS,f["transport"],t.head(code,sample.nest[take][:1].expand(3,-1,-1,-1)))
                require(all(record[k]==v for k,v in result.items()),"Score drift")
        parts.append(f|{"target":actual})
    return joined(parts)


def swap(entry,sample,f):
    # Use the open workspace at the long-base start with wrist/joints held fixed.
    a,b = (list(z) for z in zip(*sample.pairs))
    ws,wr,q,tip,u,goal = sample.x
    g = entry.models["incumbent"]
    base = entry.teacher.base
    z = base.encode_start(ws[b],wr[a],q[a],tip[a])
    zl = base.step_grasp(z,u[a])[0]
    h = g.init_grip(ws[b],wr[a],q[a])
    def combine(x,y,lift):
        return g.step_carry(g.step_grasp(x,y,u[a])[0],lift,goal[a])
    original = combine(f["fusion"][a],f["base_start"][a],f["base_lift"][a])
    torch.testing.assert_close(original,f["forecast"][a],rtol=0,atol=2e-5)
    return dict(adapter_only=combine(h,f["base_start"][a],f["base_lift"][a])-original,
                base_only=combine(f["fusion"][a],z,zl)-original,
                both_workspace=combine(h,z,zl)-original,
                both_views=f["forecast"][b]-f["forecast"][a],
                measured=f["target"][b]-f["target"][a])


def alternatives(entry):
    s = entry.teacher.seed
    for mode in MODES:
        record = torch.load(OUT/f"{s}-{mode}.pt",weights_only=True,map_location="cpu")
        require((record["seed"],record["teacher"],record["mode"])==(s,entry.teacher.digest,mode),
                "Teacher mismatch")
        m = model(mode)
        m.load_state_dict(record["weights"])
        require(named_hashes(m)==read(OUT/f"{s}-{mode}.json")["final"],"Endpoint changed")
        yield mode,m.adapter.eval().requires_grad_(False)
    m = model("no_xy")
    m.adapter.load_state_dict(entry.models["incumbent"].state_dict())
    yield "v3_zero_xy",m.adapter.eval().requires_grad_(False)


def predict_copy(net,sample,f):
    ws,wr,q,_,u,goal = sample.x
    args = (ws,wr,q,f["base_start"],f["base_lift"],u,goal)
    return torch.cat([net.rollout(*x)["c_arr_hat"] for x in zip(*(t.split(3 if sample.jobs else 24)
                     for t in args),strict=True)])
