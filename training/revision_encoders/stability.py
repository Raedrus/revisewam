"""Train-session deletions and observed-grip substitutions on recorded starts."""
import csv
from collections import defaultdict

import torch

from .features import (ROOT,REPORT,OUT,check_parents,configure,grids,read,require,verify,vit,REPO)
from .fit import ordered,load_panel,inventory,named_hashes
from .evaluate import (COMMANDS,SETS,PARENTS,rack,other,archive,models,replay,neural,table)


def predict_kernel(gram,cross,y):
    # Center original Gram and test-to-train inner products by the retained training mean.
    col = gram.mean(0)
    train = gram-col-col[:,None]+col.mean()
    test = cross-col-cross.mean(1,keepdim=True)+col.mean()
    lam = .1*train.diag().mean().clamp_min(1e-15)
    eye = torch.eye(len(gram),dtype=gram.dtype)
    return y.mean(0)+test@torch.linalg.solve(train+lam*eye,y-y.mean(0))


def jackknife(train,sessions,keys,src,dst,y):
    groups = ["full",*sorted(set(sessions))]
    require(len(groups)==9,"Missing sessions")
    result = torch.empty(len(groups),len(keys),4)
    for key in sorted(set(keys)):
        ii = [i for i,t in enumerate(train) if t==key]
        jj = [j for j,t in enumerate(keys) if t==key]
        a,b = src[ii].flatten(1).double(),dst[jj].flatten(1).double()
        gram,cross = a@a.T,b@a.T
        for k,drop in enumerate(groups):
            keep = [i for i,u in enumerate(ii) if sessions[u]!=drop]
            require(len(keep)==(24 if k==0 else 21),"Incorrect deletion")
            result[k,jj] = predict_kernel(gram[keep][:,keep],cross[:,keep],y[ii][keep].double()).float()
    return groups,result


def audit_loss(entry,cohort,sample,ix,grid,results):
    f = replay(entry,sample)
    net = models(entry.teacher.seed,entry)["dino_early"]
    c = neural(net,grid,sample.x,f)
    for scene in ix:
        i = next(k for k,j in enumerate(sample.jobs) if j["scene_id"]==scene)
        j = sample.jobs[i]
        sl = slice(3*i,3*i+3)
        actual,pred = f["target"][sl],c[sl]
        nest = sample.nest[sl][:1].expand(3,-1,-1,-1)
        winners = [k for k,v in enumerate(j["status"]) if v=="seated"]
        require(len(winners)==1,"Needs sole winner")
        win = winners[0]
        codes = {"v3":f["forecast"][sl],"early":pred,"observed":actual}
        for a,cmd in enumerate(COMMANDS):
            copy = pred.clone()
            copy[a] = actual[a]
            codes[f"replace_{cmd}"] = copy
        for mode,z in codes.items():
            logits = entry.teacher.head(z,nest)
            weighted = logits.sigmoid()*f["transport"][sl]
            results.append(dict(scene=scene,cohort=cohort,seed=entry.teacher.seed,mode=mode,
                winner=COMMANDS[win],choice=COMMANDS[int(weighted.argmax())],
                margin=float(weighted[win]-max(x for k,x in enumerate(weighted) if k!=win)),
                minus12=float(weighted[0]),plus12=float(weighted[1]),plus32=float(weighted[2]),
                err_minus12=float((actual[0]-z[0]).norm()),err_plus12=float((actual[1]-z[1]).norm()),
                err_plus32=float((actual[2]-z[2]).norm())))


@torch.no_grad()
def run():
    configure("cuda")
    check_parents()
    verify(OUT,read(OUT/"fit.json"))
    verify(REPO,read(OUT/"protocol.json")["repo"])
    with (REPORT/"choices.csv").open() as file:
        choices = list(csv.DictReader(file))
    reference = {(r["scene"],int(r["seed"]),r["mode"]):int(r["choice"]) for r in choices}
    lost = defaultdict(set)
    for row in choices:
        if row["mode"]=="dino_early" and int(row["v3_hit"])>int(row["hit"]):
            lost[row["cohort"]].add(row["scene"])
    data = inventory()
    train = archive(data,"train")
    sessions = [r.session for r in ordered(data,"train")]
    study = {**{k:rack(k) for k in SETS},**{k:other(k) for k in PARENTS}}
    jobs = [(name,j) for name,b in study.items() for j in b.jobs]
    keys = [key for b in study.values() for key in b.keys]
    ws = torch.cat([b.x[0][::3] for b in study.values()])
    nest = torch.cat([b.nest for b in study.values()])
    src = torch.load(OUT/"train.pt",weights_only=True,map_location="cpu")
    nets = vit(),vit(False)
    require([named_hashes(n) for n in nets]==read(OUT/"features.json")["weights"],"Encoder changed")
    dst = {k:v.repeat_interleave(3,0) for k,v in grids(ws,nets).items() if k in ("rgb","dino")}
    out,diagnosis = [],[]
    for seed,entry in load_panel().items():
        y = entry.teacher.reader(train.wrist,train.fingers)
        fixture = entry.teacher.head.fixture(nest)
        p = torch.tensor([j["seeds"][str(seed)]["incumbent"]["transport"] for _,j in jobs])
        for mode,x in dst.items():
            groups,cs = jackknife(train.keys,sessions,keys,src[mode],x,y)
            for drop,c in zip(groups,cs,strict=True):
                scores = entry.teacher.head.scorer(c,fixture).reshape(-1,3).sigmoid()*p
                for (cohort,j),row in zip(jobs,scores,strict=True):
                    sid = j["scene_id"]
                    cmd = int(row.argmax())
                    expected = reference[sid,seed,mode]
                    if drop=="full":
                        require(COMMANDS[cmd]==expected,"Independent choice mismatch")
                    out.append(dict(mode=mode,seed=seed,omit=drop,cohort=cohort,scene=sid,choice=COMMANDS[cmd],
                        full=expected,hit=int(j["status"][cmd]=="seated"),v3_hit=int(j["status"][
                        COMMANDS.index(reference[sid,seed,"v3"])]=="seated")))
        offset = 0
        for name,b in study.items():
            if name in lost:
                audit_loss(entry,name,b,lost[name],dst["dino"][offset:offset+len(b.ids)],diagnosis)
            offset += len(b.ids)
        entry.assert_frozen()
        print("Recreated choices and eight deletions",seed,flush=True)
    table("deletions",out)
    table("failure",diagnosis)


if __name__=="__main__":
    run()
