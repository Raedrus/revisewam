"""Fixed evaluation over previously recorded starts. No updates or new actions."""
import csv
import io
import json
from statistics import mean

import torch

from training.revision_study.contracts import COMMANDS, command, load_start
from training.revision_discovery.data import checked_save
from training.revision_internals.control import PARENTS, prior, Study
from training.revision_internals.trace import SETS, archive, rack, replay, Sample
from training.revision_internals.evaluate import metric, decode
from training.revision_internals.fit import model as legacy_model
from .features import (OUT, ROOT, REPORT, PARENT, PREV, REPO, configure, check_parents,
                       read, require, verify, vit, grids)
from .fit import ARMS, GridGrip, inventory, load_panel, named_hashes

LINEAR = ("rgb","dino","random","mean","cls")
CANDIDATES = (*LINEAR,*ARMS)


def table(name,rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/(name+".csv"),stream.getvalue().encode())


def other(name):
    study = Study(name)
    jobs,ws,nests,wrist,fingers = prior(name)
    xs,ids,keys = [],[],[]
    for j in jobs:
        folder = study.start(j)
        a = load_start(folder,j["carry_goal_pose"],folder)
        for cmd in COMMANDS:
            xs.append((a.ws_pickup,a.wr_start,a.q_start,a.tip_start,command(cmd),a.carry_goal))
            ids.append(j["branches"][str(cmd)])
            keys.append((cmd,j["side"]))
    x = [torch.stack(v) for v in zip(*xs,strict=True)]
    for i in (0,1):
        x[i] = x[i].contiguous(memory_format=torch.channels_last)
    require(torch.equal(ws,x[0][::3]),"Input changed")
    nest = nests.repeat_interleave(3,0).contiguous(memory_format=torch.channels_last)
    return Sample(tuple(x),wrist,fingers,ids,keys,[],jobs,nest)


def models(seed,entry):
    result = {}
    for arm in (*ARMS,"standard"):
        path = PREV if arm=="standard" else OUT
        ck = torch.load(path/f"{seed}-{arm}.pt",weights_only=True,map_location="cpu")
        require(ck["seed"]==seed and ck["teacher"]==entry.teacher.digest and
                ck.get("arm",ck.get("mode"))==arm,"Endpoint mismatch")
        net = legacy_model(arm) if arm=="standard" else GridGrip(arm)
        net.load_state_dict(ck["weights"])
        require(named_hashes(net)==read(path/f"{seed}-{arm}.json")["final"],"Changed endpoint")
        result[arm] = net.eval().requires_grad_(False)
    return result


def neural(net,grid,x,f):
    _,wr,q,_,u,goal = x
    inputs = (grid,wr,q,f["base_start"],f["base_lift"],u,goal)
    return torch.cat([net(*args)["c_arr_hat"] for args in zip(*(v.split(18) for v in inputs),strict=True)])


def exchange(x):
    require(len(x)%6==0,"Incomplete pairs")
    return x.reshape(-1,2,3,*x.shape[1:]).flip(1).reshape_as(x)


def assess(tag,sample,f,outputs,entry,reference,rows,metrics):
    # Use one shared nest encoding per scene and the original transport scores.
    if sample.jobs:
        v = torch.cat([entry.teacher.head.fixture(sample.nest[i:i+1].expand(3,-1,-1,-1))
                       for i in range(0,len(sample.ids),3)])
    for mode,c in outputs.items():
        checks = dict(hits=0,gains=0,lost=0,available=0)
        if sample.jobs:
            logits = entry.teacher.head.scorer(c,v).flatten()
            torch.testing.assert_close(entry.teacher.head.scorer(f["forecast"],v).flatten(),
                torch.tensor([l for j in sample.jobs for l in j["seeds"][str(entry.teacher.seed)]["incumbent"]["logits"]]),
                rtol=0,atol=2e-5)
            scores = (logits.sigmoid()*f["transport"]).reshape(-1,3)
            for j,values in zip(sample.jobs,scores,strict=True):
                base = j["seeds"][str(entry.teacher.seed)]["incumbent"]["choices"]["weighted"]
                ix = int(values.argmax())
                chosen = COMMANDS[ix]
                if mode=="rgb":
                    require(chosen==reference[entry.teacher.seed,j["scene_id"]],"RGB baseline drift")
                if mode=="v3":
                    require(base==chosen,"v3 winner drift")
                hit = int(j["status"][ix]=="seated")
                old = int(j["status"][COMMANDS.index(base)]=="seated")
                opp = int("seated" in j["status"])
                checks["hits"] += hit
                checks["gains"] += int(hit>old)
                checks["lost"] += int(hit<old)
                checks["available"] += opp
                rows.append(tag|dict(mode=mode,scene=j["scene_id"],reset=j["reset"],side=j["side"],
                    lip=j["lip"],body=j.get("body_mm",""),original=base,choice=chosen,hit=hit,
                    v3_hit=old,available=opp,minus12=float(values[0]),plus12=float(values[1]),plus32=float(values[2])))
        metrics.append(tag|dict(mode=mode,starts=len(sample.jobs))|checks|metric(f["target"],c,sample.pairs))


def decide(metrics):
    index = {(r["cohort"],r["seed"],r["mode"]):r for r in metrics}
    def seq(k,a,col="hits"):
        return [index[k,i,a][col] for i in range(3)]
    results = {}
    for m in CANDIDATES[1:]:
        criteria = {k:all(a>=b for a,b in zip(seq(k,m),seq(k,"rgb"))) for k in SETS}
        criteria["lost"] = not any(r["lost"] for r in metrics if r["mode"]==m)
        criteria["transfer"] = sum(a<b for a,b in zip(seq("alignment",m,"delta_error"),
                                              seq("alignment","rgb","delta_error")))>=2
        criteria["archive"] = mean(seq("development",m,"mse"))<=1.1*mean(seq("development","rgb","mse"))
        results[m] = dict(checks=criteria,follow_up=all(criteria.values()))
    spatial = {}
    for family in ("rgb","dino"):
        late,early = family+"_spatial",family+"_early"
        win = [a>b and r>=s for a,b,r,s in zip(seq("alignment",late),seq("alignment",early),
                                                 seq("right",late),seq("right",early))]
        spatial[family] = dict(increased=win,repeat=sum(win)>=2)
    return dict(alternatives=results,spatial=spatial)


@torch.no_grad()
def run():
    configure("cuda")
    check_parents()
    verify(OUT,read(OUT/"fit.json"))
    plan = read(OUT/"protocol.json")
    verify(ROOT,plan["sources"])
    verify(REPO,plan["repo"])
    data = inventory()
    train = archive(data,"train")
    require(train.ids==plan["order"] and data.summary()["digest"]==plan["inventory"],"Membership")
    nets = vit(),vit(False)
    frozen = read(OUT/"features.json")["weights"]
    require(frozen==[named_hashes(n) for n in nets],"Different ViT")
    src = torch.load(OUT/"train.pt",map_location="cpu",weights_only=True)
    for name,values in grids(train.x[0],nets).items():
        require(torch.equal(values,src[name]),"Training features changed")
    samples = {"development":archive(data,"development"),**{k:rack(k) for k in SETS},
               **{k:other(k) for k in PARENTS}}
    ids = train.ids+[i for sample in samples.values() for i in sample.ids]
    require(len(ids)==len(set(ids))==432,"Overlapping or incomplete recordings")
    with (PARENT/"controls.csv").open() as file:
        ref = {(int(r["seed"]),r["scene"]):int(r["choice"]) for r in csv.DictReader(file) if r["mode"]=="rgb16"}
    require(len(ref)==252,"Missing parent comparison")
    cache = {}
    for key,b in samples.items():
        ws = b.x[0]
        if b.jobs:
            require(torch.equal(ws[::3].repeat_interleave(3,0),ws),"Unshared scene")
            cache[key] = {k:a.repeat_interleave(3,0) for k,a in grids(ws[::3],nets).items()}
        else:
            cache[key] = grids(ws,nets)
    print("Inputs and cached training features verified",flush=True)
    metrics,rows = [],[]
    for s,entry in load_panel().items():
        targets = entry.teacher.reader(train.wrist,train.fingers)
        endpoints = models(s,entry)
        for cohort,b in samples.items():
            f = replay(entry,b)
            x = cache[cohort]
            outputs = {"v3":f["forecast"],"standard":neural(endpoints["standard"],b.x[0],b.x,f)}
            for k in LINEAR:
                outputs[k] = decode(train.keys,b.keys,src[k].flatten(1),targets,x[k].flatten(1))
            for k in ARMS:
                outputs[k] = neural(endpoints[k],x[k.split("_")[0]],b.x,f)
            if cohort=="alignment":
                for k in LINEAR:
                    outputs[k+"_swap"] = exchange(outputs[k])
                for k in ARMS:
                    outputs[k+"_swap"] = neural(endpoints[k],exchange(x[k.split("_")[0]]),b.x,f)
            assess(dict(seed=s,cohort=cohort),b,f,outputs,entry,ref,rows,metrics)
            print(s,cohort,[(r["mode"],r["hits"],round(r["mse"],4)) for r in metrics[-len(outputs):]
                            if not r["mode"].endswith("_swap")],flush=True)
        entry.assert_frozen()
    require(frozen==[named_hashes(n) for n in nets],"Changed ViT")
    table("metrics",metrics)
    table("choices",rows)
    checked_save(REPORT/"decision.json",(json.dumps(decide(metrics),sort_keys=True,indent=2)+"\n").encode())


if __name__=="__main__":
    run()
