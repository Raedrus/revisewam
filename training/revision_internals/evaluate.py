"""Reproduce development forecasts and compare fixed readouts without rack fitting."""
import csv
import io
import json
import torch
from torch.nn import functional as F
from training.revision_discovery.data import checked_save
from training.revision_study.contracts import COMMANDS
from .fit import (ROOT, REPORT, OUT, configure, read, verify, require, inventory, load_panel,
                  MODES, digest)
from .trace import SETS, archive, rack, replay, swap, alternatives, predict_copy


def save(name,rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/(name+".csv"),buf.getvalue().encode())


def ridge(x,y,z):
    # One total variance unit per representation. Dual form also covers wide maps.
    a,b = x.double(),z.double()
    mean = a.mean(0)
    a,b = a-mean,b-mean
    scale = a.square().sum(1).mean().clamp_min(1e-15)
    y = y.double()
    coef = torch.linalg.solve(a@a.T/scale+.1*torch.eye(len(a),dtype=a.dtype),y-y.mean(0))
    return (y.mean(0)+(b@a.T/scale)@coef).float()


def decode(train,test,x,y,z):
    pred = torch.empty((len(test),4))
    for key in sorted(set(test)):
        i = [k for k,row in enumerate(train) if row==key]
        j = [k for k,row in enumerate(test) if row==key]
        require(len(i)==24,"Missing archive cell")
        pred[j] = ridge(x[i],y[i],z[j])
    return pred


def diff(x,pairs):
    a,b = zip(*pairs)
    return x[list(a)]-x[list(b)]


def metric(actual,pred,pairs):
    require(actual.shape==pred.shape and torch.isfinite(pred).all(),"Incomplete readout")
    out = dict(mse=(pred-actual).square().mean().item(),delta_error=None,projection=None,
               predicted_change=None,observed_change=None)
    if pairs:
        y,p = diff(actual,pairs),diff(pred,pairs)
        denom = y.square().sum()
        require(denom>0,"No measurable contrast")
        out.update(delta_error=float((p-y).square().sum()/denom),projection=float((p*y).sum()/denom),
                   predicted_change=float(p.norm(dim=1).mean()),observed_change=float(y.norm(dim=1).mean()))
    return out


def direction(train,sample,x,z):
    # Cross-reset directional consistency, independent of target or classifier.
    src,dst = diff(x,train.pairs),diff(z,sample.pairs)
    old = [train.keys[i] for i,_ in train.pairs]
    new = [sample.keys[i] for i,_ in sample.pairs]
    within,cross,ratio = [],[],[]
    for key in sorted(set(new)):
        a,b = src[[k for k,v in enumerate(old) if v==key]],dst[[k for k,v in enumerate(new) if v==key]]
        aa,bb = F.normalize(a),F.normalize(b)
        dots = bb@bb.T
        within.append(dots[~torch.eye(len(b),dtype=torch.bool)].mean())
        cross.append((bb@aa.T).mean())
        ratio.append(b.norm(dim=1).mean()/a.norm(dim=1).mean().clamp_min(1e-10))
    return dict(within=float(torch.stack(within).mean()),archive_cos=float(torch.stack(cross).mean()),
                response_ratio=float(torch.stack(ratio).mean()))


def decisions(entry,sample,f,c,mode,cohort,rows):
    if not sample.jobs:
        return None
    n = 0
    for i,j in enumerate(sample.jobs):
        idx = slice(i*3,i*3+3)
        nest = sample.nest[idx][:1].expand(3,-1,-1,-1)
        logit = entry.teacher.head(c[idx],nest)
        values = f["transport"][idx]*logit.sigmoid()
        pick = int(values.argmax())
        hit = j["status"][pick]=="seated"
        if mode=="v3":
            require(COMMANDS[pick]==j["seeds"][str(entry.teacher.seed)]["incumbent"]["choices"]["weighted"],
                    "Choice changed")
        rows.append(dict(cohort=cohort,scene=j["scene_id"],reset=j["reset"],body=j["body_mm"],
                         seed=entry.teacher.seed,mode=mode,choice=COMMANDS[pick],seated=int(hit),
                         available=int("seated" in j["status"]),minus12=float(values[0]),
                         plus12=float(values[1]),plus32=float(values[2])))
        n += int(hit)
    return n


def cross_score(entry,sample,f):
    i,j = (list(v) for v in zip(*sample.pairs))
    q = entry.teacher.head
    a,b = sample.nest[i],sample.nest[j]
    c,d = f["forecast"][i],f["forecast"][j]
    u,v = f["target"][i],f["target"][j]
    def change(x,y):
        return float((x-y).abs().mean())
    return dict(fixture_only=change(q(c,a),q(c,b)),forecast_only=change(q(c,a),q(d,a)),
                measured_only=change(q(u,a),q(v,a)),both=change(q(c,a),q(d,b)))


def leads(metrics):
    m = {(r["mode"],r["cohort"],r["seed"]):r for r in metrics}
    results = {}
    for mode in MODES[1:]:
        def values(arm,cohort,key):
            return [m[arm,cohort,i][key] for i in range(3)]
        def counts(arm,cohort):
            return values(arm,cohort,"hits")
        gates = {}
        for metric_name in ("delta_error","hits"):
            a,b = [values(k,"alignment",metric_name) for k in (mode,"standard")]
            gates[metric_name] = sum(x<y if metric_name=="delta_error" else x>y for x,y in zip(a,b))>=2
        for k in ("right","local"):
            gates[k] = all(x>=y for x,y in zip(counts(mode,k),counts("standard",k)))
        gates["development"] = sum(values(mode,"development","mse"))<=1.1*sum(values("standard","development","mse"))
        results[mode] = dict(checks=gates,passed=all(gates.values()))
    return results


@torch.no_grad()
def run():
    configure("cpu")
    verify(OUT,read(OUT/"fit.json"))
    protocol = read(OUT/"fit-plan.json")
    verify(ROOT,protocol["sources"])
    data = inventory()
    require(data.summary()["digest"]==protocol["inventory"],"Inventory drift")
    panel = load_panel()
    train = archive(data,"train")
    require(train.ids==protocol["train"],"Training rows drifted")
    sets = {"development":archive(data,"development"),**{k:rack(k) for k in SETS}}
    ids = [i for h in [train,*sets.values()] for i in h.ids]
    require(len(ids)==len(set(ids))==306,"Overlap or missing ID")
    probes,metrics,swaps,scores,choices,details = [],[],[],[],[],[]
    print("Verified all inputs",flush=True)
    for s,e in panel.items():
        source = replay(e,train)
        copies = dict(alternatives(e))
        for name,sample in sets.items():
            f = replay(e,sample)
            tag = dict(seed=s,cohort=name)
            if sample.pairs:
                for layer,x in source.items():
                    if layer in ("target","transport"):
                        continue
                    pred = decode(train.keys,sample.keys,x,source["target"],f[layer])
                    probes.append(tag|dict(layer=layer,width=x.shape[1])|metric(f["target"],pred,sample.pairs)
                                  |direction(train,sample,x,f[layer]))
                probes.append(tag|dict(layer="measured",width=4)|metric(f["target"],f["target"],sample.pairs)
                              |direction(train,sample,source["target"],f["target"]))
                for path,delta in swap(e,sample,f).items():
                    swaps.append(tag|dict(path=path,mean_change=float(delta.norm(dim=1).mean())))
                if sample.jobs:
                    scores.append(tag|cross_score(e,sample,f))
            runs = {"v3":f["forecast"],"observed":f["target"]}
            runs.update({k:predict_copy(net,sample,f) for k,net in copies.items()})
            runs["command_goal"] = decode(train.keys,sample.keys,torch.zeros(len(train.ids),1),
                                            source["target"],torch.zeros(len(sample.ids),1))
            for mode,c in runs.items():
                count = decisions(e,sample,f,c,mode,name,choices)
                result = tag|dict(mode=mode,hits=count,starts=len(sample.jobs))|metric(f["target"],c,sample.pairs)
                metrics.append(result)
                if sample.pairs:
                    for (i,j),p,y in zip(sample.pairs,diff(c,sample.pairs),diff(f["target"],sample.pairs),strict=True):
                        details.append(tag|dict(mode=mode,trial_a=sample.ids[i],trial_b=sample.ids[j],
                            command=sample.keys[i][0],goal=sample.keys[i][1],pred_norm=float(p.norm()),
                            actual_norm=float(y.norm()),error_sq=float((p-y).square().sum()),inner=float(p@y)))
            print(s,name,[(r["mode"],r["hits"],round(r["mse"],4)) for r in metrics[-len(runs):]],flush=True)
        e.assert_frozen()
    for key,rows in [("layers",probes),("forecasts",metrics),("paths",swaps),("scorer",scores),
                     ("choices",choices),("pairs",details)]:
        save(key,rows)
    checked_save(REPORT/"lead.json",(json.dumps(leads(metrics),sort_keys=True,indent=2)+"\n").encode())


if __name__=="__main__":
    run()
