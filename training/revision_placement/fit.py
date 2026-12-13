"""Independent offline corrections. Only visual reviews supervise the new weights."""
import io
from collections import Counter
import torch
from torch.nn import functional as F

from training.revision_discovery.data import inventory,reviewed,grouped_pairs,read_hand,image
from training.revision_discovery.fit import frozen
from training.revision_discovery.models import OldState, Interaction, normalize, thumb, train_steps, supervised
from training.revision_discovery.forecast import verify_fit
from training.revision_stage2.predict import _arrival,load_panel
from training.revision_study.fit import configure
from .collect import OUT,ROOT,PLAN,CODE,REPORT,load,read,verify,require,digest,seal,write,publish

EXPERIMENT = ROOT/"plans/revision-placement-fit.md"
ARMS = ("scorer","capacity","joint","generic")


def review_labels():
    base = OUT/"train/scoring"
    verify(base,read(base/"blind-review-input.json"))
    receipt = read(base/"review-receipt.json")
    verify(base,{"blind-review/labels.txt":receipt["review_sha256"],
                 "blind-review-key.json":receipt["key_sha256"]})
    verify(base/"blind-review",receipt["panel_sha256"])
    ids = read(base/"blind-review-key.json")
    labels = (base/"blind-review/labels.txt").read_text().splitlines()
    require(len(ids)==len(set(ids))==len(labels)==48,"Incomplete review")
    result = {}
    for i,(tid,line) in enumerate(zip(ids,labels,strict=True),start=1):
        number,status,_ = line.split(maxsplit=2)
        require(i==int(number) and read(OUT/"train/trials"/tid/"labels.json")=={"visual_seat":status},
                "Label drift")
        result[tid] = {"seated":1,"missed":0,"unknown":None}[status]
    return result


def records():
    _,jobs = load("train")
    verify(OUT/"train",read(OUT/"train/closed.json"))
    labels = review_labels()
    result = []
    for j in jobs:
        for h in j["order"]:
            tid = j["branches"][str(h)]
            ok = read(OUT/"train/audit/trials"/tid/"outcomes.json")["arrived"]
            if ok and labels[tid] is not None:
                result.append((j,h,tid,labels[tid]))
    repeats = 0
    for b in range(6):
        pair = [y for j,h,_,y in result if j["reset"]==b and j["fixture"]=="B" and h in (-21,2)]
        repeats += sorted(pair)==[0,1]
    require(len(result)>=44 and repeats>=4,"Insufficient observed practice")
    return result


def data_for_fit():
    meta = verify_fit()
    data = inventory()
    original = [data.nests[k] for k in meta["train"]]
    require(len(original)==224 and all(r.split=="train" for r in original),"Wrong original split")
    y,keys,_ = reviewed(original)
    hands = [read_hand(r.folder) for r in original]
    nests = [image(r.folder/"prepickup-nest-crop.png") for r in original]
    new = records()
    for j,h,tid,_ in new:
        hands.append(_arrival(OUT/"train/trials"/tid))
        nests.append(image(OUT/"train/starts"/j["scene_id"]/"prepickup-nest-crop.png"))
        keys.append((j["session_id"],j["scene_id"],h))
    y = torch.cat([y,torch.tensor([label for _,_,_,label in new],dtype=y.dtype)])
    return (torch.stack([h.wrist for h in hands]),torch.stack([h.fingers for h in hands]),
            torch.stack(nests),y,keys,new)


def tensors(c,v,w,f,ix=None,stats=None):
    values = {}
    if stats is None:
        stats = {}
        require(ix is not None,"Missing fit rows")
        for name,t,floor in (("c",c,.02),("v",v,.02),("w",thumb(w),.04),("f",f,.00005)):
            _,mu,scale = normalize(t,ix,floor)
            stats[name]=(mu,scale)
    for name,t in (("c",c),("v",v),("w",thumb(w)),("f",f)):
        mu,scale = stats[name]
        values[name]=((t-mu)/scale).clamp(-6,6)
    return values,stats


def module(arm):
    if arm in ("scorer","capacity"):
        return OldState(arm=="capacity")
    return Interaction(arm+"_1")


def evaluate(states,x,q):
    models = {}
    for arm in ARMS:
        m = module(arm)
        m.load_state_dict(states[arm])
        models[arm]=m.eval().requires_grad_(False)
    c,v = x["c"],x["v"]
    score = q+models["scorer"](c,v)
    z = dict(v3=q,scorer=score,capacity=score+models["capacity"](c,v),removed=score)
    for name in ("joint","generic"):
        m = models[name]
        h = m.measure(x["w"],x["f"])
        z[name] = score+m.term(h,v)
        if name=="joint":
            z["constant"] = score+m.term(states["mean"].expand_as(h),v)
    return z


def train(seed,c,v,q,w,f,y,keys,new,fold):
    fit = [i for i,(j,*_) in enumerate(new,224) if fold is None or j["reset"]//2!=fold]
    held = [i for i in range(224,len(y)) if i not in fit]
    require(not {keys[i][0] for i in fit}&{keys[i][0] for i in held},"Session overlap")
    pools = [list(range(224)),fit]
    ix = torch.tensor(pools[0]+fit)
    pairs = [torch.tensor(grouped_pairs([keys[i] for i in p],y[p]),dtype=torch.long) for p in pools]
    x,stats = tensors(c,v,w,f,ix)
    def obj(z):
        return .5*sum(supervised(z[p],y[p],k) for p,k in zip(pools,pairs,strict=True))
    states = {"norm":stats}
    logs = {}
    for arm in ARMS:
        torch.manual_seed(92000+seed)
        m = module(arm)
        if arm in ("scorer","capacity"):
            parent = q if arm=="scorer" else corrected
            def loss():
                return obj(parent+m(x["c"],x["v"]))
        else:
            bright = (x["w"]+.01/stats["w"][1]).clamp(-6,6)
            def loss():
                h = m.measure(x["w"],x["f"])
                h2 = m.measure(bright[ix],x["f"][ix])
                return obj(corrected+m.term(h,x["v"]))+.1*(h[ix]-h2).square().mean()
        trace = train_steps(m,loss,steps=160)
        if arm=="scorer":
            corrected = q+m(x["c"],x["v"])
        if arm=="joint":
            states["mean"] = m.measure(x["w"][ix],x["f"][ix]).mean(0)
        states[arm] = m.state_dict()
        logs[arm] = dict(params=sum(p.numel() for p in m.parameters()),loss=trace)
    pred = evaluate(states,x,q)
    require(all(torch.isfinite(z).all() for z in pred.values()),"Nonfinite score")
    return states,dict(seed=seed,fold=fold,fit=[new[i-224][2] for i in fit],
        held=[new[i-224][2] for i in held],pairs=[len(p) for p in pairs],logs=logs,
        held_logits={k:t[held].tolist() for k,t in pred.items()})


def run():
    configure("cpu")
    w,f,nest,y,keys,new=data_for_fit()
    paths = [CODE/"fit.py",CODE/"review.py",EXPERIMENT,ROOT/"training/revision_discovery/models.py",
             ROOT/"training/revision_discovery/fit.py",ROOT/"training/revision_grip/probe.py"]
    write(OUT/"fit-plan.json",dict(sources=seal(ROOT,[p.relative_to(ROOT) for p in paths]),
          practice=[tid for _,_,tid,_ in new],labels=review_labels(),
          protocol=digest(OUT/"lock.json"),review=digest(OUT/"train/scoring/review-receipt.json")))
    for s,e in load_panel().items():
        c,v,q = frozen(e.teacher,w,f,nest)
        for fold in (0,1,2,None):
            states,log = train(s,c,v,q,w,f,y,keys,new,fold)
            name = f"seed-{s}-"+("full" if fold is None else f"fold-{fold}")
            buf = io.BytesIO()
            torch.save(dict(teacher=e.teacher.digest,seed=s,states=states),buf)
            publish(OUT/f"models/{name}.pt",buf.getvalue())
            write(OUT/f"models/{name}.json",log)
            print(name,len(log["fit"]),len(log["held"]),flush=True)
        e.assert_frozen()
    write(OUT/"fit.json",seal(OUT,["fit-plan.json","train/closed.json","train/scoring/review-receipt.json",
          *sorted(p.relative_to(OUT) for p in (OUT/"models").iterdir())]))


if __name__=="__main__":
    run()
