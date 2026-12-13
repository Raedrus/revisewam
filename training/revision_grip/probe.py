"""Offline comparisons. New labels are never used to fit or normalize the probes."""
from statistics import fmean
import csv
import io
import json
import torch
from torch.nn import functional as F

from training.revision_discovery.data import read_hand, reviewed, inventory, image, checked_save
from training.revision_discovery.models import OldState, thumb
from training.revision_discovery.forecast import load_refit,verify_fit
from training.revision_discovery.fit import frozen
from training.revision_discovery import data as prior
from training.revision_stage2.predict import _arrival,load_panel
from training.revision_study.contracts import COMMANDS
from .study import Grip, REPORT, require, digest, read, verify, ROOT, enc

N = 224


def table(name,rows):
    s = io.StringIO()
    writer = csv.DictWriter(s,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/name,s.getvalue().encode())


def kernel(x,n):
    # Squared Euclidean distances to training rows only. Double precision matters for finger ticks.
    z = x.flatten(1).double()
    a = z[:n]
    d = (z.square().sum(1)[:,None]+a.square().sum(1)[None,:]-2*z@a.T).clamp_min(0)
    d[:n].fill_diagonal_(0)
    ds = d[:n][d[:n]>0]
    require(len(ds)>0,"Constant feature")
    scale = torch.quantile(ds,.5)
    return torch.exp(-d/scale)


def ridge(k,y):
    n = len(y)
    mu = y.double().mean()
    coef = torch.linalg.solve(k[:n]+.1*torch.eye(n,dtype=k.dtype),y.double()-mu)
    return (mu+k@coef).clamp(0,1)


def corrections(t,c,v,q):
    states = load_refit(t)
    n = states["norm"]
    cn = ((c-n["cm"])/n["cs"]).clamp(-6,6)
    vn = ((v-n["vm"])/n["vs"]).clamp(-6,6)
    result = {"v3":q}
    for arm in ("old","old_plus"):
        model = OldState(arm=="old_plus")
        model.load_state_dict(states[arm])
        q = q+model.eval().requires_grad_(False)(cn,vn)
        result[arm] = q
    return result


def history():
    meta = verify_fit()
    data = inventory()
    rows = [data.nests[k] for k in meta["train"]+meta["development"]]
    require(data.summary()["digest"]==meta["inventory"] and len(rows)==320 and
            all(r.split=="train" for r in rows[:N]) and all(r.split=="development" for r in rows[N:])
            and not {r.session for r in rows[:N]}&{r.session for r in rows[N:]},"Split drift")
    y,_,_ = reviewed(rows)
    hands = [read_hand(r.folder) for r in rows]
    crop = [image(r.folder/"prepickup-nest-crop.png") for r in rows]
    return rows,y,hands,crop


def raw_features(wrist,fingers,nest):
    net = enc.vit()
    finger = kernel(fingers,N)
    hand = {"wrist":(kernel(thumb(wrist),N)+finger)/2,
            "vit_hand":(kernel(enc.extract(net,wrist)[0],N)+finger)/2}
    dest = {"pixels":kernel(thumb(nest),N),"vit_nest":kernel(enc.extract(net,nest)[0],N)}
    return hand,dest


def brier(prob,y,rows):
    scores = (prob-y).square()
    sessions = sorted({r.session for r in rows})
    return fmean(float(scores[[r.session==s for r in rows]].mean()) for s in sessions)


def score_panel(name,s,prob,jobs,yhist,rows,prior_rows,fresh):
    prior_rows.append(dict(seed=s,method=name,brier=brier(prob[N:320],yhist[N:],rows[N:]),
        left_brier=brier(prob[N:320][[r.side=="left" for r in rows[N:]]],
                         yhist[N:][[r.side=="left" for r in rows[N:]]],[r for r in rows[N:] if r.side=="left"])))
    for j,p in zip(jobs,prob[320:].reshape(-1,3),strict=True):
        tr = torch.tensor(j["observed"][str(s)]["transport"])
        k = int((p*tr).argmax())
        i = int(p.argmax())
        fresh.append(dict(seed=s,layout=j["layout"],reset=j["reset"],scene=j["scene_id"],method=name,
            winning=" ".join(str(a) for a,v in zip(COMMANDS,j["status"]) if v=="seated"),
            choice=COMMANDS[k],raw=COMMANDS[i],hit=int(j["status"][k]=="seated"),
            raw_hit=int(j["status"][i]=="seated"),margin=float(p[0]-p[1]),
            minus12=float(p[0]),plus12=float(p[1]),plus32=float(p[2])))


def near_neighbor(features,labels,groups):
    d = torch.cdist(features.flatten(1).double(),features.flatten(1).double())
    result = []
    for i,g in enumerate(groups):
        peers = [k for k,h in enumerate(groups) if g!=h]
        own = [k for k in peers if labels[k]==labels[i]]
        other = [k for k in peers if labels[k]!=labels[i]]
        a,b = float(d[i,own].min()),float(d[i,other].min())
        result.append(dict(same=a,different=b,hit=1 if a<b else .5 if a==b else 0))
    return result


def inspect_codes(t,jobs,c,v,wrist,fingers,placements,neighbors,support,cross):
    hand = t.reader
    raw = hand.img_enc(wrist[320:])
    fk = hand.finger_enc(fingers[320:].flatten(1))
    joined = torch.cat((raw,fk),1)
    before = hand.proj[:-1](joined)
    torch.testing.assert_close(hand.proj[-1](before),c[320:],atol=1e-5,rtol=0)
    reps = dict(wrist=thumb(wrist[320:]),fingers=fingers[320:],image_embedding=raw,
                finger_embedding=fk,joined=joined,before_norm=before,code=c[320:])
    for layout in ("near","far","IO","OI"):
        ids = [3*i+a for i,j in enumerate(jobs) if j["layout"]==layout for a in range(2)]
        labels = [i%3 for i in ids]
        resets = [jobs[i//3]["reset"] for i in ids]
        for name,feat in reps.items():
            results = near_neighbor(feat[ids],labels,resets)
            for i,r in zip(ids,results,strict=True):
                neighbors.append(dict(layout=layout,seed=t.seed,feature=name,reset=jobs[i//3]["reset"],
                                      command=COMMANDS[i%3],**r))
    for i,j in enumerate(jobs):
        ix = [k for k,r in enumerate(placements[:N]) if r.side==j["side"]]
        a = 320+3*i
        h = c[a:a+3]
        meta = dict(seed=t.seed,reset=j["reset"],layout=j["layout"])
        for k,cmd in enumerate(COMMANDS):
            d = (c[ix]-h[k]).norm(dim=1)
            nearest = ix[int(d.argmin())]
            support.append(meta|dict(command=cmd,nearest=placements[nearest].trial_id,source=placements[nearest].source,
                        train_dist=float(d.min()),grip_pair_dist=float((h[0]-h[1]).norm())))
        swapped = [a+1,a,a+2]
        variants = {"original":h,"both":h[[1,0,2]],"wrist":hand(wrist[swapped],fingers[a:a+3]),
                    "finger":hand(wrist[a:a+3],fingers[swapped])}
        scorer = t.head.scorer
        for m,z in enumerate(jobs):
            if z["reset"]!=j["reset"] or z["side"]!=j["side"]:
                continue
            vv = v[320+3*m:323+3*m]
            for mode,cc in variants.items():
                compat = scorer.c_proj(cc)*scorer.v_proj(vv)
                direct = compat.sum(1)/(compat.shape[-1]**.5)
                mlp = scorer.net(torch.cat([cc,vv,compat],1)).flatten()
                logits = scorer(cc,vv).flatten()
                torch.testing.assert_close(logits,direct+mlp)
                cross.append(meta|dict(nest=z["layout"],swap=mode,minus12=float(logits[0]),
                    plus12=float(logits[1]),plus32=float(logits[2]),margin=float(logits[0]-logits[1]),
                    direct=float(direct[0]-direct[1]),nonlinear=float(mlp[0]-mlp[1]),
                    top=COMMANDS[int(logits.argmax())]))


@torch.no_grad()
def run():
    enc.configure("cuda")
    study = Grip()
    out = study.out
    study.choices(study.plan())
    verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    require(digest(REPORT/"probes.md")==digest(ROOT/"plans/revision-grip-probes.md"),"Probe plan drift")
    jobs = sorted(read(out/"results/rows.json"),key=lambda j:(j["reset"],j["layout"]))
    require(all(j["observed"] for j in jobs),"Missing arrival")
    rows,y,hands,crops = history()
    for j in jobs:
        for cmd in COMMANDS:
            hands.append(_arrival(out/"trials"/j["branches"][str(cmd)]))
            crops.append(image(study.start(j)/"prepickup-nest-crop.png"))
    wrist = torch.stack([h.wrist for h in hands])
    fingers = torch.stack([h.fingers for h in hands])
    nest = torch.stack(crops)
    hk,vk = raw_features(wrist,fingers,nest)
    baseline,fresh,neighbors,support,cross = [],[],[],[],[]
    for s,e in load_panel().items():
        t = e.teacher
        c,v,q = frozen(t,wrist,fingers,nest)
        for i,j in enumerate(jobs):
            rec = j["observed"][str(s)]
            sl = slice(320+3*i,323+3*i)
            torch.testing.assert_close(c[sl],torch.tensor(rec["code"]),atol=1e-5,rtol=0)
            torch.testing.assert_close(q[sl],torch.tensor(rec["logits"]),atol=2e-5,rtol=0)
        inspect_codes(t,jobs,c,v,wrist,fingers,rows,neighbors,support,cross)
        preds = corrections(t,c,v,q)
        parent = read(prior.OUT/f"seed-{s}/refit/predictions.json")
        for name,logits in preds.items():
            torch.testing.assert_close(logits[N:320],torch.tensor(parent["logits"]["keep" if name=="v3" else name]),atol=3e-5,rtol=0)
            score_panel(name,s,logits.sigmoid(),jobs,y,rows,baseline,fresh)
        for h,a in ({"code":kernel(c,N)}|hk).items():
            for z,b in ({"fixture":kernel(v,N)}|vk).items():
                score_panel(h+"_"+z,s,ridge(a*b,y[:N]),jobs,y,rows,baseline,fresh)
        e.assert_frozen()
    for name,records in (("history",baseline),("diagnostics",fresh),("neighbors",neighbors),
                         ("support",support),("substitutions",cross)):
        table(name+".csv",records)
    print("Verified historical readouts and scored",len(fresh),"diagnostic choices")


if __name__=="__main__":
    run()
