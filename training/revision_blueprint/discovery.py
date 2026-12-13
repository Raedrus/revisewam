"""Grouped comparison on reviewed images. All learned changes are isolated residuals."""
from collections import Counter
from statistics import fmean

import torch
from torch import nn
from torch.nn import functional as F

from training.revision_discovery import data
from training.revision_discovery.fit import frozen
from training.revision_discovery.models import OldState, normalize, supervised, train_steps
from training.revision_discovery.forecast import verify_fit
from training.revision_sliding.fit import inputs
from training.revision_encoders.features import extract
from .branches import FixtureRegions, regions
from .repeat import require

READERS = tuple(f"{kind}_{width}" for width in (1,2) for kind in ("wrist","finger","joint"))
CONTROLS = ("keep","old","wide","fixed","attention","attention_pair")
ARMS = (*CONTROLS,"generic_1","generic_2",*READERS)


class HandDetail(nn.Module):
    """A nest-independent arrival measurement and a separate fixture interaction."""
    def __init__(self, name):
        super().__init__()
        self.mode, width = name.split("_")
        self.width = int(width)
        require(name in ARMS and self.mode in ("wrist","finger","joint","generic"), "Unknown reader")
        self.weight = nn.Parameter(torch.zeros(16)) if self.mode in ("wrist","joint") else None
        self.measurement = nn.Sequential(nn.Linear(384+12,16),nn.SiLU(),nn.Linear(16,self.width))
        self.interaction = nn.Sequential(nn.Linear(32,16),nn.SiLU(),nn.Linear(16,self.width))

    def measure(self, patches, fingers):
        require(patches.shape==(len(fingers),16,384) and fingers.shape[1:]==(4,3), "Arrival shape")
        if self.mode=="finger":
            view = torch.zeros_like(patches[:,0])
        elif self.weight is None:
            view = patches.mean(1)
        else:
            view = (patches*self.weight.softmax(0)[None,:,None]).sum(1)
        f = torch.zeros_like(fingers) if self.mode=="wrist" else fingers
        return self.measurement(torch.cat((view,f.flatten(1)),1))

    def term(self, reading, v):
        require(reading.shape==(len(v),self.width), "Reading width")
        return (self.interaction(v)*reading).sum(1)


def wrist(net, x):
    grid = extract(net,x)[0]
    return F.avg_pool2d(grid,4).flatten(2).transpose(1,2).contiguous()


def placement(net, inv):
    # The original 224 and 36 sliding labels were assigned by blind RGB review.
    w,f,n,y,keys,new = inputs()
    meta = verify_fit()
    train = [inv.nests[i] for i in meta["train"]]
    dev = [inv.nests[i] for i in meta["development"]]
    require(len(train)==224 and len(new)==36 and len(dev)==96, "Placement coverage")
    require(all(r.split=="development" for r in dev), "Wrong evaluation split")
    hands = [data.read_hand(r.folder) for r in dev]
    w = torch.cat((w,torch.stack([h.wrist for h in hands])))
    f = torch.cat((f,torch.stack([h.fingers for h in hands])))
    n = torch.cat((n,torch.stack([data.image(r.folder/"prepickup-nest-crop.png") for r in dev])))
    dy,dk,_ = data.reviewed(dev)
    y = torch.cat((y,dy))
    keys = list(keys)+list(dk)
    sessions = [k[0] for k in keys]
    ids = meta["train"]+[r[2] for r in new]+meta["development"]
    folds = torch.tensor([*data.folds(train).tolist(),*[i//3%4 for i in range(36)],*[-1]*96])
    require(len(set(ids))==356 and len(set(sessions[:260]))==40, "Unexpected sessions")
    for fold in range(4):
        fit = {s for s,b in zip(sessions,folds.tolist()) if b>=0 and b!=fold}
        held = {s for s,b in zip(sessions,folds.tolist()) if b in (fold,-1)}
        require(not fit&held, "Session overlap")
    return dict(w=w,f=f,n=n,y=y,keys=keys,sessions=sessions,ids=ids,folds=folds,
                hand=wrist(net,w),bright=wrist(net,(w+.01).clamp_max(1)),
                tokens=regions(extract(net,n)[0]))


def prepare(batch, teacher):
    c,v,q = frozen(teacher,batch["w"],batch["f"],batch["n"])
    return dict(c=c,v=v,q=q,f=batch["f"],hand=batch["hand"],
                bright=batch["bright"],tokens=batch["tokens"])


def scale(x, stats, k):
    mu,sd = stats[k]
    return ((x-mu)/sd).clamp(-6,6)


def make(arm):
    if arm in ("old","wide"):
        return OldState(arm=="wide")
    if arm in ("fixed","attention","attention_pair"):
        return FixtureRegions(arm.split("_")[0])
    return HandDetail(arm)


def restore(state):
    result = {}
    for name,weights in state["weights"].items():
        model = make(name)
        model.load_state_dict(weights, strict=True)
        result[name] = model.eval().requires_grad_(False)
    return result


def run_fold(seed, batch, raw, held_fold):
    folds = batch["folds"]
    fit = ((folds>=0)&(folds!=held_fold)).nonzero().flatten()
    held = (folds==held_fold).nonzero().flatten()
    require(not set(fit.tolist()) & set(held.tolist()) and max(fit.tolist())<260, "Fit membership")
    y = batch["y"]
    stats,x = {},{}
    for k,floor in (("c",.02),("v",.02),("hand",.04),("f",.00005),("tokens",.04)):
        x[k],mu,sd = normalize(raw[k],fit,floor)
        stats[k] = (mu,sd)
    x["bright"] = scale(raw["bright"],stats,"hand")
    # Session, fixture grouping and preparation keys identify legitimate training
    # pairs only. None is a feature. No pairs span sessions or validation folds.
    pairs = torch.tensor(data.grouped_pairs([batch["keys"][i] for i in fit.tolist()],y[fit]),
                         dtype=torch.long).reshape(-1,2)
    train = {k:v[fit] for k,v in x.items()}
    scores = {"keep":raw["q"]}
    weights, logs, drift = {},{},{}
    for name in ARMS[1:]:
        torch.manual_seed(82500+seed)
        net = make(name)
        parent = scores["keep" if name=="old" else "old"]
        def forward(z):
            if name in ("old","wide"):
                return net(z["c"],z["v"]), None
            if isinstance(net,FixtureRegions):
                return net(z["c"],z["tokens"]), None
            reading = net.measure(z["hand"],z["f"])
            return net.term(reading,z["v"]), reading
        def objective():
            delta,reading = forward(train)
            logits = parent[fit]+delta
            loss = (F.binary_cross_entropy_with_logits(logits,y[fit]) if name in ("fixed","attention")
                    else supervised(logits,y[fit],pairs))
            if reading is not None:
                changed = net.measure(train["bright"],train["f"])
                loss = loss+.1*(reading-changed).square().mean()
            return loss
        logs[name] = train_steps(net,objective,steps=120)
        weights[name] = net.state_dict()
        delta,r = forward(x)
        scores[name] = parent+delta
        if r is not None:
            bright = net.measure(x["bright"][held],x["f"][held])
            amp = r[fit].std(0,unbiased=False).square().mean().sqrt()
            drift[name] = float((r[held]-bright).square().mean().sqrt()/amp) if amp>.0001 else 1e6
        require(torch.isfinite(scores[name]).all().item(),"Invalid placement score")
    return dict(weights=weights,stats=stats),dict(
        fit=fit.tolist(),held=held.tolist(),pairs=len(pairs),drift=drift,
        trace=logs,logits={k:v[held].tolist() for k,v in scores.items()})


def brier(logits, target, sessions):
    error = (torch.as_tensor(logits).sigmoid()-target).square().tolist()
    counts = Counter(sessions)
    return sum(e/counts[s] for e,s in zip(error,sessions,strict=True))/len(counts)


def metrics(batch, records):
    result = {}
    for split,folds in (("folds",records[:-1]),("development",records[-1:])):
        ids = [i for r in folds for i in r["held"]]
        require(sorted(ids)==list(range(260) if split=="folds" else range(260,356)), "Incomplete predictions")
        result[split] = {k:brier([z for r in folds for z in r["logits"][k]],batch["y"][ids],
                          [batch["sessions"][i] for i in ids]) for k in ARMS}
    result["drift"] = {k:max(r["drift"][k] for r in records) for k in READERS}
    return result


def screen(records):
    def passed(k,others):
        gaps = {split:[min(r[split][b] for b in others)-r[split][k] for r in records]
                for split in ("folds","development")}
        return all(fmean(v)>=.005 and sum(x>0 for x in v)>=2 for v in gaps.values())
    regions_ok = [k for k in ("fixed","attention","attention_pair")
                  if passed(k,("keep","old","wide"))]
    readers = [k for k in READERS if passed(k,(*CONTROLS,"generic_"+k[-1]))
               and max(r["drift"][k] for r in records)<.25]
    return dict(fixture=regions_ok,placement=readers)
