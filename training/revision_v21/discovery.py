"""Restricted B-side response discovery and a fit-only redundancy diagnostic.

No G, A archive or action selector is available to this module. Inputs are
measured entry records, predicted placement summaries and sensor events.
"""
from dataclasses import dataclass
import copy
import math
import torch
from training.revision_v2.contracts import check,digest,serial
from training.world_model.models_v21 import Place21,ResponseExtension21
from .fit_place import targets,validate,expansion_loss,Evidence,observed_pairs
from .pools import Placement,allow_fit,verify_split
from .relabel import fingerprint
from .access import b_gain


@dataclass(frozen=True,slots=True)
class Block:
    records: tuple
    evidence: Placement
    events: tuple

    def __post_init__(self):
        n=len(self.records)
        verify_split(self.records)
        check(type(self.evidence) is Placement and n==len(self.evidence.local)==len(self.events) and
              n>0 and len({r.role for r in self.records})==1 and
              self.records[0].role in ("B_new_fit","B_new_valid"),"A single B role is required")
        y=targets(self.events)
        validate(y)
        check(all(e.place_entry is not None and e.A.value is True for e in self.events),
              "Missing entries remain in the cost ledger only")

    def labels(self):
        return targets(self.events,self.evidence.local.device)

    @property
    def parents(self):
        return tuple(x.parent for x in self.records)


def pairs(block,sensors,limits):
    """Produce eligible indices using measured pre-entry agreement only."""
    allow_fit(block.records,"B_new_fit")
    check(len(sensors)==len(block.records),"Missing entry checks")
    for r,s in zip(block.records,sensors,strict=True):
        check(set(s)=={"group","slot","role","entry","wrist","tip","fingers"} and
              (r.slot,r.parent,r.role)==(s["slot"],s["group"],s["role"]),"Wrong pre-entry evidence")
    return tuple((i,j) for i,s in enumerate(sensors) for j,t in enumerate(sensors)
          if i<j and s["group"]==t["group"] and observed_pairs(s,t,limits))


@torch.no_grad()
def redundancy(code,records,folds=4,ridge=.01):
    """Kernel ridge trained on other parents. Fit all scales inside each fold."""
    allow_fit(records,"B_new_fit")
    check(code.shape==(len(records),8) and torch.isfinite(code).all() and
          isinstance(folds,int) and folds>=2 and math.isfinite(ridge) and ridge>0,"Invalid fit diagnostic")
    keys=sorted({r.parent for r in records},key=lambda s:digest(s.encode()))
    check(len(keys)>=folds,"Too few independent parents")
    fold={k:j%folds for j,k in enumerate(keys)}
    ids=torch.tensor([fold[r.parent] for r in records],device=code.device)
    x,y=code.double().split(4,1)
    pred,naive=torch.empty_like(y),torch.empty_like(y)
    for k in range(folds):
        keep=ids!=k
        tx=x[keep]
        mean=tx.mean(0)
        scale=tx.std(0,unbiased=False).clamp_min(.01)
        xn=(x-mean)/scale
        z=xn[keep]
        sq=torch.cdist(z,z).square()
        positive=sq[sq>0]
        length=positive.median().clamp_min(.01) if len(positive) else x.new_tensor(1.)
        K=torch.exp(-sq/(2*length))
        K.diagonal().add_(ridge)
        mu=y[keep].mean(0)
        w=torch.linalg.solve(K,y[keep]-mu)
        pred[~keep]=mu+torch.exp(-torch.cdist(xn[~keep],z).square()/(2*length))@w
        naive[~keep]=mu
    err=(pred-y).square().mean(1)
    null=(naive-y).square().mean(1)
    def mean_parent(a):
        vals=[a[[i for i,r in enumerate(records) if r.parent==k]].mean() for k in keys]
        return float(torch.stack(vals).mean())
    d=mean_parent(null)
    return dict(folds=fold,heldout_mse=mean_parent(err),mean_baseline_mse=d,
                fraction_explained=None if d<1e-12 else 1-mean_parent(err)/d)


def build(parent,control,seed):
    check(type(parent) is Place21 and not parent.training and not any(p.requires_grad for p in parent.parameters()),
          "Freeze old placement model first")
    check(type(control) is bool,"Specify the old-code capacity control explicitly")
    device=next(parent.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=ResponseExtension21(copy.deepcopy(parent),control).to(device)
    return model


def update(model,optimizer,block,evidence,edges):
    check(type(block) is Block and type(model) is ResponseExtension21 and model.training,
          "Wrong B learner")
    allow_fit(block.records,"B_new_fit")
    j={id(p) for g in optimizer.param_groups for p in g["params"]}
    expected={id(p) for part in (model.coeff,model.extra) for p in part.parameters()}
    check(j==expected and not any(p.requires_grad for p in model.base.parameters()) and
          not model.base.training,"Illegal write")
    check(all(0<=i<k<len(block.records) and block.parents[i]==block.parents[k] for i,k in edges),
          "Cross-parent response pair")
    optimizer.zero_grad(set_to_none=True)
    logits,code=model(*block.evidence.inputs())
    stats=expansion_loss(logits,code,block.labels(),evidence,edges)
    check(torch.isfinite(stats["loss"]),"Invalid B loss")
    stats["loss"].backward()
    def norm(module):
        return math.sqrt(sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None))
    measures=dict(extra_gradient=norm(model.extra),coeff_gradient=norm(model.coeff))
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(**{k:float(x) for k,x in stats.items()},**measures)


def _seal(records):
    return digest(serial([(x.slot,x.parent,x.role,x.started,x.finished,x.source) for x in records]))


@torch.no_grad()
def freeze(model,fit):
    """Seal a fixed contender and its redundancy report without accessing A."""
    allow_fit(fit.records,"B_new_fit")
    check(type(model) is ResponseExtension21,"Wrong response branch")
    model.eval().requires_grad_(False)
    code=model.read(fit.evidence.arrival.triple())
    check(torch.equal(model.base.reader(*fit.evidence.arrival.triple()),code[:,:4]),"Core changed")
    return dict(model=fingerprint(model),old=fingerprint(model.base),training=_seal(fit.records),
                control=model.control,redundancy=redundancy(code,fit.records))


@torch.inference_mode()
def evaluate(full,control,seals,fit,test):
    """Keep width and old-code comparisons on identical, held-out B draws."""
    allow_fit(fit.records,"B_new_fit")
    check(type(test) is Block and test.records[0].role=="B_new_valid","No discovery scoring on fit")
    verify_split(fit.records+test.records)
    check(not full.control and control.control and len(seals)==2,"Missing width control")
    check(fingerprint(full.base)==fingerprint(control.base),"Different starting point")
    for m,r in zip((full,control),seals,strict=True):
        check(r["training"]==_seal(fit.records) and r["control"] is m.control and not m.training and
              r["model"]==fingerprint(m) and r["old"]==fingerprint(m.base) and
              not any(x.requires_grad for x in m.parameters()),"Re-opened B selection")
    evidence=Evidence.from_fit(fit.labels())
    def score(logits):
        factors=evidence.logits(logits).sigmoid()
        return torch.cat((factors,factors.prod(-1,keepdim=True)),1).cpu().numpy()
    args=test.evidence.inputs()
    old=score(full.base(*args))
    width=score(control(*args)[0])
    extended=score(full(*args)[0])
    y=test.labels().cpu().numpy()
    return dict(seals=seals,valid=_seal(test.records),n=len(test.records),factors=evidence.qualified,
            versus_old=b_gain(y,old,extended,test.parents),versus_width=b_gain(y,width,extended,test.parents))
