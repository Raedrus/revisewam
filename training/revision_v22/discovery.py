"""B-only response learning and blinded held-out tests of the additional hand information."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from training.world_model.models_v21 import Place21,ResponseExtension21
from training.revision_v21.pools import Placement,Hand,allow_fit,verify_split
from training.revision_v21.fit_place import Evidence,validate,observed_pairs
from training.revision_v21.access import b_gain
from training.revision_v21.relabel import HandExport,fingerprint
from .events import Outcome
from .contracts import check

SCOPES={'OLD':('reader','fixture','score'),'SCORE':('score',),'FIXTURE':('fixture','score'),
        'WIDTH':('extra','coeff'),'EXTEND':('extra','coeff')}


def labels(events,device):
    """Never infer a conditional miss from an unknown upstream event."""
    rows=[]
    for e in events:
        check(type(e) is Outcome and e.scope.required==('PLACE',),'Require measured B suffix records')
        entry=e.scope.entry_valid is True and e.place_entry is not None and e.A.value is True
        o=e.O.value if entry else None
        w=e.W.value if o is True else None
        s=e.S.value if w is True else None
        y=e.Y.value if entry else None
        rows.append([float(v) if v is not None else float('nan') for v in (o,w,s,y)])
    result=torch.tensor(rows,dtype=torch.float32,device=device).reshape(-1,4)
    validate(result)
    return result


@dataclass(frozen=True,slots=True)
class Batch:
    records:tuple
    events:tuple
    rows:tuple
    packet:Placement

    def __post_init__(self):
        verify_split(self.records)
        check(self.records and len({r.role for r in self.records})==1 and self.records[0].role.startswith('B_')
              and len(self.records)==len(self.events) and type(self.packet) is Placement,
              'Only independent B is allowed')
        check(all(type(e) is Outcome for e in self.events),'Unrecognized outcome')
        index=tuple(i for i,e in enumerate(self.events) if e.A.value is True and e.place_entry is not None
                    and e.scope.entry_valid is True)
        check(index==self.rows and len(index)==len(self.packet.arrival.image),
              'Missing eligible placement or fabricated hand')
        labels(self.events,'cpu')


def matched(batch,pairs,witnesses,limits):
    check(len(witnesses)==len(batch.rows),'Incomplete matching evidence')
    used=set()
    for i,j in pairs:
        check(0<=i<j<len(batch.rows) and (i,j) not in used,'Duplicate or absent match')
        for k in (i,j):
            rec=batch.records[batch.rows[k]]
            w=witnesses[k]
            check((rec.parent,rec.role,rec.slot)==(w['group'],w['role'],w['slot']),
                  'Match from another parent or role')
        check(observed_pairs(witnesses[i],witnesses[j],limits),'Unmatched handoff')
        used.add((i,j))
    return tuple(sorted(used))


def optimizer(model,name,lr):
    check(name in SCOPES and 0<lr<1,'Invalid optimizer')
    expected={k for k,_ in model.named_parameters() if k.split('.')[0] in SCOPES[name]}
    writable={k:p for k,p in model.named_parameters() if p.requires_grad}
    check(writable and set(writable)==expected,'Writable scope violation')
    return torch.optim.AdamW(writable.values(),lr=lr)


def group_mean(loss,owners,keep):
    check(len(loss)==len(owners)==len(keep),'Parent alignment')
    if not keep.any():
        return loss.sum()*0
    groups=owners[keep].unique()
    return torch.stack([loss[keep & (owners==g)].mean() for g in groups]).mean()


def objective(raw,truth,evidence,owner,pairs,rank_weight):
    """Only executed discordant contrasts. The joint ranking uses log probabilities."""
    known=validate(truth)
    z=evidence.logits(raw)
    bce=F.binary_cross_entropy_with_logits(z,truth[:,:3].nan_to_num(),reduction='none')
    loss=sum(group_mean(bce[:,k],owner,known[:,k]) for k in range(3))
    if not pairs or rank_weight==0:return loss
    logp=F.logsigmoid(z)
    scores=torch.cat((logp,logp.sum(-1,keepdim=True)),1)
    i,j=torch.as_tensor(pairs,device=z.device).T
    check((owner[i]==owner[j]).all(),'Unmatched contrast')
    valid=known[i]&known[j]&(truth[i]!=truth[j])
    signs=truth[i].nan_to_num()-truth[j].nan_to_num()
    rank=F.softplus(-signs*(scores[i]-scores[j]))
    edge=(rank*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    return loss+rank_weight*group_mean(edge,owner[i],valid.any(-1))


@dataclass(frozen=True,slots=True)
class Fit:
    arm:str
    head:torch.nn.Module
    evidence:Evidence
    seal:str
    sources:tuple
    steps:int
    extra_gradient:float

    def verify(self):
        check(not self.head.training and not any(x.requires_grad for x in self.head.parameters())
              and fingerprint(self.head)==self.seal,'Changed response')

    def export(self):
        self.verify()
        check(self.arm=='EXTEND' and self.extra_gradient>0 and all(self.evidence.qualified),
              'No eligible hand-only reader')
        return HandExport(self.head)


def learn(batch,name,base,*,steps,lr,rank_weight,regularizer,pairs=(),witnesses=(),limits=None):
    """Fixed budget per declared fork. Assessment rows never enter this function."""
    check(type(batch) is Batch and name in SCOPES and type(steps) is int and steps>=2 and
          0<=rank_weight<=1 and regularizer>=0,'Invalid fit')
    allow_fit(batch.records,'B_old_fit' if name=='OLD' else 'B_new_fit')
    check((name=='OLD')==(base is None),'Wrong parent model')
    images=batch.packet
    device=images.arrival.image.device
    active=list(batch.rows)
    truth=labels(batch.events,device)[active]
    ev=Evidence.from_fit(truth)
    check(len(active)>0 and any(ev.qualified),'No contrast for conditional learning')
    parents=[batch.records[i].parent for i in active]
    ids={k:i for i,k in enumerate(sorted(set(parents)))}
    check(len(ids)>=2,'Independent B parents required')
    owner=torch.tensor([ids[p] for p in parents],device=device)
    edges=matched(batch,pairs,witnesses,limits) if pairs else ()
    if base is None:
        model=Place21().to(device)
    else:
        base.verify()
        check(base.arm=='OLD' and type(base.head) is Place21,'Require frozen core')
        verify_split([*base.sources,*batch.records])
        model=deepcopy(base.head)
        if name in ('WIDTH','EXTEND'):
            model=ResponseExtension21(model,control=name=='WIDTH').to(device)
        else:
            for block in SCOPES[name]:getattr(model,block).requires_grad_(True)
    opt=optimizer(model,name,lr)
    model.train()
    gradient=0.
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        result=model(*images.inputs())
        nested=isinstance(model,ResponseExtension21)
        raw,code=result if nested else (result,None)
        if nested and not step:
            check(torch.equal(raw.detach(),base.head(*images.inputs())),'Non-nested initialization')
        loss=objective(raw,truth,ev,owner,edges,rank_weight)
        if nested:
            eligible=truth[:,:3].isfinite().any(1)
            variance=code[eligible,4:].var(0,unbiased=False)
            loss=loss+regularizer*F.relu(.2-(variance+1.e-5).sqrt()).mean()
            # Probe the task gradient without counting any auxiliary loss.
            if step:
                derivative=torch.autograd.grad(objective(raw,truth,ev,owner,edges,rank_weight),
                      code,retain_graph=True)[0][:,4:]
                gradient=max(gradient,float(derivative.norm()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    if base is not None:
        base.verify()
        core=model.base.reader if isinstance(model,ResponseExtension21) else model.reader
        check(fingerprint(core)==fingerprint(base.head.reader),'Core changed')
    model.eval().requires_grad_(False)
    return Fit(name,model,ev,fingerprint(model),batch.records,steps,gradient)


@torch.no_grad()
def predictions(fit,batch,shuffle=None):
    fit.verify()
    check(all(r.role=='B_new_valid' for r in batch.records),'Need fresh B validation')
    verify_split([*fit.sources,*batch.records])
    data=batch.packet
    if shuffle is not None:
        check(fit.arm=='EXTEND' and sorted(shuffle)==list(range(len(batch.rows))) and
              all(batch.records[batch.rows[i]].parent!=batch.records[batch.rows[j]].parent
                  for i,j in enumerate(shuffle)),'Invalid shuffled control')
        hand,views,run=data.inputs()
        code=fit.head.read(hand)
        code[:,4:]=code[shuffle,4:]
        raw=fit.head.response(code,fit.head.base.encode_fixture(*views),run)
    else:
        raw=fit.head(*data.inputs())
        if isinstance(raw,tuple):raw=raw[0]
    p=fit.evidence.logits(raw).sigmoid()
    full=p.new_full((len(batch.records),4),float('nan'))
    full[list(batch.rows)]=torch.cat([p,p.prod(-1,keepdim=True)],1)
    return full


def compare(batch,reference,extended):
    check(reference.shape==extended.shape==(len(batch.records),4),'Wrong B predictions')
    return b_gain(labels(batch.events,'cpu').numpy(),reference.detach().cpu().numpy(),
                  extended.detach().cpu().numpy(),[r.parent for r in batch.records])


def redundancy(core,extra,parents,ridge):
    """Out-of-parent Gaussian kernel regression. R² is a diagnostic only."""
    check(core.shape==extra.shape==(len(parents),4) and len(set(parents))>=3 and
          0<ridge and torch.isfinite(core).all() and torch.isfinite(extra).all(),'Unsupported kernel fit')
    prediction=torch.empty_like(extra)
    for p in sorted(set(parents)):
        test=torch.tensor([a==p for a in parents],device=core.device)
        x=core[~test]
        y=extra[~test]
        width=torch.pdist(x).median().clamp_min(.01)
        def gram(a,b):return torch.exp(-.5*(torch.cdist(a,b)/width).square())
        weights=torch.linalg.solve(gram(x,x)+ridge*torch.eye(len(x),device=x.device,dtype=x.dtype),y-y.mean(0))
        prediction[test]=y.mean(0)+gram(core[test],x)@weights
    total=(extra-extra.mean(0)).square().sum()
    return float(1.-(extra-prediction).square().sum()/total) if total>0 else None
