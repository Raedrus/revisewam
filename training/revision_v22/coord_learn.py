"""P1 joint motor-head rehearsal and sensor-contingent correction. No new actor inputs."""
from copy import deepcopy
import torch
from torch.nn import functional as F
from . import coord_data as data
from .contracts import check

NAMES=('trunk.2.weight','trunk.2.bias','motor.weight','motor.bias','event.weight','event.bias')


def initialize(net,cfg):
    check(tuple(cfg['writable'])==NAMES and not net.training and not any(p.requires_grad
          for p in net.parameters()),'Expected immutable actor')
    model=deepcopy(net).eval()
    params=[]
    for name,p in model.named_parameters():
        if name in NAMES:
            params.append(p.requires_grad_(True))
    check(len(params)==len(NAMES) and all(p.requires_grad==(name in NAMES)
          for name,p in model.named_parameters()),'Unexpected gradient')
    return model,params


def huber(x):
    return F.smooth_l1_loss(x,torch.zeros_like(x),beta=.15,reduction='none')


def arm_cost(error,jac,scale):
    change=error@jac.transpose(-1,-2)
    return huber(error/.025).mean(-1)+huber(change/scale).mean(-1)


def loss(net,x,i,indices,demonstration):
    a,e,z=data.predict(net,x,i,indices)
    labels=x['events'][indices]
    target=x['chunk'][indices]
    mask=x['mask'][indices]
    J=x['j'][indices]
    scale=a.new_tensor([.006,.006,.006,.04,.04,.04])
    w=a.new_tensor([1.,.4,.25,.15,.10,.08,.06,.05])
    cls=a.new_tensor([1.,45.,45.]) if demonstration else None
    logits=F.cross_entropy(e.flatten(0,1),labels.flatten(),weight=cls,reduction='none').reshape_as(z)
    jaw=huber((a[...,7]-target[...,7])/.020)+.25*F.binary_cross_entropy_with_logits(
        z,(target[...,7]>=.0225).float(),reduction='none')
    action=arm_cost(a[...,:7]-target[...,:7],J,scale)+jaw
    # Aborts have an event and no invented action. Censored suffixes have neither.
    act=action*mask
    events=logits*(.1 if demonstration else .25)
    valid=(labels!=-100)*w
    total=((act+events)*valid).sum(-1)/valid.sum(-1).clamp_min(1.e-9)
    if not demonstration:
        old=x['prior'][indices,i]
        old_logits=x['old_event'][indices,i]
        delta=a[:,0]-old
        keep=arm_cost(delta[:,None,:7],J,scale)[:,0]+.25*huber(delta[:,7]/.020)
        kl=F.kl_div(e[:,0].log_softmax(-1),old_logits.softmax(-1),reduction='none').sum(-1)
        total=total+torch.where(x['phase'][indices]==0,keep+.1*kl,0.)
    return total.mean()


def samples(cache,seed,cfg,*,held=None,mode='paired'):
    check(mode in ('paired','prompt_only'),'Unauthorized decoder')
    groups=sorted({x.parent for x in cache.segments})
    if held is not None:
        check(held in groups,'Unknown holdout')
        groups.remove(held)
    segments=[s for s in cache.segments if s.parent!=held and
              (s.arm=='demo' or mode=='paired' or s.arm=='prompt')]
    ids=data.draws(segments,groups,seed,cfg['steps'],cfg['per_parent'],cfg['ticks_per_example'])
    return torch.as_tensor(ids,device=cache.x['b'].device)


def fixed(net,original):
    before=original.state_dict()
    after=net.state_dict()
    check(before.keys()==after.keys() and all(torch.isfinite(v).all() and
          (name in NAMES or torch.equal(v,before[name])) for name,v in after.items()),
          'Changed actor outside motor scope')


def fit(net,i,seed,teacher,learner,held,mode,cfg):
    torch.manual_seed(seed)
    model,params=initialize(net,cfg)
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=params[0].is_cuda)
    check({id(p) for group in opt.param_groups for p in group['params']}==
          {id(p) for p in model.parameters() if p.requires_grad},'Invalid optimizer')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    a=samples(teacher,seed+11000,cfg)
    b=samples(learner,seed+22000,cfg,held=held,mode=mode)
    for t in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        value=.5*(loss(model,teacher.x,i,a[t],True)+loss(model,learner.x,i,b[t],False))
        value.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    model.requires_grad_(False)
    fixed(model,net)
    return model
