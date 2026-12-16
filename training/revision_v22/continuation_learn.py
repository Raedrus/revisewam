"""Feedback imitation with a fixed P1 encoder. The normal P1 worker executes the result."""
import torch
from torch.nn import functional as F
from . import coord_learn as old,coord_data as data,continuation_data as states
from .contracts import check


def practice_loss(net,x,member,ids):
    a,e,z=[v[:,0] for v in data.predict(net,x,member,ids)]
    phase=x['phase'][ids]
    goal=x['chunk'][ids,0]
    events=x['events'][ids,0]
    J=x['j'][ids]
    scale=a.new_tensor([.006,.006,.006,.04,.04,.04])
    def motion(err):
        return old.arm_cost(err[:,None,:7],J,scale)[:,0]+old.huber(err[:,7]/.020)
    # Anchor the actual learner, not the assisted actuator target, up to the transfer.
    prior=x['prior'][ids,member]
    prior_event=x['old_event'][ids,member]
    prior_z=x['opening_logit'][ids,member]
    retained=2*motion(a-prior)+.25*F.binary_cross_entropy_with_logits(
               z,prior_z.sigmoid(),reduction='none')
    retained=retained+.1*F.kl_div(e.log_softmax(-1),prior_event.softmax(-1),reduction='none').sum(-1)
    err=a-goal
    body=motion(err)+.25*F.binary_cross_entropy_with_logits(z,(goal[:,7]>=.0225).float(),reduction='none')
    vertical=(err[:,:7]*J[:,2]).sum(-1)
    hold=(phase==states.WAIT)|(phase==states.DWELL)
    body=body+.5*old.huber(vertical/.0015)*hold
    command=torch.where(x['mask'][ids,0],body,0.)
    event=.1*F.cross_entropy(e,events,weight=a.new_tensor([1.,45.,1.]),reduction='none')
    return torch.where(phase==states.PREFIX,retained,command+event).mean()


def fit(net,i,seed,demos,practice,held,arm,cfg):
    torch.manual_seed(seed)
    model,parameters=old.initialize(net,cfg)
    opt=torch.optim.AdamW(parameters,lr=cfg['lr'],weight_decay=cfg['weight_decay'],
                          fused=parameters[0].is_cuda)
    check({id(p) for group in opt.param_groups for p in group['params']}==
          {id(p) for p in model.parameters() if p.requires_grad},'Unexpected writable set')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    teacher=old.samples(demos,seed+11000,cfg)
    correction=old.samples(practice,seed+22000,cfg,held=held,mode=arm)
    for t in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        loss=.5*(old.loss(model,demos.x,i,teacher[t],True)+practice_loss(model,practice.x,i,correction[t]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    model.requires_grad_(False)
    old.fixed(model,net)
    return model
