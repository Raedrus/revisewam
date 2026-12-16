"""Fit short transitions and sparse long-horizon jumps on assigned sensor prefixes."""
from collections import defaultdict
from dataclasses import dataclass,fields
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import check,TICKS
from training.revision_v21.pools import allow_fit,detached
from training.revision_v21.rollout import State21
from training.revision_v21.effects import ResponseWindow,objective,HORIZONS
from training.revision_v21.bridge import EventBridge21,advance,timing_loss


@dataclass(frozen=True,slots=True)
class Span:
    """A single invoked actor, represented before a predicted window."""
    initial:State21
    region:int
    times:torch.Tensor
    duration:int
    hidden:torch.Tensor
    inputs:torch.Tensor
    history:torch.Tensor
    previous:torch.Tensor
    visual:torch.Tensor
    flags:torch.Tensor
    guard:int
    exit:int

    def __post_init__(self):
        s=self.initial
        check(type(s) is State21 and len(s.q)==1 and s.valid.all() and not s.done.any()
              and self.region in (0,1) and 0<=self.duration<=TICKS[s.skill],'Malformed training span')
        check(not any(x.requires_grad for x in (getattr(s,k.name) for k in fields(s))
                      if isinstance(x,torch.Tensor)),'Detached prefix required')
        m=s.actor.size(1)
        detached(self.inputs,(m,self.duration,56))
        detached(self.hidden,(m,40))
        detached(self.history,(5,9))
        detached(self.previous,(9,))
        detached(self.visual,(24,))
        check(self.times.shape==(1,2) and self.times.dtype==torch.long and
              ((self.times>=-1)&(self.times<=TICKS[s.skill])).all() and
              self.flags.shape==(4,) and ((self.flags==-1)|(self.flags==0)|(self.flags==1)).all()
              and self.guard in (-1,0,1,2) and self.exit in (-1,0,1,2),'Bad bridge labels')
        if self.duration:
            check(int(self.times[0,self.region])>self.duration,'Jump past event or censored region')


def jump_objective(net,actors,span):
    check(type(span) is Span and type(net) is EventBridge21 and len(actors)==span.initial.actor.size(1),
          'Missing actor state')
    s=span.initial
    base=net(s)
    loss=dict(timing=timing_loss(base['times'],span.times))
    if span.exit>=0:
        loss['exit']=F.cross_entropy(base['exit_logits'],s.age.new_tensor([span.exit]))
    if not span.duration:return loss
    t=s.age.new_tensor([span.duration])
    y=net.decode(base['features'],t,span.region)
    h=[]
    obs=[]
    for i,actor in enumerate(actors):
        hidden,x,valid=advance(actor,s.actor[:,i,:40].contiguous(),y['knots'],t)
        h.append(hidden[0])
        obs.append(x[valid])
    loss['memory']=F.smooth_l1_loss(torch.stack(h),span.hidden)
    loss['inputs']=F.smooth_l1_loss(torch.stack(obs),span.inputs)
    # Detach the common backbone for the direct-state control. It must not
    # improve the real bridge via its alternative supervision.
    direct=net.decode(base['features'].detach(),t,span.region)['direct']
    loss['direct']=F.smooth_l1_loss(direct.expand_as(span.hidden),span.hidden)
    scale=s.q.new_tensor([.025]*7+[.003]*2)
    loss['joint']=F.smooth_l1_loss(y['joint_history'][0]/scale,span.history/scale)
    loss['command']=F.smooth_l1_loss(y['prior_command'][0]/scale,span.previous/scale)
    if s.phase.item()+span.duration>=3:
        loss['visual']=F.smooth_l1_loss(y['visual'][0],span.visual)
    known=span.flags>=0
    if known.any():
        loss['flags']=F.binary_cross_entropy_with_logits(y['flag_logits'][0,known],span.flags[known].float())
    if span.guard>=0:
        loss['guard']=F.cross_entropy(y['guard_logits'],s.age.new_tensor([span.guard]))
    return loss


def balanced_update(optimizer,net,actors,fk,windows,sources,*,recorded,scales):
    """One skill per update. First average windows within parent, then average parents."""
    check(len(windows)==len(sources)>0 and type(recorded) is bool,'Lost prefix identity')
    unique={r.slot:r for r in sources}
    check(all(r==unique[r.slot] for r in sources),'Source identity changed')
    allow_fit(list(unique.values()),'A_fit' if net.skill<2 else 'B_old_fit')
    train=[p for row in optimizer.param_groups for p in row['params']]
    check(train and len(set(map(id,train)))==len(train) and
          set(map(id,train))=={id(p) for p in net.parameters() if p.requires_grad},
          'Only the nominated dynamics parameters may change')
    check(all(not a.training and a.skill==net.skill and not any(p.requires_grad for p in a.parameters())
              for a in actors),'No actor updates')
    groups=defaultdict(list)
    stats=[]
    optimizer.zero_grad(set_to_none=True)
    for source,w in zip(sources,windows,strict=True):
        check(w.initial.skill==net.skill and len(w.initial.q)==1,'One factual window at a time')
        if type(w) is Span:
            terms=jump_objective(net,actors,w)
            stats.append(dict(slot=source.slot,duration=w.duration))
        else:
            check(type(w) is ResponseWindow and w.issued.size(1) in HORIZONS,'Invalid horizon')
            terms,info=objective(actors,fk,net,w,recorded)
            stats.append(dict(slot=source.slot,**info))
        check(all(k in scales and 0<=scales[k]<float('inf') for k in terms),'Unregistered loss')
        groups[source.parent].append(sum(scales[k]*v for k,v in terms.items()))
    loss=torch.stack([torch.stack(v).mean() for v in groups.values()]).mean()
    check(torch.isfinite(loss),'Nonfinite transition loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(train,1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()),parents=len(groups),windows=stats)
