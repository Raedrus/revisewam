"""Two-scale policy-coupled imagination with independent per-invocation state."""
from dataclasses import replace
import torch
from torch import nn
from training.revision_v2.contracts import check, TICKS
from training.revision_v2.sensors import Q_MIN, Q_MAX
from training.revision_v2.state_consistency import pose
from training.revision_v21.bridge import EventBridge21,advance,regions
from training.revision_v21.rollout import ActionDynamics21,step,State21


def jump(actors,fk,bridge,state,region,duration):
    """A jump never alters the live actor. Only predicted inputs drive recurrent state."""
    check(len(state.q)==1 and 0<duration<=TICKS[state.skill] and not state.done.any(),
          'Invalid bridge duration')
    ticks=state.age.new_tensor([duration])
    prediction=bridge.decode(bridge(state)['features'],ticks,region)
    history=prediction['joint_history']
    q=history[:,-1]
    u=prediction['prior_command']
    # A forced entry refresh can occur between the periodic camera ticks.
    # Keep the same exposure until the first periodic refresh actually occurs.
    phase=(state.phase+duration)%3
    refresh=state.phase+duration>=3
    age=torch.where(refresh,phase,state.age+duration)
    v=torch.where(refresh[:,None],prediction['visual'],state.visual)
    check(all(torch.isfinite(t).all() for t in prediction.values()),'Nonfinite jump')
    lo=q.new_tensor([*Q_MIN,0,0])
    hi=q.new_tensor([*Q_MAX,.04,.04])
    valid=state.valid & ((history>=lo)&(history<=hi)).all((1,2)) & ((u>=lo)&(u<=hi)).all(-1)
    # Guard classes are clean, clipped, veto. A predicted veto is absorbing.
    guard=prediction['guard_logits'].argmax(-1)
    valid=valid & (guard!=2)
    h=[]
    xyz=pose(fk,q)
    delta=xyz-pose(fk,history[:,-2])
    for member,actor in enumerate(actors):
        previous=state.actor[:,member,:40].contiguous()
        hidden,_,_=advance(actor,previous,prediction['knots'],ticks)
        # Match the actual appended features of SkillActor.observe.
        z=torch.cat([hidden,(xyz-actor.pose_mean)/actor.pose_scale,delta/actor.vel_scale,
                     q[:,7:]/.04,u[:,7:]/.04,
                     (state.context[:,:6]-actor.pose_mean)/actor.pose_scale,
                     (state.context[:,6:]-actor.pose_mean[:2])/actor.pose_scale[:2]],-1)
        check(z.shape[-1]==64, 'Actor summary mismatch')
        h.append(z)
    flags=prediction['flag_logits']>0
    if state.skill==2:
        flags[:,[0,2,3]]|=state.flags[:,[0,2,3]]
    return replace(state,actor=torch.stack(h,1),history=history,previous=u,visual=v,
                   phase=phase,age=age,
                   severe=(guard==1).long(),valid=valid,done=~valid,flags=flags)


class Imagination(nn.Module):
    def __init__(self,skill,blind=False):
        super().__init__()
        self.skill=skill
        self.local=ActionDynamics21(skill,blind)
        self.bridge=EventBridge21(skill)
        self.combine=nn.Sequential(nn.Linear(64+64+4,96),nn.SiLU(),nn.Linear(96,64))

    def forward(self,actors,fk,state,remaining,*,endpoint_only=False,width=9):
        check(type(state) is State21 and self.skill==state.skill and len(state.q)==1 and
              0<remaining<=TICKS[self.skill] and state.valid.all() and not state.done.any() and
              len(actors)==state.actor.size(1),'Bad imagination entry')
        check(all(not actor.training and not any(p.requires_grad for p in actor.parameters())
                  for actor in actors),'Unsealed actors')
        base=self.bridge(state)
        windows=regions(base['times'],[remaining],width)[0]
        imagined=state
        clock=0
        log=[]
        if not endpoint_only:
            for region,lo,hi in windows:
                if imagined.done.any():break
                if lo>clock:
                    imagined=jump(actors,fk,self.bridge,imagined,region,lo-clock)
                    clock=lo
                for _ in range(lo,hi):
                    if imagined.done.any():break
                    imagined,item=step(actors,fk,self.local,imagined)
                    log.append(item)
                    clock+=1
        if endpoint_only:
            summary=base['endpoint']
        else:
            signals=torch.cat([base['reach'],imagined.valid[:,None],imagined.done[:,None]],-1)
            summary=self.combine(torch.cat([base['endpoint'],imagined.actor.mean(1),signals],-1))
        return dict(summary=summary,entry=base,final=imagined,windows=windows,ticks=clock,
                    micro=log,invalid=~imagined.valid)
