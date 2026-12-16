"""The same factorized termination model for observations, private previews and rollouts."""
from copy import copy
import numpy as np
import torch

from training.revision_v2.contracts import array,check,digest,serial,load,verify
from training.revision_v2.features import robot,vision
from training.revision_v2.policy import tensor
from training.revision_v21.invocation import Invocation,CONTINUE,WIDTH,OpeningMemory
from training.revision_v21 import rollout
from .release_bank import OpticalP1,OpticalBank
from .finish_head import FinishReadout


class LocalFinishP1(OpticalP1):
    """Unbound PLACE decoders may not silently fall back to the old event semantics."""
    bound_state=None
    bound_logits=None

    def bind_event(self,member_state,logits):
        check(self.bound_state is None and self.bound_logits is None and self.locked is not None,
              'Reused an old event prediction')
        out=copy(self)
        out.bound_state=member_state.detach().clone()
        out.bound_logits=logits.clone()
        return out

    def decode(self,b,goal,pinv):
        check(self.bound_state is not None and torch.equal(b,self.bound_state),'Missing or stale event readout')
        u,_,_=self.head(b,goal,pinv,self.locked)
        return u,self.bound_logits,None


def fuse(actors,states,goal,inv):
    check(len(actors)==3 and states.ndim==3 and states.shape[1:]==(3,64) and
          all(type(a) is LocalFinishP1 and a.locked is not None and a.bound_state is None
              and a.finish is actors[0].finish and not a.training and not any(
                  p.requires_grad for p in a.parameters()) for a in actors),'Invalid completion bank')
    values=[m.head(states[:,i],goal,inv,m.locked) for i,m in enumerate(actors)]
    command,raw=[torch.stack([x[j] for x in values]).mean(0) for j in (0,1)]
    combined=actors[0].finish(states,raw)
    return command,combined


def tick_actors(actors,fk,state):
    """Supply the common event logits only to this exact forecast step, never to member GRUs."""
    if state.skill!=2:
        check(not any(isinstance(m,LocalFinishP1) for m in actors),'Actor-stage mismatch')
        return actors
    _,events=fuse(actors,state.actor,state.goal,fk(state.q)[1])
    return tuple(m.bind_event(state.actor[:,i],events) for i,m in enumerate(actors))


def proposal(actors,fk,state):
    if state.skill!=2:return rollout.proposal(actors,fk,state)
    a,e=fuse(actors,state.actor,state.goal,fk(state.q)[1])
    return a[:,0],e[:,0],None


def advance(actors,fk,dynamics,state,force_refresh=None):
    """Run a private action-conditioned transition and re-observe each predicted state."""
    bound=tick_actors(actors,fk,state)
    return rollout.step(bound,fk,dynamics,state,force_refresh=force_refresh)


class CompletionInvocation(Invocation):
    def __init__(self,source,readout):
        check(source.clock.last is None,'Cannot change a running controller')
        self.__dict__.update(vars(source))
        actors=[]
        for prior in source.actors[2]:
            actor=LocalFinishP1()
            actor.load_state_dict(prior.state_dict(),strict=True)
            actor.finish=readout
            actors.append(actor.cuda().requires_grad_(False).eval())
        self.actors=[list(source.actors[0]),list(source.actors[1]),actors]

    @torch.inference_mode()
    def run(self,p,pixel,mode):
        if p.stage!=2:return super().run(p,pixel,mode)
        self.clock.take(mode,p,pixel)
        actors=self.actors[2]
        pos,_,inv=robot(p.q[-1])
        if mode!=CONTINUE:
            self.goal=tensor(p.goal)[None]
            self.context=actors[0].context(tensor(pixel)[None],tensor(pos)[None],self.goal)
            self.h=[None]*3
            self.initial=pos
            self.opening=OpeningMemory()
        else:self.opening.step(*(q[7:].sum(dtype=np.float64) for q in (p.q[-2],p.previous,p.q[-1])))
        if p.observed==p.tick:
            desc,spatial=vision(self.net,np.stack([p.workspace,p.wrist])[None])
            self.view=actors[0].encode_vision(tensor(desc),tensor(spatial))
        args=(tensor(p.q[-1])[None,None],tensor(p.previous)[None,None],tensor(pos)[None,None],
              tensor(pos-self.initial)[None,None],tensor(p.q[-1]-p.q[-2])[None,None],
              tensor([[p.tick-p.observed]]),self.view[:,None],self.context[:,None],tensor([[0.]]))
        self.initial=pos
        members=[]
        for i,m in enumerate(actors):
            b,self.h[i]=m.observe(*args,self.h[i])
            members.append(b[:,0])
        states=torch.stack(members,1)
        actions,events=fuse(actors,states,self.goal,tensor(inv)[None])
        raw=torch.cat((actions.flatten(),events.flatten(),states.flatten(),
                       tensor([float(self.opening.opened_once)]))).cpu().numpy()
        array(raw,(WIDTH,))
        self.clock.proposed(raw)
        return raw


class CompletionBank(OpticalBank):
    def __init__(self,base,weights,model,readout):
        super().__init__(base,weights,model)
        assets=load(readout/'bundle.json')
        check(set(assets)=={'finish.pt'},'Different finish assets')
        verify(readout,assets)
        finish=FinishReadout()
        finish.load_state_dict(torch.load(readout/'finish.pt',weights_only=True,map_location='cpu'))
        self.live=CompletionInvocation(self.live,finish.cuda().eval())
        self.identity=digest(serial([self.identity,digest(readout/'bundle.json'),
                                     'factorized-place',digest(__file__)]))
