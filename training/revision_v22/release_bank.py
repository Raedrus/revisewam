"""Single-attempt WAM bank binding the same optical P1 context for previews and real calls."""
from copy import copy
from dataclasses import replace
import numpy as np
import torch
from training.revision_v2.contracts import DEST,array,check,digest,serial
from training.revision_v21.invocation import START,SWITCH,CONTINUE
from .invocation import Bank,Snapshot,fork
from .release_actor import ReleaseActor,predicted_frame


class OpticalP1(ReleaseActor):
    """Preserve continuous jaw semantics in both Invocation and rollout.proposal."""
    locked=None

    def with_frame(self,frame):
        check(self.locked is None and frame.shape==(1,6) and torch.isfinite(frame).all().item(),
              'Attempt to edit a PLACE invocation')
        child=copy(self)
        child.locked=frame.detach().clone()
        return child

    def decode(self,b,goal,pinv):
        check(self.locked is not None,'No measured PLACE entry')
        u,e,_=self.head(b,goal,pinv,self.locked)
        # rollout.proposal interprets a nonempty third return as a categorical jaw.
        return u,e,None


def bind(target,p,mode,observation,model):
    check(mode in (START,CONTINUE,SWITCH),'Unexpected invocation')
    if p.stage!=2 or mode==CONTINUE:
        check(observation is None,'Noncausal observation injection')
        return b''
    check(p.observed==p.tick and np.array_equal(p.goal,np.asarray(DEST,np.float32)),
          'Invalid optical entry')
    z=array(np.asarray(observation,dtype='<f8'),(6,),np.float64)
    reference=predicted_frame(model,z,p.goal)
    frame=torch.as_tensor(reference,device=target.actors[2][0].pose_scale.device)[None]
    target.actors[2]=[actor.with_frame(frame) for actor in target.actors[2]]
    return z.tobytes()


def stamp(base,wire,features,actors):
    frame=actors[0].locked.detach().cpu().numpy().tobytes() if isinstance(actors[0],OpticalP1) else b''
    return digest(bytes.fromhex(base)+bytes.fromhex(wire)+features+frame)


class OpticalSnapshot(Snapshot):
    def __init__(self,invocation,dipped,model,identity):
        super().__init__(invocation,dipped)
        self.model=model
        self.identity=identity

    @torch.inference_mode()
    def predict(self,p,pixel,mode,belief,extra=(0.,0.),observation=None):
        candidate=fork(self.bank)
        wire=bind(candidate,p,mode,observation,self.model)
        y=Snapshot(candidate,self.dipped).predict(p,pixel,mode,belief,extra)
        return replace(y,wire=stamp(self.identity,y.wire,wire,y.actors))


class OpticalBank(Bank):
    """Candidate constructible for isolated parity and later authorized routing only."""
    def __init__(self,base,weights,model):
        super().__init__(base,weights,correction=True)
        models=[]
        for member in self.live.actors[2]:
            actor=OpticalP1()
            actor.load_state_dict(member.state_dict(),strict=True)
            models.append(actor.cuda().requires_grad_(False).eval())
        self.live.actors[2]=models
        self.model=model
        self.identity=digest(serial([self.identity,model,'detached-optical-p1',digest(__file__)]))

    def fresh(self):
        check(self.live.clock.last is None and not self.invalid,'Only fork the initial bank')
        other=copy(self)
        other.live=fork(self.live)
        return other

    def snapshot(self):
        check(not self.invalid,'Attempt closed')
        return OpticalSnapshot(self.live,self.dipped,self.model,self.identity)

    @torch.inference_mode()
    def predict(self,p,pixel,mode,extra=(0.,0.),observation=None):
        check(not self.invalid,'Attempt closed')
        try:
            features=bind(self.live,p,mode,observation,self.model)
            raw,key=super().predict(p,pixel,mode,extra)
            return raw,stamp(self.identity,key,features,self.live.actors[p.stage])
        except BaseException:
            self.invalid=True
            raise
