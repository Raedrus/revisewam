"""Read-only candidate previews and a causal temporal motor for later qualified use."""
from copy import copy
from dataclasses import dataclass,replace
import numpy as np
import torch
from training.revision_v2.contracts import DEST,check,digest,serial,array,load
from training.revision_v2.features import robot
from training.revision_v2.state_consistency import pose
from training.revision_v21.invocation import START,SWITCH,CONTINUE
from training.revision_v21.rollout import step
from .invocation import Bank,Snapshot,fork
from .release_bank import OpticalP1
from .release_actor import predicted_frame
from .motion_readout import components,decode
from .temporal_policy import MotionContext,measured_feature,advance


@dataclass(frozen=True,slots=True)
class Condition:
    window:torch.Tensor
    signal:torch.Tensor
    reference:torch.Tensor
    pose:torch.Tensor
    gap:torch.Tensor
    prior:torch.Tensor
    decoder:object


class BranchP1(OpticalP1):
    """A per-tick wrapper. The model weights are shared, the action context is private."""
    condition=None
    bound=None

    def for_tick(self,condition,member,expected):
        check(type(condition) is Condition and member in (0,1,2) and
              condition.window.shape==(8,4) and condition.pose.shape==(6,),'Missing motion buffer')
        m=copy(self)
        m.condition=condition
        m.member=member
        m.bound=expected
        return m

    def decode(self,b,goal,pinv):
        obs=self.condition
        check(obs is not None and self.locked is not None and b.shape==(1,64),'Unbound temporal state')
        # The first measured call binds its own just-observed recurrent state. Subsequent
        # imagined states must arrive through advance_local, with their own motion buffer.
        if self.bound is None:self.bound=b.detach().clone()
        else:check(torch.equal(b,self.bound),'Stale temporal window after a transition')
        u,e,prior=self.head(b,goal,pinv,self.locked)
        values=components(prior[:,0],obs.signal,obs.gap,obs.prior)
        jaw,_=decode(values,obs.decoder.weights[self.member])
        first=torch.cat((u[:,0,:7],jaw[:,None]),1)
        return torch.cat((first[:,None],u[:,1:]),1),e,None


def next_condition(c,position,current,previous):
    """One predicted observation only. No teacher forcing or jump interpolation."""
    check(type(c) is Condition and position.shape==(1,6) and current.shape==previous.shape==(1,9),
          'One trajectory at a time')
    xd=position[0].double()
    delta=xd-c.reference.double()
    item=torch.stack([torch.linalg.vector_norm(delta[:2])*1000.,delta[2].abs()*1000.,
           torch.rad2deg(torch.linalg.vector_norm(delta[3:])),
           torch.linalg.vector_norm(xd[:3]-c.pose[:3].double())*10000.]).asinh().float()
    window=torch.cat((c.window[1:],item[None]),0)
    return Condition(window,c.decoder.evidence(window),c.reference,position[0],current[:,7:].sum(-1),
                     previous[:,7:].sum(-1),c.decoder)


def advance_local(actors,fk,dynamics,state):
    check(state.skill==2 and len(actors)==3 and not state.done.any() and state.valid.all() and
          all(type(m) is BranchP1 and m.condition is actors[0].condition and m.bound is not None
              and torch.equal(m.bound,state.actor[:,i]) for i,m in enumerate(actors)),
          'Missing temporal context or terminal state')
    future,outputs=step(actors,fk,dynamics,state)
    if future.done.any() or not future.valid.all():return (),future,outputs
    c=next_condition(actors[0].condition,pose(fk,future.q),future.q,future.previous)
    return tuple(m.for_tick(c,i,future.actor[:,i].detach().clone())
                 for i,m in enumerate(actors)),future,outputs


def prepare(target,p,mode,reading,base_reference,motion):
    check(mode in (START,SWITCH,CONTINUE),'Unknown mode')
    if p.stage!=2:
        check(reading is None,'Unexpected optical context')
        return b''
    models=target.actors[2]
    device=models[0].pose_scale.device
    def as_tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    pos=robot(p.q[-1])[0]
    if mode!=CONTINUE:
        check(p.observed==p.tick and np.array_equal(p.goal,np.asarray(DEST,np.float32)) and
              all(m.condition is None and m.locked is None for m in models),'Invalid fresh entry')
        z=array(np.asarray(reading,dtype='<f8'),(6,),np.float64)
        models=[m.with_frame(as_tensor(predicted_frame(base_reference,z,p.goal))[None]) for m in models]
        frame=predicted_frame(motion.reference,z,p.goal)
        last=pos
        before=None
        wire=z.tobytes()
    else:
        check(reading is None and models[0].condition is not None,'Repeated context')
        prev=models[0].condition
        frame=prev.reference.cpu().numpy()
        last=prev.pose.cpu().numpy()
        before=prev.window.cpu().numpy()
        wire=b''
    window=advance(before,measured_feature(pos,last,frame))
    h=as_tensor(window)
    c=Condition(h,motion.decoder.evidence(h),as_tensor(frame),as_tensor(pos),
              as_tensor(p.q[-1,7:]).sum().view(1),as_tensor(p.previous[7:]).sum().view(1),motion.decoder)
    # Replace instead of changing a wrapper reachable by another preview.
    target.actors[2]=[m.for_tick(c,i,None) for i,m in enumerate(models)]
    return wire+window.tobytes()+frame.tobytes()+models[0].locked.cpu().numpy().tobytes()


def stamp(identity,wire,context):
    return digest(bytes.fromhex(identity)+bytes.fromhex(wire)+context)


class TemporalSnapshot(Snapshot):
    def __init__(self,bank,dipped,reference,motion,identity):
        super().__init__(bank,dipped)
        self.reference,self.motion,self.identity=reference,motion,identity

    @torch.inference_mode()
    def predict(self,p,pixel,mode,belief,extra=(0.,0.),observation=None):
        branch=fork(self.bank)
        context=prepare(branch,p,mode,observation,self.reference,self.motion)
        out=Snapshot(branch,self.dipped).predict(p,pixel,mode,belief,extra)
        return replace(out,wire=stamp(self.identity,out.wire,context))


class TemporalBank(Bank):
    def __init__(self,base,weights,reference,motion_directory):
        super().__init__(base,weights,correction=True)
        models=[]
        for prior in self.live.actors[2]:
            actor=BranchP1()
            actor.load_state_dict(prior.state_dict(),strict=True)
            models.append(actor.cuda().eval().requires_grad_(False))
        self.live.actors[2]=models
        self.reference=reference
        self.motion=MotionContext(motion_directory)
        self.identity=digest(serial([self.identity,reference,digest(motion_directory/'bundle.json'),
                                     'temporal-p1',digest(__file__)]))

    def fresh(self):
        check(self.live.clock.last is None and not self.invalid,'Attempt already started')
        x=copy(self)
        x.live=fork(self.live)
        return x

    def snapshot(self):
        check(not self.invalid,'Invalid attempt')
        return TemporalSnapshot(self.live,self.dipped,self.reference,self.motion,self.identity)

    @torch.inference_mode()
    def predict(self,p,pixels,mode,extra=(0.,0.),observation=None):
        check(not self.invalid,'Closed')
        try:
            context=prepare(self.live,p,mode,observation,self.reference,self.motion)
            raw,wire=super().predict(p,pixels,mode,extra)
            return raw,stamp(self.identity,wire,context)
        except BaseException:
            self.invalid=True
            raise
