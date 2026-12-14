"""Join the causal decision ledger to a single, order-independent motor worker.

The controller receives a calibrated decision policy from the owning bundle.
There is deliberately no default policy, stage advance or recovery motion.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import torch
from training.revision_v2.contracts import PickupV2,DEST,ControlV2,array,check,serial
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.features import wrist_points,patches
from training.revision_v2.sensors import pickup_frame
from .contracts import Observation21
from .views import Views21
from .planner import intents
from .router import Attempt,Option,Dispatcher,decide
from .invocation import START,SWITCH,CONTINUE


def options(attempt,menu):
    check(type(attempt) is Attempt and menu and all(type(p) is PickupV2 for p in menu),
          "Missing finite intent panel")
    records=[Option("GRASP",(p.x,p.z)) for p in menu]+[Option("CARRY"),Option("PLACE")]
    # At a live actor of a given type, continuation replaces its fresh entry.
    # The ledger later masks other exhausted or abandoned options.
    live=attempt.active
    if live is not None:
        resumed=Option(live.skill,live.intent,True)
        records=[resumed if o.skill==live.skill and o.intent==live.intent else o for o in records]
        check(resumed in records,"Omitted current invocation")
    check(len(records)==len(set(records)),"Duplicate policy")
    return tuple(records)


def identity(obs,flags):
    check(type(obs) is Observation21 and type(flags) is tuple and len(flags)==5 and
          all(x is None or type(x) is bool for x in flags),"Unknown event schema")
    h=sha256(serial([obs.tick,obs.exposure,list(flags)]))
    for m in (obs.workspace,obs.wrist,obs.history,obs.previous):
        h.update(m.tobytes())
    return h.hexdigest()


def descriptor(option,budget):
    check(type(option) is Option and np.isfinite(budget) and 0<=budget<=1,"Bad action descriptor")
    xy=(PickupV2(*option.intent).normalized() if option.intent is not None else np.zeros(2))
    return np.asarray([*np.eye(3)[option.index],*xy,*DEST,option.resume,budget],np.float32)


class Perception:
    """Only sensor summaries enter the shared progress GRU."""
    def __init__(self,backbone,progress):
        for net in (backbone,progress):
            check(not net.training and not any(p.requires_grad for p in net.parameters()),"Unfrozen perception")
        self.backbone,self.progress=backbone,progress
        self.memory=None
        self.exposure=None

    @torch.inference_mode()
    def update(self,views,history,previous,flags,refresh):
        check(type(views) is Views21,"Unregistered observations")
        if refresh:
            self.exposure=patches(self.backbone,views.legacy()).mean((-1,-2))[None,None]
        check(self.exposure is not None,"No initial camera exposure")
        def tensor(x):
            return self.exposure.new_tensor(x)[None,None]
        known=tensor([x is not None for x in flags]).bool()
        measurements=tensor([0 if x is None else float(x) for x in flags])
        result=self.progress(self.exposure,tensor(history),tensor(previous),measurements,known,self.memory)
        self.memory=result["hidden"]
        return result["belief"][0,-1]


@dataclass(frozen=True,slots=True)
class Context:
    goal: np.ndarray
    pixel: np.ndarray
    packet: str


class SensorController:
    """One decision per tick, shared across all comparison policies.

    The observer must acknowledge each dispatched target against new sensors.
    The consumer sends only an issued target to the actuator. None is terminal.
    """
    def __init__(self,folder,worker,perception,policy,allowance,menu=None):
        check(type(allowance) is int and allowance>0,"Unbounded decision horizon")
        self.panel=tuple(intents() if menu is None else menu)
        self.worker,self.perception,self.policy=worker,perception,policy
        self.ledger=Dispatcher(folder,worker.identity,Attempt(allowance))
        self.allowance=allowance
        self.previous=None
        self.pending=None

    def issue(self,obs,flags):
        key=identity(obs,flags)
        d=self.ledger
        check(not d.closed and not d.waiting and self.pending is None,"Attempt not ready")
        previous=self.previous
        refresh=obs.tick==obs.exposure
        if previous is None:
            check(refresh,"Fresh entry required")
        else:
            old,applied=previous
            check(obs.tick==old.tick+1 and np.array_equal(old.history[1:],obs.history[:-1]) and
                  np.array_equal(obs.previous,applied),"Noncausal action history")
            if not refresh:
                check(obs.exposure==old.exposure and np.array_equal(obs.wrist,old.wrist) and
                      np.array_equal(obs.workspace,old.workspace),"Changed past exposure")
        views=Views21.observe(obs.workspace,obs.wrist)
        images=views.legacy()
        belief=self.perception.update(views,obs.history,obs.previous,flags,refresh)
        menu=options(d.attempt,self.panel)
        # Evaluate the same candidates from the shared, pre-selection state.
        def admissible(b,o):
            if not o.resume and not refresh:
                return "await_fresh_entry"
            return self.policy.support(b,o,d.attempt,self.allowance)
        def imagine(b,o):
            return self.policy.predict(b,o,d.attempt,self.allowance)
        decision=decide(belief,d.attempt,menu,admissible,imagine,self.policy.value,
                        key,self.worker.identity)
        def propose(o,context):
            if o.resume:
                check(type(context) is Context,"Missing active memory")
                pixel,goal=context.pixel,context.goal
                mode=CONTINUE
            else:
                goal=np.asarray(DEST,np.float32)
                if o.index==0:
                    xyz,axis=pickup_frame(obs.workspace,obs.wrist,obs.history[-1])
                    goal=grasp_goal(dict(tab_xyz=xyz,tab_axis=axis),PickupV2(*o.intent))
                pixel=wrist_points(obs.wrist)
                mode=START if previous is None else SWITCH
            a,b=((0,1),(1,2),(3,2))[o.index]
            packet=ControlV2(obs.history,obs.previous,images[b],images[a],obs.tick,obs.exposure,o.index,goal)
            raw,signature=self.worker.predict(packet,pixel,mode)
            return raw[:8],raw[64:67],Context(goal,pixel,signature)
        target=d.issue(decision,key,obs.history[-1],propose)
        if target is not None:
            self.pending=(obs,target.copy())
        return decision,target

    def acknowledge(self,*,released,failed,terminal):
        check(self.pending is not None and all(type(x) is bool for x in (released,failed,terminal)),
              "Missing sensor receipt")
        self.ledger.observe(released=released,failed=failed,terminal=terminal)
        self.previous=self.pending
        self.pending=None
