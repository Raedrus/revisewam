"""Bind the causal PLACE sensor reference across WAM comparison and dispatch.

This module supplies interfaces for ReviseWAM22. It never supplies the task
decision, the qualification bit, an alternative action or a live write.
"""
from dataclasses import dataclass,replace
import numpy as np
import torch
from training.revision_v2.contracts import DEST,ControlV2,check,fingers
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import images
from training.revision_v21.invocation import START,SWITCH,CONTINUE
from .contracts import Observation22,digest,serial
from .effects import Effects,PolicyEffects
from .encoder import Exposure
from .events import SKILLS
from .handoff import candidate,assess
from .invocation import Snapshot,request
from .planning import Ledger
from .release_bank import OpticalBank,OpticalSnapshot,bind,stamp


CODE_ID=digest(__file__)


@dataclass(frozen=True,slots=True)
class Reading:
    frame_key:str
    parameters:tuple|None
    denial:str|None

    def __post_init__(self):
        check(len(self.frame_key)==64 and (self.parameters is not None)==(self.denial is None),
              'Incomplete optical evidence')
        if self.parameters is not None:
            check(type(self.parameters) is tuple and len(self.parameters)==6 and
                  np.isfinite(self.parameters).all(),'Malformed optical pose')


def measure(o,ledger,radii):
    check(type(o) is Observation22 and type(ledger) is Ledger,'Causal observation and budget required')
    key=o.key()
    if o.tick!=o.exposure or ledger.issued[2] or ledger.closed or ledger.released or not ledger.remaining:
        return Reading(key,None,'no_fresh_place_entry')
    optical=candidate(o.wrist,o.workspace,o.history)
    gate=assess(optical,o.history,radii)
    if gate['admit'] is not True:
        return Reading(key,None,gate['reason'])
    return Reading(key,tuple(optical['parameters'][:6]),None)


@dataclass(frozen=True,slots=True)
class ConditionedSnapshot:
    preview:OpticalSnapshot
    reading:Reading


@dataclass(frozen=True,slots=True)
class Measurement:
    base:object
    reading:Reading
    handoff:tuple|None

    @property
    def flags(self):return self.base.flags

    @property
    def terminal(self):return self.base.terminal

    def veto(self,option):
        prior=self.base.veto(option)
        if prior is not None:return prior
        if option.skill=='PLACE' and not option.resume:return self.reading.denial
        return None


class FusedInstrument:
    """Compose with the existing causal predicates. No new permission on an existing veto."""
    def __init__(self,predicates,motor):
        self.predicates=predicates
        self.motor=motor

    def measure(self,o,exposure,ledger):
        check(type(exposure) is Exposure,'Missing sensor encodings')
        base=self.predicates.measure(o,exposure,ledger)
        reading=self.motor.observe(o,ledger)
        hand=None
        if reading.parameters is not None:
            measured=fingers(o.history,np.arange(o.tick-4,o.tick+1),o.tick)
            hand=exposure.hand_reader(exposure.hand.new_tensor(measured))
        return Measurement(base,reading,hand)


class CausalMotor:
    """Prepare exactly one observation for the same-tick preview and dispatch."""
    def __init__(self,bank,radii):
        check(type(bank) is OpticalBank and not bank.invalid and bank.live.clock.last is None,'Fresh bank required')
        self.bank=bank
        self.radii={k:{x:v[x] for x in ('eligible','radius')} for k,v in radii.items()}
        self.identity=digest(serial(['optical-control-v1',bank.identity,self.radii,CODE_ID]))
        self.observation=self.reading=None
        self.last=-1

    def observe(self,o,ledger):
        check(self.observation is None and type(o) is Observation22 and o.tick==self.last+1,
              'Duplicate, future or unacknowledged motor packet')
        self.reading=measure(o,ledger,self.radii)
        self.observation=o
        return self.reading

    def snapshot(self):
        check(self.observation is not None and self.observation.key()==self.reading.frame_key,'Missing sensor lock')
        return ConditionedSnapshot(self.bank.snapshot(),self.reading)

    def predict(self,p,pixel,mode,extra):
        o,r=self.observation,self.reading
        self.observation=self.reading=None
        check(o is not None and type(p) is ControlV2 and mode in (START,SWITCH,CONTINUE) and
              o.key()==r.frame_key and o.tick==p.tick and o.exposure==p.observed and
              np.array_equal(p.q,o.history) and np.array_equal(p.previous,o.previous),'Changed sensor or clock')
        a,b=((0,1),(1,2),(3,2))[p.stage]
        crops=images(o.workspace,o.wrist)
        check(np.array_equal(p.workspace,crops[a]) and np.array_equal(p.wrist,crops[b]),
              'Image substitution at dispatch')
        params=None
        if mode!=CONTINUE:
            check(np.array_equal(pixel,wrist_points(o.wrist)),'Entry measurement substitution')
            if p.stage==2:
                check(r.parameters is not None,'Unadmitted PLACE')
                params=r.parameters
        self.last=o.tick
        return self.bank.predict(p,pixel,mode,extra,params)


def prepare(o,options,motor,ledger,denied):
    """Create the exact Snapshot expected by the pinned effect model, on a private fork."""
    check(type(motor) is ConditionedSnapshot and type(motor.preview) is OpticalSnapshot and
          motor.reading.frame_key==o.key() and len(denied)==len(options)
          and o.tick==o.exposure,'Stale or unmatched preview')
    indices=[i for i,op in enumerate(options) if op.skill=='PLACE']
    check(len(indices)==1,'Expected one PLACE option')
    i=indices[0]
    op=options[i]
    frozen=Snapshot(motor.preview.bank,motor.preview.dipped)
    veto=list(denied)
    optical=b''
    if not op.resume and not veto[i] and not ledger.veto(op,True):
        if motor.reading.denial is not None:
            veto[i]=motor.reading.denial
        else:
            packet,_,mode=request(o,op,ledger,frozen.bank)
            optical=bind(frozen.bank,packet,mode,motor.reading.parameters,motor.preview.model)
    return frozen,tuple(veto),optical


def bind_proofs(options,result,frozen,motor,wire):
    check(len(options)==len(result.evidence),'Missing proposal')
    proof=[]
    for opt,item in zip(options,result.evidence,strict=True):
        if item is None:
            proof.append(None)
            continue
        actors=frozen.bank.actors[SKILLS.index(opt.skill)]
        key=stamp(motor.preview.identity,item.wire,wire if opt.skill=='PLACE' else b'',actors)
        proof.append(replace(item,wire=key))
    return Effects(result.summary,result.veto,tuple(proof))


class OpticalEffects(torch.nn.Module):
    """Use PolicyEffects unchanged, including masked options, actual physics proxy and budget."""
    def __init__(self,model):
        super().__init__()
        check(type(model) is PolicyEffects,'Expected the policy-coupled effect model')
        self.model=model

    @torch.inference_mode()
    def imagine(self,o,options,motor,ledger,belief,denied):
        check(not self.training and not any(p.requires_grad for p in self.parameters()),'Unfrozen effects')
        frozen,veto,wire=prepare(o,options,motor,ledger,denied)
        result=self.model.imagine(o,options,frozen,ledger,belief,veto)
        return bind_proofs(options,result,frozen,motor,wire)
