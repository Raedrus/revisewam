"""Compute consequences from cloned actor histories. Return no executable command."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from training.revision_v2.contracts import check, TICKS, digest
from training.revision_v2.actors import point_design
from .invocation import Snapshot,request
from .events import SKILLS
from .dynamics import Imagination
from .motor import CarryGoal,GOAL


@dataclass(frozen=True,slots=True)
class Prediction:
    wire:str
    proposal:str
    adjustment:tuple
    windows:tuple
    simulated:int
    summary_hash:str

    def confirm(self,wire,raw):
        check(self.wire==wire and self.proposal==digest(raw.tobytes()),
              'Motor or observation changed between comparison and dispatch')


@dataclass(frozen=True,slots=True)
class Effects:
    summary:torch.Tensor
    veto:tuple
    evidence:tuple


def adjustment(o,p,pixel,mode,bank,controller,baseline_delta):
    if p.stage!=1:
        return (0.,0.),None
    actor=bank.actors[1][0]
    extra=(0.,0.)
    if isinstance(actor,CarryGoal):
        from .invocation import CONTINUE
        if mode==CONTINUE:
            return actor.offset,None
        check(controller is not None,'Missing sensor-conditioned CARRY model')
        result=controller(o.wrist,o.workspace,o.history)
        if 'reason' in result:
            return None,result['reason']
        extra=GOAL.unpack(GOAL.pack(*result['extra']))
    else:
        check(controller is None,'Incompatible CARRY actor')
    # Reference is the original BC05 endpoint, which includes a learned
    # wrist-dependent displacement. Bound changes relative to that endpoint.
    x=point_design(torch.from_numpy(pixel))[:3].numpy().astype(float)
    total=float(x@np.asarray(baseline_delta))+extra[0]
    if not math.isfinite(total) or abs(total)>12 or abs(extra[1])>8:
        return None,'range_stop'
    return extra,None


class PolicyEffects(nn.Module):
    def __init__(self,models,fk,baseline_delta,controller=None,endpoint_only=False):
        super().__init__()
        check(len(models)==3 and all(type(m) is Imagination and m.skill==j for j,m in enumerate(models)),
              'One dynamics model per actor')
        self.models=nn.ModuleList(models)
        self.fk=fk
        self.controller=controller
        check(len(baseline_delta)==3 and np.isfinite(baseline_delta).all(),'Missing CARRY reference')
        self.baseline_delta=tuple(baseline_delta)
        self.endpoint_only=endpoint_only

    @torch.inference_mode()
    def imagine(self,o,options,motor,ledger,belief,denied):
        check(type(motor) is Snapshot and not self.training and not any(x.requires_grad for x in self.parameters())
              and belief.shape==(1,64) and len(denied)==len(options) and o.exposure==o.tick,
              'A frozen causal snapshot is required')
        summary=belief.new_zeros(len(options),64)
        veto=list(denied)
        audit=[None]*len(options)
        for i,opt in enumerate(options):
            stage=SKILLS.index(opt.skill)
            veto[i]=ledger.veto(opt,True) or veto[i]
            if veto[i]:continue
            p,x,mode=request(o,opt,ledger,motor.bank)
            extra,why=adjustment(o,p,x,mode,motor.bank,self.controller,self.baseline_delta)
            if why:
                veto[i]=why
                continue
            simulated=motor.predict(p,x,mode,belief,extra)
            steps=min(ledger.remaining,TICKS[stage]-ledger.issued[stage])
            out=self.models[stage](simulated.actors,self.fk,simulated.state,steps,
                                   endpoint_only=self.endpoint_only)
            if bool(out['invalid'].item()):
                veto[i]='invalid_imagination'
            value=out['summary'][0]
            check(torch.isfinite(value).all(),'Nonfinite option summary')
            summary[i]=value
            audit[i]=Prediction(simulated.wire,simulated.proposal,tuple(extra),
                       tuple(out['windows']),out['ticks'],digest(value.cpu().contiguous().numpy().tobytes()))
        return Effects(summary,tuple(veto),tuple(audit))


def swap_futures(options,effects,a,b):
    """Causal intervention. Preserve identities, support, live command hashes and costs."""
    check(a!=b and all(0<=i<len(options) and not effects.veto[i] and effects.evidence[i] is not None
                       for i in (a,b)),'Two supported choices are required')
    x=effects.summary.clone()
    x[[a,b]]=x[[b,a]]
    return Effects(x,effects.veto,effects.evidence)
