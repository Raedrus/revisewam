"""Causal sensor and action interface for the temporal PLACE candidate."""
from dataclasses import replace
import numpy as np
import torch
from training.revision_v2.contracts import check,digest,serial
from .dynamics import Imagination
from .effects import PolicyEffects,Effects
from .invocation import Snapshot,request
from .optical_control import CausalMotor,ConditionedSnapshot
from .temporal_bank import TemporalSnapshot,TemporalBank,prepare,stamp
from .temporal_bridge import TemporalImagination

CODE=digest(__file__)


class TemporalMotor(CausalMotor):
    def __init__(self,bank,radii):
        check(type(bank) is TemporalBank and not bank.invalid and bank.live.clock.last is None,
              'Fresh temporal bank required')
        self.bank=bank
        self.radii={k:{x:v[x] for x in ('eligible','radius')} for k,v in radii.items()}
        self.identity=digest(serial(['temporal-control-v1',bank.identity,self.radii,CODE]))
        self.observation=self.reading=None
        self.last=-1


class TemporalEffects(PolicyEffects):
    """Use the same policy comparison and controller budgets with a private temporal history."""
    def __init__(self,models,fk,baseline_delta,controller=None,endpoint_only=False):
        torch.nn.Module.__init__(self)
        check(len(models)==3 and all(type(m) is t and m.skill==j for j,(m,t) in
              enumerate(zip(models,(Imagination,Imagination,TemporalImagination),strict=True))),
              'Need actor-compatible dynamics for all three skills')
        check(len(baseline_delta)==3 and np.isfinite(baseline_delta).all() and type(endpoint_only) is bool,
              'Missing baseline or invalid control')
        self.models=torch.nn.ModuleList(models)
        self.fk=fk
        self.controller=controller
        self.baseline_delta=tuple(baseline_delta)
        self.endpoint_only=endpoint_only

    @torch.inference_mode()
    def imagine(self,o,options,motor,ledger,belief,denied):
        check(type(motor) is ConditionedSnapshot and type(motor.preview) is TemporalSnapshot and
              motor.reading.frame_key==o.key() and o.tick==o.exposure and len(denied)==len(options)
              and not self.training and not any(p.requires_grad for p in self.parameters()),
              'Unfrozen or stale comparison')
        indices=[i for i,opt in enumerate(options) if opt.skill=='PLACE']
        check(len(indices)==1,'Missing or duplicated PLACE option')
        i=indices[0]
        op=options[i]
        preview=motor.preview
        branch=Snapshot(preview.bank,preview.dipped)
        veto=list(denied)
        wire=b''
        if not veto[i] and not ledger.veto(op,True):
            if not op.resume and motor.reading.denial is not None:
                veto[i]=motor.reading.denial
            else:
                packet,_,mode=request(o,op,ledger,branch.bank)
                wire=prepare(branch.bank,packet,mode,None if op.resume else motor.reading.parameters,
                             preview.reference,preview.motion)
        result=super().imagine(o,options,branch,ledger,belief,veto)
        proofs=tuple(None if item is None else
                     replace(item,wire=stamp(preview.identity,item.wire,wire if j==i else b''))
                     for j,item in enumerate(result.evidence))
        return Effects(result.summary,result.veto,proofs)
