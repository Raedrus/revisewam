"""Version 2.2 option lifecycle. No ordering table or scheduled skill parameter.

The backend for the full-task bundle must supply a qualified sensor instrument
and per-option policy-coupled predictors. Until then, use offline tests only.
"""
from dataclasses import dataclass,asdict
import numpy as np
import torch
from training.revision_v2.contracts import ControlV2, DEST, check, digest, serial
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v21.events import OpeningMemory
from training.revision_v21.invocation import START, SWITCH, CONTINUE
from .contracts import Observation22
from .events import SKILLS
from .encoder import proprio
from .controller import bounded
from .planning import Ledger


@dataclass(frozen=True,slots=True)
class Ack:
    packet:str
    target:np.ndarray
    write:int


class ReviseWAM22:
    """One live attempt. Immutable identity incorporates model, guards and actor weights."""
    def __init__(self,bundle,ledger_path):
        from .journal import Journal
        check(bundle.qualified and bundle.identity and len(bundle.identity)==64
              and bundle.motor.identity==bundle.actor_key and bundle.limit>0,
              'Missing deployment qualification')
        for net in (bundle.belief,bundle.trunk):
            check(not net.training and not any(p.requires_grad for p in net.parameters()),
                  'Mutable control bundle')
        self.model=bundle
        self.journal=Journal(ledger_path,bundle.identity)
        self.ledger=Ledger(bundle.limit)
        self.memory=None
        self.pending=None
        self.closed=False
        self.severe=0
        self.goal=self.pixel=self.handoff=None
        self.adjustment=(0.,0.)
        self.opening=OpeningMemory()
        self.model.encoder.clear()

    def _accept(self,o,ack):
        if self.pending is None:
            check(o.tick==0 and ack is None,'Unexpected initial acknowledgement')
            return
        old,target,option,finish=self.pending
        check(type(ack) is Ack and ack.packet==old.key() and ack.write==old.tick
              and np.array_equal(ack.target,target),'Missing target readback')
        o.follows(old,target)
        if option.skill=='PLACE':
            self.opening.step(old.history[-1,7:].sum(),target[7:].sum(),o.history[-1,7:].sum())
        self.ledger=self.ledger.accepted(option,finish,self.opening.opened_once)
        self.journal.append('ack',old.tick,dict(write=ack.write,target=ack.target.tolist(),next=o.key()))
        self.pending=None
        if finish:
            self.severe=0
            self.handoff=None

    @torch.inference_mode()
    def step(self,observation,public_goal,prior_ack):
        check(not self.closed and type(observation) is Observation22 and
              type(public_goal) is tuple and public_goal==DEST,'Invalid step')
        # No second attempt after a decoder or receipt failure.
        self.closed=True
        o=observation
        self._accept(o,prior_ack)
        model=self.model
        exposure=model.encoder.read(o)
        fresh=o.tick==o.exposure
        sensors=model.instrument.measure(o,exposure,self.ledger)
        body=exposure.legacy.new_tensor(proprio(o,sensors.flags))
        encoded=model.belief(exposure.legacy.mean((-1,-2))[None,None],exposure.hand[None,None],
                             body[None,None],self.memory)
        self.memory=encoded['hidden']
        state=encoded['state'][:,0]
        opts=self.ledger.offers(model.panel)
        outputs=None
        if self.ledger.closed or not self.ledger.remaining:
            decision=dict(index=None,skill='STOP',reason='closed_or_exhausted')
        elif sensors.terminal:
            check(0<=model.terminal_threshold<=1,'Missing terminal calibration')
            confidence=float(encoded['completion'].sigmoid().item())
            stop=confidence>=model.terminal_threshold
            decision=dict(index=None,skill='STOP' if stop else 'ABSTAIN',completion=confidence,
                          reason='terminal_agreement' if stop else 'terminal_disagreement')
        elif not fresh and self.ledger.active is None:
            decision=dict(index=None,skill='ABSTAIN',reason='entry_exposure_required')
        elif not fresh:
            k=next(i for i,v in enumerate(opts) if v.resume)
            veto=self.ledger.veto(opts[k],False) or sensors.veto(opts[k])
            decision=dict(index=k if veto is None else None,skill=opts[k].skill if veto is None else 'ABSTAIN',
                          reason=veto or 'revalidated_continuation')
        else:
            fixture=model.trunk.fixture(exposure.local[None],exposure.context[None])
            # The restricted forecaster has no access to the task belief or fixture.
            forecast=model.pickup.predict(exposure.pickup(),o.history.copy(),o.previous.copy(),
                                          opts,public_goal)
            denied=[self.ledger.veto(opt,True) or sensors.veto(opt) for opt in opts]
            outputs=model.effects.imagine(o,opts,model.motor.snapshot(),self.ledger,state,denied)
            blocked=[reason or result for reason,result in zip(denied,outputs.veto,strict=True)]
            decision=model.trunk.compare(state,fixture,outputs.summary,self.ledger,model.panel,
                blocked,model.limits,forecast,model.dictionary,model.evidence,fresh=True,
                maximum=model.limit,refine=model.refine,change_coarse=model.change_coarse,
                remaining=int(self.opening.opened_once),
                handoff=self.handoff if self.handoff is not None else sensors.handoff)
        index=decision['index']
        option=None if index is None else opts[index]
        expected=None
        if option is not None:
            check(not self.ledger.veto(option,fresh) and not sensors.veto(option)
                  and option.skill==decision['skill'],'Ineligible dispatch')
            if fresh:
                check(outputs is not None and not blocked[index] and outputs.evidence[index] is not None,
                      'Missing selected consequence')
                expected=outputs.evidence[index]
                check(not option.resume or self.adjustment==expected.adjustment,'Resumed goal drift')
                self.adjustment=expected.adjustment
            if not option.resume:
                self.severe=0
                self.pixel=wrist_points(o.wrist)
                self.goal=np.array(public_goal,np.float32)
                if option.skill=='GRASP':
                    xyz,axis=pickup_frame(o.workspace,o.wrist,o.history[-1])
                    self.goal=grasp_goal(dict(tab_xyz=xyz,tab_axis=axis),option.intent)
                if option.skill=='PLACE':
                    check(sensors.handoff is not None,'Unmeasured PLACE')
                    self.handoff=sensors.handoff
        menu=[dict(skill=x.skill,resume=x.resume,goal=([x.intent.x,x.intent.z] if x.intent else None))
              for x in opts]
        self.journal.append('decision',o.tick,dict(model=model.identity,packet=o.key(),options=menu,
            selection=decision,goal=self.goal.tolist() if option is not None else None,
            adjustment=self.adjustment if option is not None else None,
            effects=[asdict(e) if e else None for e in outputs.evidence] if outputs else None))
        if option is None:
            self.journal.close()
            return decision,None
        mode=CONTINUE if option.resume else START if not sum(self.ledger.issued) else SWITCH
        i=SKILLS.index(option.skill)
        v=images(o.workspace,o.wrist)
        a,b=((0,1),(1,2),(3,2))[i]
        packet=ControlV2(o.history,o.previous,v[b],v[a],o.tick,o.exposure,i,self.goal.copy())
        raw,signature=model.motor.predict(packet,self.pixel.copy(),mode,self.adjustment)
        if expected is not None:
            try:
                expected.confirm(signature,raw)
            except ValueError:
                self.journal.append('veto',o.tick,dict(reason='preview_disagreement',wire=signature,
                                                        emitted=digest(raw.tobytes())))
                self.journal.close()
                raise
        target,guard=bounded(o.history[-1],raw,self.severe)
        self.severe=guard['severe']
        self.journal.append('proposal',o.tick,dict(model=model.actor_key,raw=raw.tolist(),wire=signature,
            mode=mode,bounded=target.tolist(),**guard))
        if guard['veto']:
            self.journal.close()
            return decision,None
        self.pending=(o,target.copy(),option,guard['event']==1)
        self.closed=False
        return decision,target
