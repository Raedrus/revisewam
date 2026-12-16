"""Sensor-to-decision integration for the release-only experiment. No registry or environment."""
from copy import copy
from pathlib import Path
import torch
import numpy as np
from training.revision_v2.contracts import DEST,TICKS,ControlV2,check
from training.revision_v2 import features
from training.revision_v2.feedback import lift_ok
from training.revision_v2.handoff import arrival
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v21.events import OpeningMemory
from training.revision_v21.invocation import Clock
from training.revision_v22.contracts import Observation22,PANEL,digest,serial,load
from training.revision_v22.controller import bounded
from training.revision_v22.events import SKILLS
from training.revision_v22.invocation import Bank,request
from training.revision_v22.planning import Ledger,describe,terminal_value
from training.revision_v224 import worker
from training.revision_v224.model import forecast
from training.revision_v224.common import SEEDS
from . import models as M,sensors as s
from .common import BASE,REPORT

ARMS=('world','direct','retrieval','fixed','swapped','endpoint','center')
MAX=sum(TICKS)


def options_mask(ledger,options,obs,route,floors):
    q=obs.history[-1]
    fresh=obs.exposure==obs.tick
    veto=[ledger.veto(o,fresh) for o in options]
    if not fresh:return veto
    usable=False
    if not ledger.issued[0] and float(q[7:].sum())>=.045:
        try:
            pickup_frame(obs.workspace,obs.wrist,q)
            usable=True
        except (ValueError,RuntimeError):pass
    legal=(usable,bool(lift_ok(q)),arrival(obs.wrist,q) is True)
    for i,opt in enumerate(options):
        j=SKILLS.index(opt.skill)
        if veto[i] or opt.resume:continue
        if not legal[j]:veto[i]='sensor_entry'
        elif route[j]<floors[j]:veto[i]='outside_support'
    return veto


def choose(scores,veto):
    check(len(scores)==len(veto) and np.isfinite(scores).all(),'Incorrect scoring')
    allowed=[i for i,v in enumerate(veto) if v is None and scores[i]>0.]
    return max(allowed,key=lambda i:scores[i]) if allowed else None


def retrieval(mem,visual):
    # Same unrestricted visual evidence as direct. Only same-action route_fit outcomes.
    d=(mem['keys'].flatten(1)-visual.reshape(1,-1).cpu()).square().mean(1)
    values=[]
    for j in range(7):
        ix=torch.where(mem['chosen']==j)[0]
        best=ix[torch.argmin(d[ix])]
        values.append(mem['outcome'][best])
    return torch.stack(values)


class Member:
    def __init__(self,weights,index):
        self.index=index
        self.head=M.frozen(M.Response,weights['response']['both'],device='cuda')
        self.forecast=M.frozen(M.GraspForecast,weights['forecast'],len(weights['forecast']['centres']))
        self.route=M.frozen(M.Router,weights['router'],device='cuda')
        self.direct=M.frozen(M.Direct,weights['direct'])
        self.memory=weights['memory']

    def reset(self):
        self.hidden=None
        self.context=None
        self.actions={}
        self.effect=torch.zeros(9,64,device='cuda')
        self.pay=torch.zeros(9,device='cuda')
        self.remaining=None
        self.hand=None

    def update(self,x):
        z=self.route.encode(x['visual'][None,None].cuda(),x['image'][None,None].cuda().permute(0,1,4,2,3).float()/255.,
                            x['body'][None,None].cuda(),self.hidden)
        self.hidden=z['hidden']
        self.belief=z['state'][:,0]
        self.preference=z['choice'][0,0].softmax(0)
        if self.context is None:
            self.context=self.head.fixture(*(v[None].cuda() for v in x['fixture']))
        self.intent=self.route.option.intent(self.belief,self.context[1],self.belief.new_tensor([DEST]))
        self.hand=self.head.read(tuple(v[None].cuda() for v in x['hand']))
        return self.preference

    def pickups(self,x,menu):
        i=self.index
        prefix=M.prefix(menu,i)
        p=self.forecast(prefix)
        base=self.forecast(M.prefix(menu,i,'direct'))
        outcome,effect=self.head.responses(self.forecast.centres.cuda(),self.context)
        def value(distribution):
            return M.marginal(self.forecast.survival,distribution,outcome.cpu())
        # Exchange only the predicted hold distributions. Keep the original option,
        # support, scene, transport probabilities and scoring function unchanged.
        visual=x['visual']
        direct=self.direct(visual[None],menu['intent'][None,:,-2:])[0].sigmoid()
        fixed=torch.zeros(7)
        fixed[int(self.memory['means'].argmax())]=1.
        center=torch.zeros(7)
        center[1]=1.
        self.effect[:7]=prefix.lift_summary.cuda()
        self.pay[:7]=(p.cuda()@outcome)
        self.actions=dict(world=value(p),direct=direct,fixed=fixed,swapped=value(p.roll(1,0)),
                        endpoint=value(base),retrieval=retrieval(self.memory,visual),center=center)
        return dict(distribution=p.tolist(),dictionary_payoff=outcome.tolist(),
                survival=self.forecast.survival.tolist(),scores={k:v.tolist() for k,v in self.actions.items()})

    def prepare_carry(self,menu):
        fx=s.summary(menu['predictions'][self.index],'main')
        p=self.forecast.carry(torch.cat([self.hand.cpu(),fx],1)).softmax(1)
        outcome,_=self.head.responses(self.forecast.centres.cuda(),self.context)
        self.pay[7]=p.cuda()[0]@outcome
        self.effect[7]=fx[0].cuda()
        return dict(distribution=p[0].tolist(),payoff=float(self.pay[7]))

    def prepare_place(self):
        logits,summary=self.head.query(self.hand,self.context)
        self.remaining=logits[0].sigmoid()
        self.pay[8]=self.remaining.prod()
        self.effect[8]=summary[0]
        return dict(opening=float(self.remaining[0]),withdrawal=float(self.remaining[1]))

    def rank(self,ledger,options,arm):
        x=describe(options,ledger.remaining,MAX,'cuda')
        out=self.route.imagine(self.belief,x[None],self.effect[None])
        branch=out['branch'][0].softmax(1)
        cont=self.route.option.continuation(out['successor'][0]).flatten().sigmoid()
        if ledger.released and self.remaining is not None:
            self.pay[8]=self.remaining[1]
        val=terminal_value(branch,self.pay,cont)
        # At pickup the A specialist integrates its own measured transport estimate
        # exactly once. Option transitions handle continuations and later invocations.
        if not ledger.issued[0] and self.actions:
            val[:7]=self.actions[arm].cuda()
        indices=torch.tensor([0]*7+[1,2],device='cuda')
        score=val*self.preference[indices]
        return score,dict(branch=branch.cpu().tolist(),continuation=cont.cpu().tolist(),
                  value=val.cpu().tolist(),preference=self.preference.cpu().tolist(),
                  intent=self.intent['mean'][0].cpu().tolist())


def cold_carry(service,o):
    # An isolated, already-held observation has its own local clock at zero.
    q=images(o.workspace,o.wrist)
    goal=np.array(DEST,np.float32)
    packet=ControlV2(o.history,o.previous,q[2],q[1],o.tick,o.exposure,1,goal)
    pix=features.wrist_points(o.wrist)
    feat=features.vision(service.net,np.stack([packet.workspace,packet.wrist])[None])
    v=service.vision[1].encode_vision(*(torch.from_numpy(x).cuda() for x in feat)).cpu()
    actor=service.actors[1]
    observed=worker.entry(actor,packet,pix,goal[None],v)
    return dict(predictions=[forecast(observed,actor,service.fk,*service.fits[1,k]) for k in SEEDS])


class ReleaseWAM:
    """Development scope only. Decisions are locked before decode. No next-stage table."""
    def __init__(self,identity,paths):
        self.identity=identity
        self.service=worker.Service()
        self.bank=Bank(paths['actor'],paths['p1'])
        self.bank.live.net=self.service.net
        self.members=[Member(torch.load(p,map_location='cpu',weights_only=True),i)
                        for i,p in enumerate(paths['weights'])]
        check(len(self.members)==3,'All seeds required')
        self.closed=True

    def reset(self,arm):
        check(arm in ARMS and self.closed,'Unexpected restart')
        self.arm=arm
        self.ledger=Ledger(MAX)
        self.bank.live.clock=Clock()
        self.bank.invalid=False
        self.bank.dipped=False
        for m in self.members:m.reset()
        self.pending=self.proposed=self.old=None
        self.closed=False
        self.severe=0
        self.opening=OpeningMemory()
        self.done=False
        self.route=torch.zeros(4)
        self.floor=torch.stack([x.route.floor for x in self.members]).mean(0).cpu()

    def accept(self,o,ack):
        if self.old is None:
            check(ack is None and o.tick==0,'Missing initial exposure')
            return
        target,option,finish=self.proposed
        check(ack is not None and np.array_equal(ack,target),'Changed actuator acknowledgement')
        o.follows(self.old,target)
        if option.skill=='PLACE':
            self.opening.step(*(v[7:].sum(dtype=np.float64) for v in
                               (self.old.history[-1],target,o.history[-1])))
        self.ledger=self.ledger.accepted(option,finish,self.opening.opened_once)
        self.done=finish and option.skill=='PLACE'
        self.proposed=None
        if finish:self.severe=0

    @torch.inference_mode()
    def step(self,o,public_goal,ack):
        check(type(o) is Observation22 and type(public_goal) is tuple and public_goal==DEST and
              not self.closed and self.pending is None,'Only causal observations accepted')
        self.accept(o,ack)
        self.old=o
        options=self.ledger.offers(PANEL)
        fresh=o.exposure==o.tick
        details={}
        if self.done or not self.ledger.remaining:
            k=None
            veto=['end']*9
            scores=[0.]*9
        elif not fresh:
            veto=[self.ledger.veto(x,False) for x in options]
            scores=[float(x.resume) for x in options]
            k=choose(scores,veto)
        else:
            x=s.measured(self.service.net,o)
            self.route=torch.stack([m.update(x) for m in self.members]).mean(0).cpu()
            veto=options_mask(self.ledger,options,o,self.route,self.floor)
            if any(v is None for v in veto[:7]) and not self.ledger.issued[0]:
                menu=s.encode_menu(self.service,o,x['patch'],0)
                details['grasp']=[m.pickups(x,menu) for m in self.members]
                details['intent']=menu['intent'].tolist()
                details['input']=menu['input']
            if veto[7] is None and not options[7].resume:
                menu=(s.encode_menu(self.service,o,x['patch'],1) if o.tick else cold_carry(self.service,o))
                details['carry']=[m.prepare_carry(menu) for m in self.members]
            if veto[8] is None and not options[8].resume:
                details['place']=[m.prepare_place() for m in self.members]
            results=[m.rank(self.ledger,options,self.arm) for m in self.members]
            details['route']=[r[1] for r in results]
            scores=torch.stack([r[0] for r in results]).mean(0).cpu().tolist()
            k=choose(scores,veto)
        result=dict(model=self.identity,tick=o.tick,observation=o.key(),fresh=fresh,arm=self.arm,
                    scores=scores,veto=veto,selected=k,details=details)
        if k is None:
            self.closed=True
            result.update(skill='STOP' if self.done else 'ABSTAIN',intent=None,
                          reason='decoder_finished' if self.done else 'no_supported_positive_option')
            return result
        option=options[k]
        packet,pixel,mode=request(o,option,self.ledger,self.bank.live)
        result.update(skill=option.skill,resume=option.resume,mode=mode,goal=packet.goal.tolist(),
                   intent=[option.intent.x,option.intent.z] if option.intent is not None else None)
        self.pending=digest(serial(result)),option,packet,pixel,mode
        return result

    @torch.inference_mode()
    def decode(self,receipt):
        check(not self.closed and self.pending and self.pending[0]==receipt,'Decision not acknowledged')
        _,option,p,pixel,mode=self.pending
        self.pending=None
        raw,signature=self.bank.predict(p,pixel,mode)
        u,guard=bounded(p.q[-1],raw,self.severe if option.resume else 0)
        self.severe=guard['severe']
        check(np.array_equal(self.bank.live.clock.applied,u),'Inconsistent actuator guard')
        self.closed=bool(guard['veto'])
        if not self.closed:self.proposed=u.copy(),option,guard['event']==1
        return dict(receipt=receipt,wire=signature,actor=self.bank.identity,raw=raw.tolist(),
                    target=u.tolist(),guard=guard)
