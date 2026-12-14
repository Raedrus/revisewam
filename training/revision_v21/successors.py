"""Candidate-specific backups over frozen option models and a K=0 seat head.

This adapter accepts learned *option-exit* predictions. An exit in the
continuation branch ends the selected invocation and starts a fresh decision.
Interrupted live invocations retain their real memory via SensorController.
No calibrated model bundle is shipped with this adapter.
"""
from dataclasses import dataclass,replace
import math
import numpy as np
import torch
from training.revision_v2.contracts import check
from training.world_model.models_v21 import Place21
from .fit_place import Evidence
from .capability import Calibration
from .router import Attempt,Future,evaluate
from .belief import Consequences21
from .route_control import Perception,options,descriptor
from .views import fixture_batch


@dataclass(frozen=True,slots=True)
class Belief:
    state: torch.Tensor
    fixture: tuple

    def __post_init__(self):
        check(self.state.shape==(64,) and len(self.fixture)==2 and
              self.fixture[0].shape==(1,4,32) and self.fixture[1].shape==(1,32) and
              all(not v.requires_grad and torch.isfinite(v).all() and v.device==self.state.device
                  for v in (self.state,*self.fixture)),"Invalid causal context")


class GroundedPerception(Perception):
    def __init__(self,backbone,progress,place):
        super().__init__(backbone,progress)
        check(type(place) is Place21 and place.rectangular and not place.training and
            not any(p.requires_grad for p in place.parameters()),"Freeze placement first")
        self.place=place

    @torch.inference_mode()
    def update(self,views,history,previous,flags,refresh):
        b=super().update(views,history,previous,flags,refresh)
        if refresh:
            self.fixture=self.place.encode_fixture(*fixture_batch(self.backbone,[views]))
        return Belief(b,self.fixture)


@dataclass(frozen=True,slots=True)
class Branch:
    belief: Belief
    attempt: Attempt
    allowance: int
    depth: int


def frozen(net):
    return not net.training and all(not p.requires_grad for p in net.parameters())


class SuccessorPolicy:
    """No direct classification path. Feasibility and scoring share no targets."""
    def __init__(self,ensemble,place,training_evidence,limits,menu,horizon=3,weight=1.):
        check(len(ensemble)==3 and len({id(m) for m in ensemble})==3 and
              all(type(m) is Consequences21 and not m.blind and frozen(m) for m in ensemble),
              "Require the three frozen option models")
        check(type(place) is Place21 and place.rectangular and frozen(place)
              and type(training_evidence) is Evidence and training_evidence.qualified[2],
              "Require geometric seating evidence")
        check(type(horizon) is int and 1<=horizon<=3 and math.isfinite(weight) and weight>=0,
              "Unbounded backup")
        check(all(type(x) is Calibration and x.groups>0 and x.negatives>0 and x.false_accepts==0
                  and math.isfinite(x.cutoff) for x in limits.values()),"Unsupported capability")
        self.models=tuple(ensemble)
        self.place=place
        self.evidence=training_evidence
        self.limits=dict(limits)
        self.menu=tuple(menu)
        self.horizon=horizon
        self.weight=weight

    @torch.inference_mode()
    def predictions(self,b,o,a,total):
        check(type(b) is Belief and 0<a.decisions<=total and a.permits(o),"Unsupported action history")
        candidate=b.state.new_tensor(descriptor(o,a.decisions/total))[None,None]
        return [model(b.state[None],candidate) for model in self.models]

    @torch.inference_mode()
    def support(self,b,o,a,total):
        if o not in self.limits:
            return "no_independent_calibration"
        p=self.predictions(b,o,a,total)
        probs=torch.stack([t["feasibility"].sigmoid().squeeze() for t in p])
        if not self.limits[o].admitted(float(probs.mean()),float(probs.std(unbiased=False)),self.weight):
            return "outside_capability"
        return None

    @torch.inference_mode()
    def predict(self,b,o,a,total,depth=None):
        check(self.support(b,o,a,total) is None,"No unsupported backup")
        depth=self.horizon if depth is None else depth
        ps=self.predictions(b,o,a,total)
        entries=[]
        # Exit logits describe mutually exclusive events. An invocation of
        # GRASP or CARRY cannot itself perform a placement. Completion of an
        # entire PLACE invocation exhausts the placement attempt.
        placement=o.skill=="PLACE"
        # At a measured, admitted PLACE entry the placement scorer already
        # includes failures to open and withdraw. Do not charge exit twice.
        valid=b.state.new_tensor([not placement,placement,not placement],dtype=torch.bool)
        immediate=[]
        for item in ps:
            logits=item["exit_logits"][0,0].masked_fill(~valid,-torch.inf)
            prob=logits.softmax(-1)
            seat=0.
            child=None
            if placement:
                raw=self.place.score(item["hold"][:,0],b.fixture,item["place"][:,0])
                # When release is already confirmed integrate only the
                # remaining conditional events. No new attempt may start.
                cut=1 if a.released else 0
                seat=float(self.evidence.logits(raw)[0,cut:].sigmoid().prod())
            else:
                issued=list(a.issued)
                issued[o.index]+=1
                new=replace(a,issued=tuple(issued),active=None,consecutive=0,decisions=a.decisions-1)
                child=Branch(Belief(item["next"][0,0],b.fixture),new,total,depth-1)
            entries.append((prob,seat,child))
            immediate.append(float(prob[1])*seat+float(prob[2]))
        spread=float(np.std(immediate))
        return tuple(Future(*prob.tolist(),seat,child,uncertainty=spread,cost=1.) for prob,seat,child in entries)

    @torch.inference_mode()
    def value(self,branch,remaining):
        check(type(branch) is Branch and branch.attempt.decisions==remaining,"History mismatch")
        if remaining<=0 or branch.depth<=0:
            return 0.
        b,a,total=branch.belief,branch.attempt,branch.allowance
        values=[0.]
        for opt in options(a,self.menu):
            if not a.permits(opt) or self.support(b,opt,a,total) is not None:
                continue
            futures=self.predict(b,opt,a,total,branch.depth)
            next_values=[self.value(f.successor,remaining-1) if f.p_continue>0 else 0. for f in futures]
            values.append(evaluate(futures,next_values))
        return max(values)
