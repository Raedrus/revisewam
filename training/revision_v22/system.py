"""A single consequence-based decision surface for all skills.

This is the model boundary, independent of the one-skill M1 pilot. The caller
must supply calibrated sensor evidence and the actual actor's predicted effects.
No phase ID, requested winner or next-skill index is accepted.
"""
from dataclasses import dataclass
import torch
from torch import nn
from training.revision_v2.contracts import check,DEST
from training.world_model.models_v21 import Place21,ResponseExtension21
from training.revision_v21.pools import PickupPrefix
from training.revision_v21.fit_place import Evidence
from .archive import Dictionary
from .belief import TaskBelief
from .planning import Ledger,OptionModel,describe,terminal_value,select
from .placement import integrate, observed
from .revision import Factors,explain,distribution
from .forecast import RestrictedPrior,SceneResidual


@dataclass(frozen=True)
class ForecastInputs:
    pickup:PickupPrefix
    coarse:torch.Tensor
    support:torch.Tensor

    def __post_init__(self):
        check(type(self.pickup) is PickupPrefix and self.coarse.ndim==2 and
              self.coarse.shape[0]==len(self.pickup.pickup_key) and not self.coarse.requires_grad
              and self.support.shape==(len(self.coarse),) and self.support.dtype==torch.bool,
              'Only frozen, supported A predictions')
        distribution(self.coarse)


class ForecastRevision(nn.Module):
    """The restricted service has no B module, global task belief or reward arguments."""
    def __init__(self,valid):
        super().__init__()
        self.prior=RestrictedPrior(valid)
        self.response=SceneResidual(valid.shape)
        self.coarse=SceneResidual(valid.shape[:1])

    def forward(self,inputs):
        check(type(inputs) is ForecastInputs,'Typed forecasts only')
        p=inputs.coarse
        r=self.prior(inputs.pickup).detach()
        P=self.coarse(inputs.pickup,p)
        R=self.response(inputs.pickup,r)
        return p,r,P,R


class DecisionTrunk(nn.Module):
    """One frozen option model, with explicit activation of each certified repair."""
    def __init__(self,option,reader,forecast):
        super().__init__()
        check(type(option) is OptionModel and type(forecast) is ForecastRevision
              and type(reader) in (Place21,ResponseExtension21),'Unknown model')
        self.option=option
        self.reader=reader
        self.forecast=forecast

    def fixture(self,local,context):
        module=self.reader if type(self.reader) is Place21 else self.reader.base
        return module.encode_fixture(local,context)

    @torch.no_grad()
    def compare(self,belief,fixture,summary,ledger,panel,available,limits,inputs,dictionary,
                evidence,*,fresh,maximum,refine=False,change_coarse=False,remaining=0,
                continuation=None, handoff=None):
        check(not self.training and not any(p.requires_grad for p in self.parameters()),
              'Cannot plan with mutable models')
        check(type(dictionary) is Dictionary and type(evidence) is Evidence and
              type(ledger) is Ledger and type(fresh) is bool,'Incomplete model packet')
        options=ledger.offers(panel)
        n=len(options)
        check(len(available)==n and belief.shape==(1,64) and summary.shape==(n,64)
              and inputs.coarse.shape[0]==n and
              torch.equal(self.forecast.prior.valid,dictionary.valid),'Changed support')
        descriptor=describe(options,ledger.remaining,maximum,belief.device)
        check(not refine or type(self.reader) is ResponseExtension21,'No new target before discovery')
        suggestion=self.option.intent(belief,fixture[1],belief.new_tensor([DEST]))
        outcome=self.option(belief,descriptor[None],summary[None])
        branch=outcome['branch'][0].softmax(-1)
        # P_place already includes the probability of reaching an eligible placement.
        # The q terms are strictly conditional, never a second survival factor.
        expanded=tuple(x.expand(n,*x.shape[1:]) for x in fixture)
        q=integrate(self.reader,dictionary,expanded,outcome['place'][0],evidence,0)
        station=next(i for i,o in enumerate(options) if o.skill=='PLACE')
        available=list(available)
        if remaining:
            check(ledger.released and options[station].resume and
                  all(ledger.veto(o,fresh) for o in options if o.skill!='PLACE'),
                  'Cannot skip future opening or withdrawal')
        if handoff is None:
            available[station]='no_measured_handoff'
        else:
            # Measured hand information only enters this immediate placement.
            # It must be the entry packet cached through withdrawal, never a
            # future wrist code substituted into grasp or transport forecasts.
            actual=observed(self.reader,handoff,fixture,
                            outcome['place'][0,station:station+1],evidence,remaining)
            q[station]=actual[0]
        p,r,P,R=self.forecast(inputs)
        prior=Factors(branch[:,1],p,r,q,dictionary.seal)
        full=Factors(branch[:,1],P if change_coarse else p,R if refine else r,q,dictionary.seal)
        # Use the separately calibrated leaf at a truncated nonterminal horizon.
        leaf=self.option.continuation(outcome['successor'][0]).squeeze(-1).sigmoid()
        if ledger.remaining<=1:
            leaf=torch.zeros_like(leaf)
        elif continuation is not None:
            check(continuation.shape==(n,) and not continuation.requires_grad,'Invalid continuation')
            leaf=continuation
        pay=terminal_value(branch,(full.p*(full.r*q).sum(-1)).sum(-1),leaf)
        old=terminal_value(branch,(p*(r*q).sum(-1)).sum(-1),leaf)
        # A measured PLACE does not require pickup-archive support. It has its
        # own observed entry, supervised response and capability checks.
        vetoes=[reason or (None if supported or i==station else 'no_archive_support')
                for i,(supported,reason) in enumerate(zip(inputs.support.tolist(),available,strict=True))]
        # One deterministic model has no independently estimated disagreement.
        # Only accept capability limits calibrated under that same convention.
        result=select(options,ledger,fresh,pay,outcome['legal'][0],torch.zeros_like(pay),limits,vetoes)
        mask=torch.tensor([v is None for v in result['reasons']],device=pay.device)
        effect=explain(prior,full,mask) if mask.any() else None
        if effect is not None:
            # The handoff-only bound cannot stand in for the full decision margin.
            # The shared continuation is identical on each side, but can vary by action.
            i=old.masked_fill(~mask,-torch.inf).argmax()
            margin=old[i]-old
            radius=effect['radius']
            rivals=mask.clone()
            rivals[i]=False
            fixed=bool(rivals.any() and (margin[rivals]>radius[rivals]+radius[i]+1.e-6).all())
            revised=pay.masked_fill(~mask,-torch.inf).argmax()
            check(not fixed or revised==i,'False full-action certificate')
            result.update(incumbent=int(i),relative_gain=float(pay[revised]-pay[i]),
                          fixed=fixed,coarse=effect['coarse'].tolist(),within=effect['within'].tolist(),
                          radius=radius.tolist(),prior=[float(val) if ok else None for val,ok in zip(old,mask,strict=True)])
        result.update(branches=branch.tolist(),continuations=leaf.tolist(),
                      duration=outcome['duration'][0].tolist(),direct=outcome['direct'][0].tolist(),
                      proposal={k:t[0].tolist() for k,t in suggestion.items()},
                      capability=outcome['legal'][0].sigmoid().tolist(),
                      bernoulli_sd=(pay*(1-pay)).clamp_min(0).sqrt().tolist(),
                      epistemic_sd=None,forecast_basis=dictionary.seal,
                      p=full.p.tolist(),r=full.r.tolist(),q=full.q.tolist())
        return result
