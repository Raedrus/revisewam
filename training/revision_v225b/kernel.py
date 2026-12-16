"""Predict a distribution of actual observed hold packets rather than assigning one of four medoids."""
import torch
from training.revision_v2.contracts import check
from training.revision_v225 import models as m
from training.revision_v225.inference import Member

METHODS=('matched','direct','swapped','parent')


def distance(a,b):
    return torch.cdist(a.flatten(1),b.flatten(1),compute_mode='donot_use_mm_for_euclid_dist')


def scale(x):
    median=distance(x,x).median()
    check(float(median)>0,'Degenerate visual metric')
    return median


def conditional(energy,labels):
    """One probability distribution per action. Missing actions do not inherit another hold."""
    check(energy.shape==(7,len(labels)) and torch.isfinite(energy).all(),'Bad local cost')
    eligible=torch.arange(7,device=energy.device)[:,None]==labels[None]
    check(eligible.any(1).all(),'Incomplete action archive')
    table=torch.softmax(-energy.masked_fill(~eligible,torch.inf),dim=1)
    check(torch.allclose(table.sum(1),torch.ones_like(table[:,0])),'Bad support')
    return table


def arrival_distribution(menu,member,bank):
    # No fixture or task belief in this function. Only the reset and forecast of each candidate.
    check(set(menu)=={'key','input','intent','predictions'},'Restricted scene observations only')
    x=m.prefix(menu,member)
    bank_key=bank['scene']
    effect=bank['effect'][member]
    appearance=distance(x.pickup_key,bank_key)/bank['scene_scale']
    consequence=distance(x.lift_summary,effect)/bank['effect_scale'][member]
    return conditional(.5*(appearance.square()+consequence.square()),bank['actions'])


def evaluate(v,common,private,hand):
    # B-side inputs are the measured fixture and potential hold. There are no preparation IDs.
    visual=distance(v,common['fixture'])/common['scale']
    weight=(-4*visual.square()-2.5*(private.square()+hand.square())).softmax(1)
    return weight@common['outcome']


def direct(v,reference):
    visual=distance(v,reference['fixture'])/reference['scale']
    p=conditional(4*visual.square().expand(7,-1),reference['intent'])
    return p@reference['outcome']


class MemoryMember(Member):
    def __init__(self,parent,archive):
        self.__dict__.update(parent.__dict__)
        self.archive=archive
        self.experiment=None

    def pickups(self,x,menu):
        result=super().pickups(x,menu)
        bank=self.archive
        p=arrival_distribution(menu,self.index,bank['A'])
        v=x['fixture'][0][None]
        outcome=evaluate(v,bank['B'],bank['code_dist'][self.index],bank['appearance_dist'])
        survival=self.forecast.survival
        scores=dict(parent=self.actions['world'].clone(),
            matched=m.marginal(survival,p,outcome),
            swapped=m.marginal(survival,p.roll(1,0),outcome),
            direct=direct(v,bank['direct']))
        # Only the initial pre-pickup value differs. The learned router and every
        # continuation and downstream operation remain the parent versions.
        self.actions['world']=scores[self.experiment]
        result['comparison']=dict(arm=self.experiment,distribution=p.tolist(),
                         payoffs=outcome.tolist(),values={k:q.tolist() for k,q in scores.items()})
        return result
