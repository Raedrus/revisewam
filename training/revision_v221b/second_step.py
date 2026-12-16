"""Post-hoc failure localization on two held A_fit groups, never a forecast or promotion.

Substitute recorded *sensor* measurements for the successor in a replay copy.
Neither the study, transition weights nor the primary diagnostic is changed.
"""
from dataclasses import replace
import sys
import torch
from training.revision_v21 import rollout
from training.revision_v2.policy import models
from training.world_model.models_v2 import PandaFK
from . import world_data as d,world_train as w
from .world_data import REPORT,load,digest,check,publish,serial

RESULT=REPORT/'second-step-diagnostic.json'


def diagnose(actor,net,parts,reference):
    fk=PandaFK()
    selections=[(s,i) for s in parts for i in range(len(s)-8)]
    check(len(selections)==reference['overall']['windows'],'Different diagnostic windows')
    stats={}
    for k in range(0,len(selections),256):
        items=selections[k:k+256]
        z=w.windows(actor,items,2)
        s=z.initial
        nxt,r=rollout.step([actor],fk,net,s)
        true_q=z.q[:,0]
        true_v=z.view[:,0]
        u=z.issued[:,0]
        check(torch.all(r['issued']&~s.done&~z.event[:,0].bool()) and
              torch.equal(r['refresh'],z.refresh[:,0]),'Initial decision drift')
        def measure(name,x):
            cmd,event,_=rollout.proposal([actor],fk,x)
            issued,code,_,veto=rollout.guard(x.q,cmd,event,x.severe)
            e=(issued-z.issued[:,1]).abs()
            arm=(e[:,:7]<=.0001).all(1)
            jaw=(e[:,7:]<=.00002).all(1)
            ok=x.valid&~x.done&~veto
            timing=(((x.phase+1)%3==0)|(code==1))==z.refresh[:,1]
            full=ok&arm&jaw&timing&(code==z.event[:,1])
            vals=dict(n=len(arm),legal=int(ok.sum()),arm=int(arm.sum()),jaw=int(jaw.sum()),
                      joint=int((arm&jaw).sum()),full=int(full.sum()),refresh=int(r['refresh'].sum()),
                      at_refresh=int((full&r['refresh']).sum()),other=int((full&~r['refresh']).sum()))
            group=stats.setdefault(name,{k:0 for k in vals})
            for field,v in vals.items():group[field]+=v
        measure('predicted',nxt)
        for name,q,v in [('recorded_image_features',nxt.q,true_v),('recorded_joints',true_q,nxt.visual),
                         ('both_recorded',true_q,true_v)]:
            # The first command is known. Preserve any excursion on a predicted-joint path.
            state=replace(nxt,previous=u,visual=v,history=torch.cat((s.history[:,1:],q[:,None]),1),
                       actor=rollout.observe([actor],fk,s,q,u,v,nxt.age,s.flags),
                       valid=s.valid if q is true_q else nxt.valid,done=s.done if q is true_q else nxt.done)
            measure(name,state)
        stored=w.windows(actor,[(part,i+1) for part,i in items],1)
        measure('stored_actor_state',stored.initial)
    check(stats['predicted']['full']==sum(r['survived'][1] for r in reference['records']),
          'Second-command check does not reproduce primary result')
    return stats


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rows=d.verify_enrollment()
    diag=load(d.RESULT)
    locked=load(d.TRAIN)
    check(diag['lock']==digest(d.TRAIN) and locked['held_out']==[6,7],'Changed diagnosis scope')
    out={}
    for j,actor in enumerate(models(d.roles.ACTOR,device='cpu')[:2]):
        parts=w.segments(rows,locked['held_out'],j)
        for tag in w.ARMS:
            name=f'{j}-{tag}'
            path=d.WEIGHTS/(name+'.pt')
            check(digest(path)==locked['models'][name]['sha'],'Weights changed')
            net=rollout.ActionDynamics21(j,tag=='masked')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            net.eval().requires_grad_(False)
            out[name]=diagnose(actor,net,parts,diag['result'][name])
    return dict(rows=out,primary=digest(d.RESULT),code=digest(__file__),post_hoc=True,training=False,
           selection=False,simulator_truth=False,live=False,
           scope='Recorded successor measurements for error isolation only. No predictive or task credit.')


if __name__=='__main__':
    value=run()
    if sys.argv[1:]==['record']:publish(RESULT,value)
    elif sys.argv[1:]==['verify']:check(serial(value)==serial(load(RESULT)),'Different error breakdown')
    else:raise ValueError('Unknown operation')
