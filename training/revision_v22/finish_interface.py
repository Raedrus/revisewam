"""Read-only compatibility checks for sensor-based P1 finish decisions."""
import sys
import time
import torch
import numpy as np
from . import finish_evidence as e,finish_learning as learn,finish_head as h
from .contracts import ROOT,HERE,DESIGN,check,digest,load,hashes,verify,publish

PLAN=ROOT/'plans/revision-v22-finish-interface.json'
FOLDER=ROOT/'reports/revision-v22-finish-interface-20261215'
AUTH=FOLDER/'authority.json'
RESULT=FOLDER/'result.json'


def register():
    receipt=e.REPORT/'verification.json'
    cfg=load(PLAN)
    check(not FOLDER.exists() and cfg['design']==digest(DESIGN) and cfg['role']=='demo_fit' and
          not any(cfg[k] for k in ('live','refit','external','confirmation','promotion')),'Invalid authority')
    verify(ROOT,load(receipt)['artifacts'])
    paths=[receipt,e.LOCK,e.AUDIT,e.AUTH,DESIGN,PLAN,HERE/'finish_interface.py',HERE/'finish_learning.py',
           HERE/'finish_head.py',HERE/'tests/test_finish_head.py',HERE/'coord_learn.py',HERE/'coord_data.py']
    publish(AUTH,dict(sources=hashes(paths),time_ns=time.time_ns(),live=False,refit=False,external=False))


def verify_member(net,i,demos,valid):
    x=demos.x
    ix=torch.arange(len(x['b']),device=x['b'].device)
    control=learn.parent.loss(net,x,i,ix,True)
    unmasked=learn.demonstration(net,demos,i,ix,x['mask'])
    check(torch.equal(control,unmasked),'Motion objective mismatch')
    a,ev,z=learn.data.predict(net,x,i,ix)
    a.requires_grad_(True)
    ev.requires_grad_(True)
    def gradients(mask):
        loss=learn.objective(a,ev,z,x['events'],x['chunk'],x['mask'],mask,x['j'])
        return torch.autograd.grad(loss,(a,ev))
    da,de=gradients(x['mask'])
    ma,me=gradients(valid)
    removed=x['mask']&~valid
    check(torch.equal(da,ma) and (ma[removed].abs().sum(-1)>0).all().item()
          and (me[removed]==0).all().item() and torch.equal(de[valid],me[valid])
          and (de!=me).any().item(),'Mask damaged an action or leaked a finish')
    return ev.detach()


def audit():
    verify(ROOT,load(AUTH)['sources'])
    e.f.prepare()
    history=e.audit()
    check(history==load(e.AUDIT),'Changed demonstration label lineage')
    nets,_=e.f.base.load_models()
    demos,_=learn.data.demos(nets)
    valid=learn.masks(demos,history)
    events=torch.stack([verify_member(m,i,demos,valid) for i,m in enumerate(nets)]).mean(0)
    readout=learn.train_readout(demos,valid)
    clone=h.FinishReadout()
    clone.load_state_dict(readout.state_dict())
    b=demos.x['b']
    result=clone.to(b.device)(b,events)
    check(torch.isfinite(result).all().item() and torch.equal(learn.data.decision(result)==2,
          learn.data.decision(events)==2),'Veto drift')
    original=load(e.LOCK)['probes']['local_censored']
    margins=[]
    for i,expected in enumerate(original):
        for name in ('centre','scale','coefficients'):
            actual=(torch.cat((readout.weight[i,0],readout.bias[i,0])) if name=='coefficients'
                    else getattr(readout,name)[i,0])
            check(torch.equal(actual,torch.tensor(expected[name],dtype=torch.float32)),'Changed regression')
        margins.append(e.score(h.local(b[:,i]).cpu().numpy(),expected))
    margin=np.mean(margins,0)
    value=(result[:,0,1]-result[:,0,0]).cpu().numpy()
    check(np.array_equal(value>=0,margin>=0),'Changed first-row decision')
    return dict(authority=digest(AUTH),assignments=demos.starts,members=len(nets),
           ticks=len(value),emitted=int(result.numel()//3),masked=int((demos.x['mask']&~valid).sum()),
           first_row_max_error=float(abs(value-margin).max()),changed_abort=0,changed_action_gradients=0,
           changed_first_row_decisions=0,live=False,refit=False,promotion=False,confirmation=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='check':publish(RESULT,audit())
    elif op=='verify':check(load(RESULT)==audit(),'Different audit')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
