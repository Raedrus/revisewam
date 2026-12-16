"""Post-lock paired visual forecasts. No assessment window is used for optimization."""
from itertools import product
import time
import sys
import numpy as np
import torch
from training.revision_v21 import effects,rollout
from . import fit,packets
from .fit import old,reference,models,PandaFK,check,load,digest,publish,serial,roles,fingerprint
from .visual import Visual,Refresh,ARMS,inputs

GROUPS=tuple(range(4))
BRANCHES=('hold','prior',*ARMS,'linear_hold')


def bank(j,actor,cfg,frozen):
    prior=reference.networks(j,actor,old.cfg(),old.frozen())
    nets={}
    for seed in cfg['seeds']:
        motion=prior[f'corrected-{seed}']
        for mode in ARMS:
            key=f'{j}-{seed}-{mode}'
            row=frozen['models'][key]
            val=Visual(j,mode)
            val.load_state_dict(torch.load(fit.WEIGHTS/(key+'.pt'),weights_only=True,map_location='cpu'))
            check(row['weights']==fingerprint(val) and row['prior']==fingerprint(motion)
                  and row['actor']==fingerprint(actor) and row['variant']==mode,'Changed model')
            nets[seed,mode]=Refresh(motion,val.eval().requires_grad_(False)).eval()
        nets[seed,'hold']=prior[f'hold_view-{seed}']
        nets[seed,'prior']=motion
        nets[seed,'linear_hold']=LinearHold(prior[f'linear_only-{seed}']).eval()
    return nets


class LinearHold(torch.nn.Module):
    def __init__(self,tracker):
        super().__init__()
        self.tracker=tracker
        self.skill=tracker.skill

    def forward(self,s,u):
        dq,_,ex=self.tracker(s,u)
        return dq,torch.zeros_like(s.visual),ex


def forecast(actor,fk,net,w):
    trace=effects.unroll([actor],fk,net,w,False)
    def stack(field):return torch.stack([r[field] for _,r in trace],1)
    cmd=rollout.factual_prefix(stack('applied'),w.issued,stack('issued'))
    event=2-stack('events').flip(-1).argmax(-1)
    active=torch.cat([torch.ones_like(cmd[:,:1]),(~stack('excursion')[:,:-1]).long().cumprod(1).bool()],1)
    full=(cmd&active&(event==w.event)&(stack('refresh')==w.refresh)).long().cumprod(1).bool()
    val=full[:,[x-1 for x in effects.HORIZONS]].numpy()
    check(full[:,0].all(),'Initial actor mismatch invalidates forecast attribution')
    # The target below has no path back into the predicted state.
    err=(trace[0][0].visual-w.view[:,0]).abs().mean(-1).double().numpy()
    code=None
    if type(net) is Refresh:
        s=w.initial
        u=trace[0][1]['applied']
        dq=net.prior(s,u)[0]
        x=inputs(s,u,dq,net.vision.variant=='blind')
        code=net.vision.prediction(x,s.visual)[2][w.refresh[:,0]].numpy()
    return val,err,code


def summarize(match,err,ref,mask):
    m=mask&ref
    check(mask.any() and m.any() and (mask&~ref).any(),'Missing exposure group')
    return dict(n=int(mask.sum()),refresh=int(m.sum()),through=match[mask].sum(0).tolist(),
         refresh_ok=int(match[m,1].sum()),cached_ok=int(match[mask&~ref,1].sum()),
         mae=float(err[m].mean()))


def contrast(one,two,refresh,groups,seeds):
    rows={}
    delta=[]
    third=[]
    for seed in seeds:
        x=one[seed]
        y=two[seed]
        block={}
        for j in GROUPS:
            same=groups==j
            idx=same&refresh
            n=int(idx.sum())
            check(n>0,'Missing parent')
            gains=int((idx&x[:,1]&~y[:,1]).sum())
            losses=int((idx&~x[:,1]&y[:,1]).sum())
            block[str(j)]=dict(n=n,gained=gains,lost=losses,diff=(gains-losses)/n,
                    third=float(x[same,2].mean()-y[same,2].mean()))
        rows[str(seed)]=block
        delta.append([z['diff'] for z in block.values()])
        third.extend(z['third'] for z in block.values())
    a=np.array(delta)
    parents=a.mean(0)
    means=a.mean(1)
    boot=parents[np.array(list(product(GROUPS,repeat=4)))].mean(1)
    return dict(rows=rows,mean=float(parents.mean()),parents=parents.tolist(),seeds=means.tolist(),
            interval=np.quantile(boot,[.025,.975]).tolist(),third=float(np.mean(third)),
            positive=bool((means>0).all() and (parents>0).sum()>=3))


def rank(z):
    z=z.astype(float)
    eig=np.linalg.eigvalsh(np.cov(z.T)).clip(0)
    if eig.sum()==0:return 0.
    p=eig[eig>0]/eig.sum()
    return float(np.exp(-(p*np.log(p)).sum()))


@torch.no_grad()
def measure(j,actor,config,frozen):
    parts=packets.read(j)
    check(all(type(s) is packets.Held and s.skill==j for s in parts),'No training source in readout')
    nets=bank(j,actor,config,frozen)
    samples=[(s,i) for s in parts for i in range(len(s)-8)]
    windows=[old.data.windows(actor,samples[i:i+512],9) for i in range(0,len(samples),512)]
    groups=np.array([s.draw for s,_ in samples])
    slots=np.array([s.slot for s,_ in samples])
    ref=np.concatenate([w.refresh[:,0].numpy() for w in windows])
    fk=PandaFK()
    preds={m:{} for m in BRANCHES}
    table={}
    for (seed,mode),net in nets.items():
        outputs=[forecast(actor,fk,net,w) for w in windows]
        x,e=[np.concatenate([row[k] for row in outputs]) for k in range(2)]
        check(np.isfinite(e).all() and not (x[:,1:]&~x[:,:-1]).any(),'Noncausal horizon')
        preds[mode][seed]=x
        table[f'{mode}-{seed}']=dict(mode=mode,seed=seed,masks=digest(x.tobytes()),
             rank=None if outputs[0][2] is None else rank(np.concatenate([z[2] for z in outputs])),
             parents={str(g):summarize(x,e,ref,groups==g) for g in GROUPS},
             slots={s.slot:summarize(x,e,ref,slots==s.slot) for s in parts})
    comparisons={}
    for name in ('plain','blind','supply','sliced','both','prior','linear_hold'):
        comparisons[name]={other:contrast(preds[name],preds[other],ref,groups,config['seeds'])
                        for other in ('hold','prior','plain') if other!=name}
    wins={}
    for k in ARMS:
        rivals=('hold','prior') if k=='plain' else ('hold','plain')
        wins[k]=all(comparisons[k][p]['positive'] for p in rivals) and comparisons[k]['hold']['third']>=0
    return dict(table=table,comparisons=comparisons,screen=wins,assigned=28,episodes=len(parts),
                windows=len(samples),refresh=int(ref.sum()))


def run(op):
    torch.set_num_threads(1)
    fit.enrollment()
    f=fit.locked()
    cfg=fit.settings()
    check(op in ('record','verify') and (op=='verify')==fit.RESULT.exists(),'Wrong stage')
    result={}
    for j,actor in enumerate(models(roles.ACTOR,device='cpu')[:2]):
        name=('grasp','carry')[j]
        file=fit.REPORT/(name+'.json')
        def compute():
            return dict(lock=digest(fit.LOCK),index=digest(fit.INDEX),skill=j,result=measure(j,actor,cfg,f))
        if op=='verify':check(serial(load(file))==serial(compute()),'Prediction changed')
        elif not file.exists():publish(file,compute())
        record=load(file)
        check(record['lock']==digest(fit.LOCK) and record['index']==digest(fit.INDEX),'Detached results')
        r=record['result']
        result[name]=dict(evidence=digest(file),**{k:r[k] for k in ('assigned','episodes','windows','refresh','screen')})
        print(op,name,flush=True)
    report=dict(results=result,lock=digest(fit.LOCK),index=digest(fit.INDEX),promotion=False,external=False,
                seating=False,routing=False,confirmation=False)
    if op=='record':publish(fit.RESULT,dict(report,created=time.time_ns()))
    else:
        prior=load(fit.RESULT)
        check(prior.pop('created')>load(fit.INDEX)['created'] and prior==report,'Different assessment')


if __name__=='__main__':run(sys.argv[1])
