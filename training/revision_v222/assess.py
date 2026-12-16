"""Compare locked forecasts on identical causal windows. No fit or model selection."""
from itertools import product
import sys
import time
import numpy as np
import torch
from training.revision_v2.policy import models
from training.revision_v21 import effects,rollout
from training.revision_v21.relabel import fingerprint
from training.world_model.models_v2 import PandaFK
from . import sources as d
from .sources import check,load,publish,digest,serial,data
from .responses import Response,Control


def networks(j,actor,c,freeze):
    result={}
    identity=fingerprint(actor)
    for mode in ('command','masked'):
        key=f'{j}-{mode}'
        record=load(d.old.TRAIN)['models'][key]
        file=d.old.WEIGHTS/(key+'.pt')
        check(digest(file)==record['sha'] and record['actor']==identity,'Prior changed')
        net=rollout.ActionDynamics21(j,mode=='masked')
        net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        check(fingerprint(net)==record['model'],'Wrong prior')
        result['old' if mode=='command' else 'old_masked']=net.eval().requires_grad_(False)
    for seed in c['seeds']:
        for name in ('corrected','masked'):
            key=f'{j}-{seed}-{name}'
            record=freeze['models'][key]
            net=Response(j,name=='masked')
            file=d.WEIGHTS/(key+'.pt')
            check(digest(file)==record['sha'] and record['actor']==identity,'Wrong decoder')
            net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            check(fingerprint(net)==record['model'],'Wrong network')
            result[f'{name}-{seed}']=net.eval().requires_grad_(False)
        model=result[f'corrected-{seed}']
        for k in ('hold_view','linear_only'):
            result[f'{k}-{seed}']=Control(k,model,result['old']).eval()
        if seed==c['seeds'][0]:
            for k in ('velocity','tracking'):result[k]=Control(k,model,result['old']).eval()
        else:
            check(all(torch.equal(getattr(model,k),getattr(result['tracking'].model,k))
                      for k in ('arm','finger')),'Tracking seed drift')
    return result


def comparison(actor,net,fk,w):
    """Prefix includes event, pre-decision eligibility, command and refresh."""
    delta=net(w.initial,w.issued[:,0])[0]
    err=(w.initial.q+delta-w.q[:,0]).abs().double()*1000.
    trace=effects.unroll([actor],fk,net,w,False)
    def collect(k):return torch.stack([s[k] for _,s in trace],1)
    cmd=rollout.factual_prefix(collect('applied'),w.issued,collect('issued'))
    event=2-collect('events').flip(-1).argmax(-1)
    outside=collect('excursion')
    valid=torch.cat([torch.ones_like(cmd[:,:1]),(~outside[:,:-1]).long().cumprod(1).bool()],1)
    matched=(cmd&valid&(event==w.event)&(collect('refresh')==w.refresh)).long().cumprod(1).bool()
    return matched[:,[h-1 for h in effects.HORIZONS]].cpu().numpy(),err.cpu().numpy()


def table(parts,nets,masks,errors,idx,refresh):
    out={}
    for key in nets:
        ok=masks[key][idx]
        mae=errors[key][idx].mean(0)
        ref=refresh[idx]
        check(len(ok)>0 and np.isfinite(mae).all() and not (ok[:,1:]&~ok[:,:-1]).any(),'Missing window')
        out[key]=dict(through=ok.sum(0).tolist(),arm_mrad=float(mae[:7].mean()),finger_mm=float(mae[7:].mean()),
                  on_refresh=int(ok[ref,1].sum()),cached=int(ok[~ref,1].sum()))
    return dict(episodes=len(parts),windows=int(idx.sum()),refreshed=int(refresh[idx].sum()),arms=out)


def compare(masks,draws,name,seeds):
    """Exhaustive four-parent bootstrap of paired effects, keeping seeds within parent."""
    rows={}
    rates=[]
    for seed in seeds:
        ref=f'{name}-{seed}' if f'{name}-{seed}' in masks else name
        x=masks[f'corrected-{seed}'][:,1]
        y=masks[ref][:,1]
        cells={}
        for draw in d.HELD:
            sel=draws==draw
            n=int(sel.sum())
            check(n>0,'No usable observations for a diagnostic parent')
            gained=int((sel&x&~y).sum())
            lost=int((sel&~x&y).sum())
            cells[str(draw)]=dict(windows=n,gained=gained,lost=lost,change=(gained-lost)/n)
        rates.append([r['change'] for r in cells.values()])
        rows[str(seed)]=cells
    values=np.array(rates)
    parent=values.mean(0)
    means=values.mean(1)
    samples=parent[np.array(list(product(range(4),repeat=4)))].mean(1)
    return dict(rows=rows,mean=float(parent.mean()),per_seed=means.tolist(),per_parent=parent.tolist(),
                interval=np.quantile(samples,[.025,.975]).tolist(),
                favorable=bool(parent.mean()>0 and (parent>0).sum()>=3 and (means>0).all()))


@torch.no_grad()
def measure(j,actor,parts,c,freeze):
    check(parts and all(s.draw in d.HELD and s.skill==j for s in parts),'Wrong diagnostic packet')
    nets=networks(j,actor,c,freeze)
    fk=PandaFK()
    items=[(s,i) for s in parts for i in range(len(s)-8)]
    draws=np.array([s.draw for s,_ in items])
    ids=np.array([s.record.slot for s,_ in items])
    masks={k:[] for k in nets}
    errors={k:[] for k in nets}
    refreshed=[]
    for start in range(0,len(items),512):
        w=data.windows(actor,items[start:start+512],9)
        refreshed.append(w.refresh[:,0].numpy())
        for k,net in nets.items():
            ok,e=comparison(actor,net,fk,w)
            masks[k].append(ok)
            errors[k].append(e)
    refresh=np.concatenate(refreshed)
    masks={k:np.concatenate(v) for k,v in masks.items()}
    errors={k:np.concatenate(v) for k,v in errors.items()}
    def make(subset,idx):
        return table(subset,nets,masks,errors,idx,refresh)
    by_parent={str(i):make([s for s in parts if s.draw==i],draws==i) for i in d.HELD}
    by_slot={s.record.slot:make([s],ids==s.record.slot) for s in parts}
    contrasts={name:compare(masks,draws,name,c['seeds']) for name in c['branches'] if name!='corrected'}
    mark=lambda *arms:all(contrasts[k]['favorable'] for k in arms)
    return dict(overall=make(parts,np.ones(len(items),bool)),parents=by_parent,episodes=by_slot,
           contrasts=contrasts,action_signal=mark('masked','old'),nonlinear_gain=mark('tracking','linear_only'),
           mask_hashes={k:digest(v.tobytes()) for k,v in masks.items()})


def run(op):
    torch.set_num_threads(1)
    a=d.auth()
    lock=d.frozen()
    c=d.cfg()
    check(d.INDEX.exists() and op in ('record','verify') and (op=='verify')==d.RESULT.exists(),'Not ready')
    all_results={}
    for j,actor in enumerate(models(d.roles.ACTOR,device='cpu')[:2]):
        key=c['skills'][j]
        record=d.REPORT/(key.lower()+'-windows.json')
        def recompute():
            return dict(freeze=digest(d.LOCK),held=digest(d.INDEX),skill=key,
                        result=measure(j,actor,d.segments(j),c,lock))
        if op=='verify':check(serial(load(record))==serial(recompute()),'Different held predictions')
        elif not record.exists():publish(record,recompute())
        row=load(record)
        check(row['freeze']==digest(d.LOCK) and row['held']==digest(d.INDEX) and row['skill']==key,'Unbound rows')
        r=row['result']
        all_results[key]=dict(evidence=digest(record),assigned=len(a['diagnostic']),
             available=r['overall']['episodes'],windows=r['overall']['windows'],
             action_signal=r['action_signal'],nonlinear_gain=r['nonlinear_gain'])
        print(op,key,'complete',flush=True)
    receipt=dict(results=all_results,authority=digest(d.AUTH),freeze=digest(d.LOCK),index=digest(d.INDEX),
           task_evidence=False,intervention=False,promotion=False,confirmation=False,live=False)
    if op=='record':publish(d.RESULT,dict(receipt,created=time.time_ns()))
    else:
        doc=load(d.RESULT)
        check(doc.pop('created')>load(d.INDEX)['created'] and doc==receipt,'Invalid readout')


if __name__=='__main__':run(sys.argv[1])
