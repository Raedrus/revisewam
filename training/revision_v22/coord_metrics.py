"""Fixed-prefix imitation tests. No factual credit for unexecuted commands."""
import numpy as np
import torch
from . import coord_data as data,coord_queries as q
from .contracts import check


def first(mask):
    ids=np.flatnonzero(mask)
    return None if not len(ids) else int(ids[0])


def measure(a,e,y,j,phase,opened,commanded):
    valid=phase>=0
    check(valid.any() and np.all(np.diff(np.flatnonzero(valid))==1),'Censored trajectory re-entry')
    decisions=2-np.argmax(e[:,::-1],1)
    stop=(decisions!=0)&valid
    full=(a[:,7]>=.0225)&valid
    required=np.isin(phase,(q.REQUEST,q.WAIT,q.RETRACT,q.FINISH))
    confirmed=required&(opened>0)
    pending=(phase==q.REQUEST)&(opened==0)
    rise=first(phase==q.RISE)
    abort=first((decisions==2)&valid)
    dist=e-e.max(1,keepdims=True)
    prob=np.exp(dist)/np.exp(dist).sum(-1,keepdims=True)
    lift=np.einsum('ij,ij->i',a[:,:7]-y[:,:7],j[:,2,:])*1000.
    positions=np.arange(len(a))
    early=stop&((positions<=commanded) if commanded is not None else valid)
    early &= phase<q.FINISH
    return dict(prefix=int(valid.sum()),first_open=first(full),first_abort=abort,
          first_finish=first((decisions==1)&valid),premature=bool(early.any()),
          release_ticks=int(required.sum()),mean_release=float(np.mean((a[required,7]-.002)/.038))
          if required.any() else None,post=int(confirmed.sum()),reclosed=int((confirmed&~full).sum()),
          closed_ticks=int(pending.sum()),vertical_mm=float(abs(lift[pending]).mean()) if pending.any() else None,
          rise=rise,abort_prob=float(prob[rise,2]) if rise is not None else None,
          correct_abort=bool(rise is not None and first(stop)==rise and abort==rise))


@torch.no_grad()
def assess(models,cache,group):
    check(len(models)==3 and all(not net.training and not any(p.requires_grad for p in net.parameters())
          for net in models),'Unfrozen correction')
    x=cache.x
    result={}
    for item in cache.segments:
        if item.parent!=group:continue
        ix=slice(item.begin,item.end)
        parts=[data.predict(net,x,i,ix) for i,net in enumerate(models)]
        a,e=[torch.stack([p[i][:,0] for p in parts]).mean(0).cpu().numpy() for i in (0,1)]
        y,j,phase,opened,prior=[x[k][ix].cpu().numpy() for k in ('chunk','j','phase','opened','b')]
        # From the next prefix's recorded prior fingers, recover the first applied
        # request for reporting only. At a last-tick request the entire prefix counts.
        cmd=first(prior[1:,0,54:56].sum(1)*.04>=.045)
        result[item.key]=measure(a,e,y[:,0],j,phase,opened,cmd)
    return result


def average(groups,values):
    grouped=[]
    for g in sorted(set(groups)):
        sub=[v for x,v in zip(groups,values,strict=True) if x==g]
        grouped.append(sum(sub)/len(sub))
    return sum(grouped)/len(grouped) if grouped else None


def report(records,name):
    training=[r for r in records if r['present']]
    positives=[r[name] for r in training if r['prompt_open']]
    negative=[r for r in training if r['paired_abort']]
    closed=[r for r in training if r['arm']=='delayed' and r[name]['closed_ticks']]
    all_post=sum(r[name]['post'] for r in training)
    nominal=[r[name] for r in training if r['arm']=='prompt']
    def parent_mean(rows,fn):
        return average([r['parent'] for r in rows],[fn(r[name]) for r in rows])
    check(all(r[name]['rise'] is not None and r[name]['abort_prob'] is not None for r in negative),
          'Missing paired decision')
    return dict(n=len(training),prompt_open=len(positives),premature=sum(r['premature'] for r in positives),
         prompt_abort=sum(r['first_abort'] is not None for r in nominal),
         requests=sum(r['first_open'] is not None for r in positives),post=all_post,
         reclosed=sum(r[name]['reclosed'] for r in training),negatives=len(negative),
         aborts=sum(r[name]['correct_abort'] for r in negative),parents=len({r['parent'] for r in negative
                     if r[name]['correct_abort']}),abort_brier=parent_mean(negative,lambda e:(1-e['abort_prob'])**2),
         closed=len(closed),vertical_mm=parent_mean(closed,lambda e:e['vertical_mm']))


def summary(records,demonstrations):
    check(len(records)==len({x['slot'] for x in records})==64 and len({x['parent'] for x in records})==4
          and all(set(v)=={'paired','prompt_only'} for v in demonstrations.values()) and
          set(demonstrations)=={x['parent'] for x in records},'Incomplete fold')
    stats={k:report(records,k) for k in ('parent_policy','prompt_only','paired')}
    a,b,c=stats.values()
    check(c['closed'] and c['negatives']>=6 and c['prompt_open']>=12 and c['post']>0,'Unsupported screen')
    conditions=dict(teacher=all(r['paired']['passed'] for r in demonstrations.values()),
        prompt_no_early=c['premature']==0,prompt_open=10*c['requests']>=9*c['prompt_open'],
        post=100*c['reclosed']<=c['post'],abort=2*c['aborts']>=c['negatives'] and c['parents']>=3,
        brier=c['abort_brier']<min(a['abort_brier'],b['abort_brier']),
        vertical=c['vertical_mm']<a['vertical_mm'])
    return dict(stats=stats,conditions=conditions,allows_refit=all(conditions.values()))
