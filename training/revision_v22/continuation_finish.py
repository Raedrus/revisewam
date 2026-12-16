"""Post-hoc attribution of a learned finish logit on recorded instructor states.

The output has no training, threshold, extrapolated seat or live authority.
"""
import math
import sys
import numpy as np
import torch
from . import continuation as c,continuation_fit as f,continuation_data as states
from .contracts import ROOT,HERE,digest,verify,check,publish,hashes,load

REPORT=c.REPORT/'finish-diagnosis.json'
LABELS=('memory','pose_velocity','fingers','entry_context','optical_frame')
TARGETS=(90,100,105)


def explain(values):
    """Finite all-subset Shapley decomposition of the relative finish margin."""
    n=len(LABELS)
    check(values.shape==(1<<n,) and np.isfinite(values).all(),'Missing hybrid')
    phi={}
    for i,name in enumerate(LABELS):
        bit=1<<i
        phi[name]=float(sum((values[m|bit]-values[m])/(n*math.comb(n-1,m.bit_count()))
                           for m in range(1<<n) if not m&bit))
    check(abs(sum(phi.values())-(values[-1]-values[0]))<1e-8,'Attribution sum')
    return phi


@torch.no_grad()
def hybrid(nets,x,base,other):
    # Swap complete measured groups, leaving the reference FK pseudoinverse at base.
    # The event head consumes no pseudoinverse. All rows are simultaneous substitutions.
    mask=torch.arange(32,device=x['b'].device)
    indices=[torch.where((mask&(1<<i))!=0,other,base) for i in range(5)]
    b=torch.cat([x['b'][idx,:,sl] for idx,sl in zip(indices[:4],
        (slice(0,40),slice(40,52),slice(52,56),slice(56,64)),strict=True)],-1)
    frame=x['frame'][indices[4]]
    pinv=x['pinv'][base:base+1].expand(32,-1,-1)
    logits=torch.stack([net.head(b[:,i],None,pinv,frame)[1][:,0] for i,net in enumerate(nets)]).mean(0)
    return (logits[:,1]-logits[:,0]).double().cpu().numpy()


def find(x,seg,target):
    z=x['z'][seg.begin:seg.end].cpu().numpy()*1000
    phase=x['phase'][seg.begin:seg.end].cpu().numpy()
    ids=np.flatnonzero(phase==states.WITHDRAW)
    check(len(ids)>0,'No matching ascent')
    j=int(ids[np.argmin(abs(z[ids]-target))])
    return seg.begin+j,float(z[j])


def diagnostic():
    result=load(f.RESULT)
    check(not result['summary']['passed'] and f.metrics.summary(result['records'],result['reports'])==result['summary']
          and result['features']==digest(f.CACHE) and result['lock']==digest(f.LOCK),'Wrong study')
    verify(f.MODELS,result['checkpoints'])
    sources=[f.PLAN,f.RESULT,f.CACHE,f.LOCK,c.SCHEDULE,c.RESULT,HERE/'continuation_finish.py',
             HERE/'release_actor.py',ROOT/'training/revision_v21/actors.py']
    models,cache=f.cache()
    x=cache.x
    index={s.key:s for s in cache.segments}
    byslot={r['slot']:r for r in load(c.SCHEDULE)['rows']}
    table={}
    all_clear=[]
    for r in result['records']:
        if not r['clear']:continue
        k=r['slot']
        row=byslot[k]
        a=r['paired']
        seg=index[k]
        last=seg.end-1
        check(x['events'][last,0].item()==1 and x['phase'][last].item()==states.WITHDRAW,
              'Lost instructor finish')
        target=float(x['z'][last])*1000
        if a['stop'] is not None:check(a['finish_z']==float(x['z'][seg.begin+a['stop']]),'Changed event')
        all_clear.append(dict(slot=k,goal=row['goal'],condition=row['condition'],rack=row['layout'],
                              teacher_mm=target,valid=a['finish'],
                              model_mm=None if a['finish_z'] is None else a['finish_z']*1000,
                              early_ticks=None if a['stop'] is None else a['n']-1-a['stop']))
        table[row['group'],row['layout'],row['condition'],tuple(row['goal'])]=k
    pairs=[]
    groups=load(f.LOCK)['groups']
    for i,g in enumerate(groups):
        nets,_=f.train(models,None,None,g,'paired',f.MODELS/str(i)/'paired',digest(f.LOCK),False)
        for rack in ('IO','OI'):
            for condition in c.CONDITIONS:
                left,right=[table.get((g,rack,condition,(offset,13))) for offset in (-12,12)]
                if not left or not right:continue
                for height in TARGETS:
                    a,z=find(x,index[right],height)
                    b,w=find(x,index[left],height)
                    check(max(abs(z-height),abs(w-height))<=1.,'Insufficient measured match')
                    v=hybrid(nets,x,a,b)
                    pairs.append(dict(group=g,rack=rack,condition=condition,negative=left,positive=right,
                        z_goal=height,z_negative=w,z_positive=z,contributions=explain(v),
                        positive_margin=float(v[0]),negative_margin=float(v[-1]),subsets=v.tolist()))
    stats={}
    for z in TARGETS:
        rows=[r for r in pairs if r['z_goal']==z]
        delta=[r['negative_margin']-r['positive_margin'] for r in rows]
        stats[str(z)]=dict(n=len(rows),higher=sum(v>0 for v in delta),difference=float(np.mean(delta)),
            contributors={k:float(np.mean([r['contributions'][k] for r in rows])) for k in LABELS})
    return dict(sources=hashes(sources),records=all_clear,comparisons=pairs,summary=stats,post_hoc=True,
                physical_effect=False,training=False,promotion=False,qualification=False)


if __name__=='__main__':
    data=diagnostic()
    if sys.argv[1:]==['record']:publish(REPORT,data)
    else:check(sys.argv[1:]==['verify'] and load(REPORT)==data,'Results changed')
    print(data['summary'])
