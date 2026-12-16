"""Read-only diagnostic on held-parent roll-ins. Nothing here can issue a motor command."""
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.features import robot,dino,vision
from training.revision_v2.replay import unpack
from training.revision_v2.policy import tensor
from training.revision_v2.contracts import DEST
from training.revision_v21.executor import FLOATS
from . import coord_fit as fit,coord_native as native,coord_practice as study
from .release_actor import predicted_frame
from .contracts import ROOT,HERE,DESIGN,load,verify,digest,check,hashes,publish

PLAN=ROOT/'plans/revision-v22-coordination-sensitivity.json'
AUTH=study.REPORT/'sensitivity-authority.json'
RESULT=study.REPORT/'sensitivity.json'
VARIANTS=('actual','measured','command','both')


def register():
    cfg=load(PLAN)
    record=load(fit.RESULT)
    check(cfg['role']=='actor_rollin_fit' and cfg['design']==digest(DESIGN)
          and cfg['post_hoc'] and not any(cfg[k] for k in ('training','live','external','promotion','confirmation'))
          and record['summary']==fit.metrics.summary(record['records'],record['teaching'])
          and not record['summary']['allows_refit'],'Unexpected scope')
    verify(fit.STORE,record['checkpoints'])
    files=[PLAN,DESIGN,fit.RESULT,fit.AUTH,fit.LOCK,study.RESULT,study.AUTH,native.LOCK,fit.q.RESULT,
           HERE/'coord_sensitivity.py',HERE/'tests/test_coord_sensitivity.py',HERE/'coord_fit.py',
           HERE/'release_actor.py',HERE/'release_worker.py',ROOT/'training/revision_v2/features.py',
           ROOT/'training/revision_v21/actors.py']
    publish(AUTH,dict(time_ns=time.time_ns(),sources=hashes(files),live=False,post_hoc=True,training=False))


def inputs(record,book,n):
    k=record['slot']
    f=study.STORE/k
    check(book.slots[k].role=='actor_rollin_fit' and
          digest(f/'seal.json')==record['seal']==book.sources[k].payload,'Ineligible history')
    verify(f,load(f/'seal.json'))
    m=unpack(f/'motion.npz')
    begin=int(np.flatnonzero(m['stage']==2)[0])
    first=record['opportunity']
    check(0<=first<first+n<record['place'],'Truncated alignment')
    ticks=begin+first+np.arange(n+1)
    raw=np.fromfile(f/'learner.bin',dtype='<f4').reshape(-1,FLOATS)
    h=raw[first:first+n+1,88:280].copy().reshape(-1,3,64)
    gate=load(f/'admission.json')
    crops=unpack(f/'images.npz')['crops']
    ids=np.searchsorted(m['frames'],ticks,side='right')-1
    age=ticks-m['frames'][ids]
    check(np.all((age>=0)&(age<3)) and gate['tick']==begin,'Changed clock')
    return dict(q=m['q'][ticks],u=m['targets'][ticks-1],h=h,
                entry=robot(m['q'][begin])[0],reading=gate['measurement']['parameters'][:6],
                views={int(i):crops[i,[3,2]] for i in np.unique(ids[1:])},indices=ids,age=age)


def change(x,y,kind):
    check(kind in VARIANTS and x['q'].shape==x['u'].shape==y['q'].shape==y['u'].shape,
          'Invalid alignment')
    q,u=x['q'].copy(),x['u'].copy()
    if kind in ('measured','both'):q[1:,7:]=y['q'][1:,7:]
    if kind in ('command','both'):u[1:,7:]=y['u'][1:,7:]
    return q,u


def observe(x,y,nets,frame,net):
    goal=tensor(DEST)[None]
    optical=tensor(predicted_frame(frame,x['reading'],np.asarray(DEST,np.float32)))[None]
    context=nets[0].context(None,tensor(x['entry'])[None],goal)
    views={}
    for i,v in x['views'].items():
        desc,spatial=vision(net,v[None])
        views[i]=nets[0].encode_vision(tensor(desc),tensor(spatial))
    out={}
    for kind in VARIANTS:
        q,u=change(x,y,kind)
        previous=robot(q[0])[0]
        h=[tensor(v[:40])[None,None].contiguous() for v in x['h'][0]]
        trace=[]
        for i in range(1,len(q)):
            pos,_,inv=robot(q[i])
            args=(tensor(q[i])[None,None],tensor(u[i])[None,None],tensor(pos)[None,None],
                tensor(pos-previous)[None,None],tensor(q[i]-q[i-1])[None,None],tensor([[x['age'][i]]]),
                views[int(x['indices'][i])][:,None],context[:,None],tensor([[0.]]))
            previous=pos
            events=[]
            for j,model in enumerate(nets):
                b,h[j]=model.observe(*args,h[j])
                if kind=='actual':
                    check(torch.equal(b.flatten(),tensor(x['h'][i,j])),'Different recurrent feedback')
                _,e,_=model.head(b[:,0],goal,tensor(inv)[None],optical)
                events.append(e[0,0])
            trace.append(torch.stack(events).mean(0))
        e=torch.stack(trace)
        codes=fit.data.decision(e).tolist()
        at=next((j+1 for j,k in enumerate(codes) if k!=0),None)
        out[kind]=dict(stop=at,abort=bool(at and codes[at-1]==2),
                       final_abort=float(e[-1].softmax(-1)[2]))
    return out


def summary(records):
    check(len(records)==len({r['pair'] for r in records})==29 and
          len({r['parent'] for r in records})==4,'Incomplete diagnostic')
    stats={}
    for side in study.CLOCK:
        stats[side]={}
        for k in VARIANTS:
            sample=[r[side][k] for r in records]
            stats[side][k]=dict(aborts=sum(v['abort'] for v in sample),
                 probability=float(np.mean([v['final_abort'] for v in sample])),
                 flips=sum(r[side]['actual']['abort']!=r[side][k]['abort'] for r in records))
    return stats


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    verify(ROOT,load(AUTH)['sources'])
    study.jobs()
    book=study.ledger.authorize(study.CYCLE,study.space.previous())
    exposed=load(study.RESULT)
    data=load(fit.RESULT)
    verify(fit.STORE,data['checkpoints'])
    check(exposed['head']==book.head and data['parity']==digest(native.LOCK),'Wrong analysis')
    src={r['slot']:r for r in exposed['records']}
    pairs={r['pair']:r for r in src.values() if r['condition']=='prompt'}
    base,frame=fit.opening_analysis.load_models()
    backbone=dino()
    output=[]
    for idx,group in enumerate(load(fit.LOCK)['groups']):
        nets,_=fit.train_fold(base,None,None,group,'paired',load(fit.PLAN),
                              fit.STORE/str(idx)/'paired',digest(fit.LOCK),False)
        for row in data['records']:
            if not row['paired_abort'] or row['parent']!=group:continue
            r=src[row['slot']]
            s=pairs[r['pair']]
            n=r['upward']-r['opportunity']
            a,b=inputs(r,book,n),inputs(s,book,n)
            low=observe(a,b,nets,frame,backbone)
            high=observe(b,a,nets,frame,backbone)
            factual=low['actual']
            check(factual['abort'] and factual['stop']+r['opportunity']==row['paired']['first_abort'],
                  'Different held-out decision')
            output.append(dict(pair=r['pair'],parent=group,delayed=low,prompt=high,n=n))
        print('GROUP',idx,len(output),flush=True)
    return dict(records=output,summary=summary(output),authority=digest(AUTH),post_hoc=True,
                external=False,training=False,promotion=False,live=False,confirmation=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='audit':
        data=evaluate()
        publish(RESULT,data)
        print(data['summary'])
    elif op=='verify':check(evaluate()==load(RESULT),'Different sensitivity result')
    else:raise ValueError('Unknown check')


if __name__=='__main__':main()
