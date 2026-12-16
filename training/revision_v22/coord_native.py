"""Exact actor-device normalization for the immutable fit. No tolerance changes."""
from unittest.mock import patch
import inspect
import time
import sys
import numpy as np
import torch
from training.revision_v2.replay import unpack
from training.revision_v2.features import robot
from training.revision_v2.contracts import DEST
from training.revision_v21.executor import FLOATS
from . import coord_fit as fit,coord_data as data,coord_queries as q
from .coord_data import predict,decision,collect
from .release_actor import predicted_frame
from .contracts import ROOT,HERE,OUT,check,digest,load,verify,publish,hashes

LOCK=q.study.REPORT/'native-parity.json'
FAIL=OUT/'coordination/logs/coord-fit-fit.log'
ORIGINAL=data.learner


def normalized(values):
    return (torch.as_tensor(values,device='cuda')/.04)[:,None].expand(-1,3,-1).cpu().numpy()


def exact_scope():
    old=inspect.getsource(ORIGINAL)
    for expr in ("m['q'][ids,7:]","m['targets'][ids-1,7:]"):
        key='np.repeat(('+expr+'/.04)[:,None],3,1)'
        check(old.count(key)==1,'Unexpected original code')
        old=old.replace(key,'normalized('+expr+')')
    check(old==inspect.getsource(learner),'Only normalization arithmetic may differ')


@torch.no_grad()
def learner(models,frame):
    meta=load(q.RESULT)
    check(meta['summary']==q.summarize(meta['records']) and meta['summary']['eligible']
          and meta['authority']==digest(q.AUTH) and meta['practice']==digest(q.study.RESULT),
          'No approved learner case')
    inputs,records,book=q.source()
    check(meta['head']==book.head,'Ledger changed')
    known={r['slot']:r for r in meta['records']}
    parts=[]
    missing=[]
    errors=[]
    for row in inputs:
        k=row['slot']
        r=records[k]
        y=q.sample(row,r,book)
        check(q.identity(y)==known[k]['labels'],'Altered teaching evidence')
        if y is None:
            missing.append(k)
            continue
        folder=q.study.STORE/k
        seal=load(folder/'seal.json')
        verify(folder,{k:seal[k] for k in ('motion.npz','admission.json','learner.bin')})
        m=unpack(folder/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        n=len(ids)
        raw=np.fromfile(folder/'learner.bin','<f4').reshape(-1,FLOATS)[:n]
        opt=load(folder/'admission.json')['measurement']['parameters'][:6]
        optical=predicted_frame(frame,opt,np.asarray(DEST,np.float32))
        xyz,J,pinv=map(np.stack,zip(*(robot(curr) for curr in m['q'][ids])))
        b=raw[:,88:280].copy().reshape(n,3,64)
        check(np.array_equal(b[:,:,52:54],normalized(m['q'][ids,7:])) and
              np.array_equal(b[:,:,54:56],normalized(m['targets'][ids-1,7:])),
              'Noncausal command or measurement')
        y.update(frame=np.repeat(optical[None],n,axis=0),b=b,j=J,pinv=pinv)
        x={name:torch.as_tensor(a,device='cuda') for name,a in y.items()}
        a,e,_=[torch.stack(v) for v in zip(*(predict(net,x,i,slice(None)) for i,net in enumerate(models)))]
        x.update(prior=a[:,:,0].transpose(0,1).contiguous(),old_event=e[:,:,0].transpose(0,1).contiguous())
        old=torch.as_tensor(raw.copy(),device='cuda')
        err=float((a.mean(0)[:,0]-old[:,:8]).abs().max())
        check(err<=.0001 and torch.equal(decision(e.mean(0)[:,0]),decision(old[:,64:67])) and
              torch.equal(a.mean(0)[:,0,7]>=.0225,old[:,7]>=.0225),'Frozen actor disagreement')
        errors.append(err)
        parts.append((k,r['group'],r['condition'],x))
    check(len(parts)+len(missing)==64 and set(known)==set(records),'Learner schedule drift')
    return collect(parts,missing),max(errors)


def difference():
    rows,records,book=q.source()
    known=load(q.RESULT)
    check(known['head']==book.head,'Unbound correction source')
    n=disagreement=0
    maximum=0.
    for r in rows:
        folder=q.study.STORE/r['slot']
        check(digest(folder/'seal.json')==book.sources[folder.name].payload,'Source mismatch')
        seal=load(folder/'seal.json')
        verify(folder,{k:seal[k] for k in ('learner.bin','motion.npz')})
        m=unpack(folder/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        check(len(ids)==records[folder.name]['place'],'Lost invocation')
        if not len(ids):continue
        n+=len(ids)
        b=np.fromfile(folder/'learner.bin','<f4').reshape(-1,FLOATS)[:len(ids),88:280].reshape(-1,3,64)
        values=np.concatenate((m['q'][ids,7:],m['targets'][ids-1,7:]),axis=1)
        reference=b[:,:,52:56]
        check(np.array_equal(reference,normalized(values)),'Actor-device difference')
        err=abs(reference-np.repeat((values/.04)[:,None],3,1))
        disagreement+=int(np.count_nonzero(err))
        maximum=max(maximum,float(err.max()))
    check(n==load(q.study.RESULT)['summary']['place'] and disagreement>0,'Unreproduced fault')
    return dict(steps=n,values=n*12,host_different=disagreement,host_max=maximum,actor_different=0)


def register():
    check(not fit.STORE.exists() and not fit.RESULT.exists() and not LOCK.exists()
          and 'ValueError: Noncausal command or measurement' in FAIL.read_text(),'Late amendment')
    exact_scope()
    verify(ROOT,load(fit.AUTH)['sources'])
    verify(ROOT,load(fit.LOCK)['sources'])
    diff=difference()
    files=[fit.AUTH,fit.LOCK,fit.PLAN,HERE/'coord_native.py',HERE/'coord_data.py',HERE/'coord_fit.py',
           HERE/'tests/test_coord_native.py']
    publish(LOCK,dict(sources=hashes(files),diagnosis=diff,failure=digest(FAIL),created=time.time_ns(),
                checkpoints=0,change='Exact Torch CUDA finger normalization in both parity checks only.',
                training_contract=digest(fit.LOCK),live=False,external=False,promotion=False))


def evaluate(write=False):
    exact_scope()
    a=load(LOCK)
    verify(ROOT,a['sources'])
    check(a['training_contract']==digest(fit.LOCK) and a['diagnosis']==difference(),'Parity drift')
    with patch.object(data,'learner',learner):
        return dict(fit.evaluate(write),parity=digest(LOCK))


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='fit':
        check(not fit.RESULT.exists(),'Already evaluated')
        result=evaluate(True)
        publish(fit.RESULT,result)
        print(result['summary'])
    elif op=='verify':check(evaluate()==load(fit.RESULT),'Different fitted predictions')
    else:raise ValueError('Invalid mode')


if __name__=='__main__':main()
