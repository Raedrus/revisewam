"""Post hoc diagnostic only. Decode identical recorded states without advancing either policy."""
from collections import Counter
import time
import sys
import numpy as np
import torch
from training.revision_v2.contracts import DEST
from training.revision_v2.replay import unpack
from training.revision_v21.executor import LOG
from . import temporal_validation as test,temporal_policy as runtime,opening_analysis
from . import onset_observer,command_reference
from .release_actor import predicted_frame
from .contracts import ROOT,HERE,DESIGN,check,digest,load,serial,publish,verify,hashes

PLAN=ROOT/'plans/revision-v22-temporal-shadow.json'
AUTH=test.REPORT/'shadow-authority.json'
RESULT=test.REPORT/'shadow-result.json'


def register():
    cfg=load(PLAN)
    data=load(test.RESULT)
    check(cfg['design']==digest(DESIGN) and cfg['role']=='actor_valid' and cfg['post_hoc']
          and not any(cfg[k] for k in ('training','promotion','new_trials','external','confirmation'))
          and data['blind']==digest(test.BLIND) and not data['summary']['allows_qualification']
          and len(test.jobs())==84,'Invalid scope')
    paths=[PLAN,DESIGN,test.RESULT,test.AUTH,test.BLIND,test.fit.RESULT,test.fit.STORE/'bundle.json',
           HERE/'temporal_shadow.py',HERE/'opening_analysis.py',HERE/'temporal_policy.py',
           HERE/'command_reference.py',HERE/'onset_observer.py',HERE/'release_actor.py',
           HERE/'motion_readout.py',HERE/'tests/test_temporal_shadow.py']
    publish(AUTH,dict(sources=hashes(paths),time_ns=time.time_ns(),role=cfg['role'],post_hoc=True))


def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def compare(p,t,actual,policy):
    check(policy in test.ARMS and p.ndim==1 and p.shape==t.shape==actual.shape and len(p)>0
          and all(np.isfinite(x).all() for x in (p,t,actual)),'Missing decoder output')
    def describe(x):
        return dict(peak_mm=float(x.max())*2000.,first=first(x>=.0225))
    active,other=(p,t) if policy=='parent' else (t,p)
    error=float(np.abs(actual-active).max())
    check(error<=.000002 and np.array_equal(actual>=.0225,active>=.0225),'Factual request mismatch')
    split=first((p>=.0225)!=(t>=.0225))
    delta=first(np.abs(p-t)>.00002)
    return dict(parent=describe(p),temporal=describe(t),first_difference=delta,
                request_disagreement=split,own_error_m=error,
                any_shadow_request=bool((other>=.0225).any()))


def decode(states,prior_q,previous,estimate,motion,models,decoder):
    """Inputs end at the current tick. There is no response or outcome parameter."""
    n=len(states)
    def tensor(x):return torch.as_tensor(x,device='cuda')
    h=tensor(states.copy()).reshape(n,3,64)
    q=tensor(prior_q.copy())
    u=tensor(previous.copy())
    check(torch.equal(h[:,:,52:54],(q/.04)[:,None].expand(-1,3,-1)) and
          torch.equal(h[:,:,54:56],(u/.04)[:,None].expand(-1,3,-1)),'Misaligned finger inputs')
    goal=tensor(np.asarray(DEST,np.float32))[None]
    logits=[]
    for j,model in enumerate(models):
        _,_,z=model.head(h[:,j],goal,h.new_zeros(n,7,6),tensor(estimate)[None])
        logits.append(z[:,0])
    logit=torch.stack(logits,1)
    x=onset_observer.windows(tensor(motion),8,False)
    a=.002+.038*logit.sigmoid()
    b=decoder(x,logit,q.sum(1,keepdim=True),u.sum(1,keepdim=True))
    return a.mean(1).cpu().numpy(),b.mean(1).cpu().numpy()


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify(ROOT,load(AUTH)['sources'])
    book=test.ledger.authorize(test.CYCLE,test.previous(),use='screen')
    data=load(test.RESULT)
    check(data['head']==book.head and data['summary']==test.summary(data['records']),'Wrong panel')
    models,frame=opening_analysis.load_models()
    context=runtime.MotionContext(test.fit.STORE)
    rows=[]
    for record in data['records']:
        k=record['slot']
        f=test.STORE/k
        check(digest(f/'seal.json')==book.sources[k].payload==record['seal'] and
              book.slots[k].role=='actor_valid','Unapproved evidence')
        seal=load(f/'seal.json')
        verify(f,{x:seal[x] for x in ('motion.npz','motor.bin')})
        m=unpack(f/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        row=dict(slot=k,policy=record['policy'],n=len(ids),reading=None)
        rows.append(row)
        check(len(ids)==record['place'],'Missing commands')
        if not len(ids):continue
        verify(f,{'admission.json':seal['admission.json']})
        sensor=load(f/'admission.json')['measurement']['parameters'][:6]
        optical=predicted_frame(frame,sensor,np.asarray(DEST,np.float32))
        motion=command_reference.observed(f,ids,m,context.reference)
        log=np.fromfile(f/'motor.bin',LOG)[ids]
        check(np.all(log['stage']==2) and ids[0]>0 and np.all(np.diff(ids)==1),'Wrong actor history')
        p,t=decode(log['raw'][:,88:280],m['q'][ids,7:],m['targets'][ids-1,7:],optical,
                   motion,models,context.decoder)
        row['reading']=compare(p,t,log['raw'][:,7],record['policy'])
    counts={}
    for a in test.ARMS:
        values=[v['reading'] for v in rows if v['policy']==a and v['n']]
        cells=Counter(('both' if x['temporal']['first'] is not None else 'parent_only')
                      if x['parent']['first'] is not None else
                      ('temporal_only' if x['temporal']['first'] is not None else 'neither') for x in values)
        counts[a]=dict(cells)
    check(len(rows)==84 and len(set(v['slot'] for v in rows))==84,'Missing assigned starts')
    return dict(records=rows,summary=counts,calls=sum(v['n'] for v in rows),authority=digest(AUTH),
                verdict=digest(test.RESULT),post_hoc=True,training=False,promotion=False,external=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='check':
        value=evaluate()
        publish(RESULT,value)
        print(value['summary'],value['calls'])
    else:raise ValueError('Invalid stage')


if __name__=='__main__':main()
