"""M2 demonstration endpoint audit and read-only finish probes on prior development data."""
from collections import Counter
import sys
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from training.revision_v2.control_data import steps
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from . import continuation as task,continuation_fit as f
from .contracts import ROOT,HERE,DESIGN,check,verify,hashes,digest,load,publish

S=f.clone.signed
PLAN=ROOT/'plans/revision-v22-finish-evidence.json'
REPORT=ROOT/'reports/revision-v22-finish-20261215'
AUTH=REPORT/'authority.json'
AUDIT=REPORT/'demonstrations.json'
LOCK=REPORT/'readouts.json'
RESULT=REPORT/'predictions.json'


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and cfg['fit']=='demo_fit' and cfg['readout']=='actor_rollin_fit'
          and not any(cfg[k] for k in ('live','promotion','external','confirmation','refit'))
          and not REPORT.exists(),'Scope drift')
    receipt=task.REPORT/'verification.json'
    verify(ROOT,load(receipt)['artifacts'])
    check(not load(receipt)['summary']['fit']['passed'],'Unregistered predecessor')
    files=[PLAN,DESIGN,receipt,S.SCHEDULE,S.AUTH,S.RESULT,S.PROBE,S.ledger.locked(S.CYCLE),
           f.AUTH,f.CACHE,f.LOCK,f.release_refit.FROZEN,task.ledger.locked(task.CYCLE),
           HERE/'finish_evidence.py',HERE/'tests/test_finish_evidence.py',
           HERE/'clearance_demo.py',HERE/'clearance_teacher.py',HERE/'signed_demo.py',
           HERE/'release_data.py',HERE/'release_actor.py',HERE/'coord_data.py',HERE/'continuation_data.py',
           ROOT/'training/revision_v2/control_data.py',ROOT/'training/revision_v2/sensors.py',
           ROOT/'training/revision_v21/actors.py']
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),external=False,live=False,promotion=False))


def classify(height,limit=95):
    """A command can be present yet its implicit completion label can be unobserved."""
    z=np.asarray(height)
    check(z.ndim==1 and np.isfinite(z).all() and 1<len(z)<=limit+1 and
          np.all(z[:-1]<.110),'Invalid withdrawal history')
    if z[-1]>=.110:return 'observed'
    check(len(z)==limit+1,'Early exit without explanation')
    return 'censored'


def supported(events,kind):
    check(events.ndim==2 and kind in ('observed','censored') and
          events[-1,0]==1 and not (events[:-1,0]==1).any(),'Wrong final command index')
    valid=events!=-100
    return valid & ((events!=1) if kind=='censored' else True)


def audit():
    verify(ROOT,load(AUTH)['sources'])
    rows={r['slot']:r for r in S.jobs()}
    records,_=f.clone.data.sources()
    result=[]
    for r in records:
        k=r['slot']
        folder=S.STORE/k
        verify(folder,load(folder/'seal.json'))
        m=unpack(folder/'motion.npz')
        u=task.prefix.written(folder,m)
        ids=np.flatnonzero(m['stage']==2)
        item=dict(slot=k,group=r['group'],goal=rows[k]['goal'],status=r['status'],ticks=len(ids))
        check(len(ids)==r['count'],'Missing action')
        if not len(ids):
            result.append(dict(item,kind='absent'))
            continue
        info=load(folder/'outcome.json')
        check(S.d.reconstruct(folder,m,info)==len(ids) and info['teacher_release'] and
              (np.diff(ids)==1).all() and (m['stage'][ids[-1]+1:]==3).all()
              and len(u)==ids[-1]+46,'Unverified teacher')
        applied=u[ids]
        q=m['q'][ids[0]:ids[-1]+2]
        opened=np.flatnonzero(applied[:,7]>=.0225)
        check(len(opened)>22 and np.array_equal(opened,np.arange(opened[0],len(applied))) and
              (applied[opened,7:]==np.float32(.04)).all() and
              np.max(q[:,7:].sum(1))>=.045,'No instructor opening')
        h=[float(tip_pose(x)[0][2]) for x in q[opened[0]+22:]]
        kind=classify(h)
        _,events,mask=steps(q,applied)
        valid=supported(events,kind)
        check(valid.shape==mask.shape and (valid<=mask).all(),'Invalid label mask')
        result.append(dict(item,kind=kind,withdraw_commands=len(h)-1,first_row_finish=int(events[-1,0]),
            finish_rows=int((events==1).sum()),censored_rows=int((mask&~valid).sum()),
            at_event_mm=1000*h[-2],after_command_mm=1000*h[-1],
            settled_mm=1000*float(tip_pose(m['q'][-1])[0][2])))
    return dict(authority=digest(AUTH),records=result,counts=dict(Counter(x['kind'] for x in result)),
           command_rows=sum(r['ticks'] for r in result),masked_event_rows=sum(r.get('censored_rows',0) for r in result),
           live=False,external=False)


def logistic(x,y,w):
    check(x.ndim==2 and len(x)==len(w)==len(y) and np.isfinite(x).all()
          and np.isin(y,[0,1]).all() and set(y[w>0])=={0,1} and (w>=0).all(),'Invalid design')
    # Fixed scaling across the two label arms. Only the event weights vary.
    x=x.astype(np.float64)
    centre=x.mean(0)
    scale=x.std(0).clip(min=1e-6)
    a=np.column_stack(((x-centre)/scale,np.ones(len(y))))
    w=w/w.sum()
    def objective(coef):
        z=a@coef
        loss=np.dot(w,np.logaddexp(0,z)-y*z)+.0005*np.dot(coef[:-1],coef[:-1])
        grad=a.T@(w*(expit(z)-y))
        grad[:-1]+=.001*coef[:-1]
        return loss,grad
    sol=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',
                 options={'maxiter':2000,'ftol':1e-14,'gtol':1e-9})
    check(sol.success and abs(sol.jac).max()<1.e-6 and np.isfinite(sol.x).all(),'No convergence')
    return dict(centre=centre.tolist(),scale=scale.tolist(),coefficients=sol.x.tolist(),
                loss=float(sol.fun),gradient=float(abs(sol.jac).max()))


def score(x,readout):
    coef=np.asarray(readout['coefficients'])
    return ((x.astype(np.float64)-readout['centre'])/readout['scale'])@coef[:-1]+coef[-1]


@torch.no_grad()
def features(models,cache):
    x=cache.x
    out=[]
    for i,model in enumerate(models):
        captured=[]
        handle=model.event.register_forward_pre_hook(lambda net,args:captured.append(args[0].detach()))
        try:_,event,_=f.data.predict(model,x,i,slice(None))
        finally:handle.remove()
        check(len(captured)==1 and captured[0].shape==(len(x['b']),128),'Wrong P1 trunk')
        state=x['b'][:,i]
        local=state[:,[42,48,52,53,54,55]]
        out.append(dict(local=local.cpu().numpy(),trunk=captured[0].cpu().numpy(),
                        old=event[:,0].cpu().numpy()))
    return out


def estimate():
    f.prepare()
    inventory=load(AUDIT)
    check(inventory==audit(),'Changed teacher inventory')
    rows={v['slot']:v for v in inventory['records']}
    models,_=f.base.load_models()
    demo,_=f.data.demos(models)
    x=features(models,demo)
    observed=np.ones(len(demo.x['b']),bool)
    w=np.zeros(len(observed))
    y=demo.x['events'][:,0].cpu().numpy()
    for s in demo.segments:
        record=rows[s.key]
        e=demo.x['events'][s.begin:s.end].cpu().numpy()
        observed[s.begin:s.end]=supported(e,record['kind'])[:,0]
        w[s.begin:s.end]=1./(s.end-s.begin)
    check(len(rows)==demo.starts==56 and int((~observed).sum())==inventory['counts']['censored']
          and len(demo.absent)==inventory['counts']['absent'],'Missing example')
    w*=np.where(y==1,45.,1.)
    params={}
    for path in ('local','trunk'):
        for name,mask in (('original',np.ones_like(observed)),('censored',observed)):
            params[path+'_'+name]=[logistic(m[path],y,w*mask) for m in x]
    return dict(audit=digest(AUDIT),authority=digest(AUTH),probes=params,live=False,external=False,
                refit=False,promotion=False)


def measure(margin,opening,z):
    check(opening is not None and margin.shape==z.shape and np.isfinite(margin).all(),'Invalid trace')
    stop=task.first(margin[opening:]>=0)
    t=opening+stop if stop is not None else None
    return dict(before_open=bool((margin[:opening]>=0).any()),tick=t,
                early_ticks=None if t is None else int(len(z)-1-t),
                height_mm=None if t is None else float(z[t])*1000,
                outcome='missing' if t is None else 'valid' if z[t]>=.09 else 'low')


def evaluate():
    verify(ROOT,load(AUTH)['sources'])
    fitted=load(LOCK)
    check(fitted['authority']==digest(AUTH) and fitted['audit']==digest(AUDIT),'Detached probe')
    models,practice=f.cache()
    x=features(models,practice)
    timeline=practice.x
    origins={r['slot']:r for r in load(task.SCHEDULE)['rows']}
    gains={}
    for name,params in fitted['probes'].items():
        path=name.split('_')[0]
        gains[name]=np.mean([score(m[path],v) for m,v in zip(x,params,strict=True)],0)
    e=np.mean([m['old'] for m in x],0)
    gains['unchanged']=e[:,1]-np.maximum(e[:,0],np.nextafter(e[:,2],np.float32(np.inf)))
    check(set(r['group'] for r in origins.values()).isdisjoint(r['group'] for r in load(AUDIT)['records']),
          'Training overlap')
    active={s.key:s for s in practice.segments}
    records=[]
    for k,row in origins.items():
        item=dict(slot=k,group=row['group'],goal=row['goal'],condition=row['condition'],measures={})
        if k not in active:
            item['state']='absent'
        else:
            seg=active[k]
            sl=slice(seg.begin,seg.end)
            if int(timeline['events'][seg.end-1,0])==1:
                item['state']='observed'
                opening=task.first(timeline['opened'][sl].cpu().numpy())
                z=timeline['z'][sl].cpu().numpy()
                item['measures']={method:measure(v[sl],opening,z) for method,v in gains.items()}
            else:
                check(int(timeline['events'][seg.end-1,0])==2,'Unknown final sensor response')
                item['state']='veto'
        records.append(item)
    counts=dict(Counter(v['state'] for v in records))
    check(len(records)==112 and counts==dict(absent=18,veto=6,observed=88),'Changed exercise')
    result={}
    for key in gains:
        y=[r['measures'][key] for r in records if r['measures']]
        result[key]=dict(before_open=sum(r['before_open'] for r in y),**dict(Counter(r['outcome'] for r in y)))
    return dict(lock=digest(LOCK),records=records,counts=counts,summary=result,external=False,
                deployment=False,promotion=False,qualification=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='audit':publish(AUDIT,audit())
    elif op=='fit':
        check(not LOCK.exists() and not RESULT.exists(),'Readouts already sealed')
        publish(LOCK,estimate())
    elif op=='evaluate':publish(RESULT,evaluate())
    elif op=='verify':
        check(load(LOCK)==estimate() and load(RESULT)==evaluate(),'Evidence changed')
    else:raise ValueError('Unknown step')


if __name__=='__main__':main()
