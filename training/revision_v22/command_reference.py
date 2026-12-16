"""One reference coordinate. Keep the permission boundary and the original event test."""
import sys
import time
import numpy as np
import torch
from training.revision_v2.replay import unpack
from training.revision_v2.features import robot
from training.revision_v2.contracts import DEST
from . import release_pose as pose,release_data as data,signed_demo as signed
from . import onset_observer as observer,settling_practice as practice,release_replay as clone
from .contracts import ROOT,HERE,DESIGN,check,verify,load,digest,hashes,publish
from .release_actor import predicted_frame

PLAN=ROOT/'plans/revision-v22-command-reference.json'
AUTH=observer.REPORT/'command-authority.json'
RESULT=observer.REPORT/'command-result.json'
STORE=observer.STORE.parent/'command-reference'


def register():
    cfg=load(PLAN)
    original=load(observer.RESULT)
    check(not STORE.exists() and not RESULT.exists() and cfg['design']==digest(DESIGN) and
          not any(cfg[k] for k in ('external','promotion','live','confirmation')) and
          not original['summary']['representation_study'] and original['summary']['arms']['history']['spurious']==3,
          'Wrong hypothesis')
    verify(ROOT,load(observer.AUTH)['sources'])
    verify(observer.STORE,original['checkpoints'])
    files=[PLAN,DESIGN,observer.PLAN,observer.AUTH,observer.RESULT,HERE/'command_reference.py',
           HERE/'tests/test_command_reference.py',signed.RESULT,signed.PROBE,practice.old.REPLAY,
           clone.RESULT,HERE/'release_pose.py',HERE/'release_data.py',HERE/'settling_practice.py',
           HERE/'clearance_teacher.py',HERE/'release_actor.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),role='actor_sensing',
           writable=['height regression','observer.project','observer.memory','observer.head'],
           external=False,confirmation=False,promotion=False,live=False))


def single_column(baseline,updated):
    # Keep serialized optical regressions for all other axes exactly as published.
    check(baseline.keys()==updated.keys() and baseline['mean']==updated['mean'] and
          baseline['scale']==updated['scale'],'Regressor basis mismatch')
    result=dict(baseline)
    for key in ('bias','weight'):
        src=np.array(baseline[key],np.float64)
        src[...,2]=np.array(updated[key])[...,2]
        result[key]=src.tolist()
    return result


def reference():
    rows,approved=data.sources()
    samples=[]
    for row in rows:
        if not row['count']:continue
        f=signed.STORE/row['slot']
        verify(f,load(f/'seal.json'))
        m=unpack(f/'motion.npz')
        t=np.flatnonzero((m['stage']==2)&(m['targets'][:,7:].sum(1,dtype=np.float64)>=.045))
        check(len(t)>0,'Missing teacher opening')
        i=t[0]
        actual=np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)
        check(np.array_equal(actual[i],m['targets'][i]),'Undemonstrated command')
        x,_,response=pose.extract(f)
        target=response.copy()
        target[2]=((robot(actual[i])[0]-pose.BASE)*pose.SCALE)[2]
        samples.append((row['group'],x,response,target))
    check(len(samples)==48,'Changed teaching support')
    g=np.array([e[0] for e in samples])
    x,y,z=map(np.stack,zip(*(e[1:] for e in samples)))
    measured=pose.fit(x,y)
    check(measured==approved['model'],'Original reference drift')
    command=single_column(measured,pose.fit(x,z))
    stats={}
    for k,m in (('measured',y),('command',z)):
        prediction=np.zeros(len(g))
        for name in sorted(set(g.tolist())):
            omit=g==name
            prediction[omit]=pose.predict(pose.fit(x[~omit],m[~omit]),x[omit])[:,2]
        diff=prediction-z[:,2]
        stats[k]=dict(median_signed=float(np.median(diff)),absolute_p90=float(np.quantile(np.abs(diff),.9)),
                      max_absolute=float(abs(diff).max()))
    return measured,command,stats


def observed(folder,ids,m,model):
    a=load(folder/'admission.json')
    check(a['tick']==ids[0] and a['decision']['admit'] is True,'Missing optical reading')
    estimate=predicted_frame(model,a['measurement']['parameters'][:6],np.asarray(DEST,np.float32))
    return observer.measured(m['q'][ids],estimate)


def assisted(model):
    prior,omitted=observer.cohort()
    episodes=[]
    for k,g,x,event in prior:
        folder=practice.STORE/k
        m=unpack(folder/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)[:len(x)]
        changed=observed(folder,ids,m,model)
        check(np.array_equal(x[:,[0,2,3]],changed[:,[0,2,3]]),'Changed covariate')
        episodes.append((k,g,changed,event))
    return episodes,omitted


def previous(baseline,model):
    books=practice.prior()
    source=[('clone',clone.RESULT,practice.roll.STORE,books[1]),
            ('extra_demo',practice.old.REPLAY,practice.old.STORE,books[-1])]
    examples=[]
    omit=[]
    alg=[]
    for name,result,folder,book in source:
        info=load(result)
        check(book.head==info['head'] and {r['slot'] for r in info['records']}==set(book.sources),
              'Unverified practice')
        for r in info['records']:
            k=r['slot']
            f=folder/k
            check(book.slots[k].role=='actor_rollin_fit' and digest(f/'seal.json')==book.sources[k].payload==r['seal'],
                  'Unverified source')
            if not r['place']:
                omit.append(k)
                continue
            seal=load(f/'seal.json')
            verify(f,{a:seal[a] for a in ('motion.npz','admission.json')})
            m=unpack(f/'motion.npz')
            ids=np.flatnonzero(m['stage']==2)
            a=load(f/'admission.json')
            teacher=practice.Instructor(a['measurement']['parameters'])
            target=None
            for i,t in enumerate(ids):
                expected=teacher.step(m['q'][t])
                check(teacher.lost is None,'Unlabelled observation')
                if expected>=.0225:
                    target=i
                    break
                if m['targets'][t,7]>=.0225:break
            prefix=ids[:i+1]
            x=observed(f,prefix,m,baseline)
            y=observed(f,prefix,m,model)
            examples.append((k,book.slots[k].parent,x,target))
            alg.append((k,book.slots[k].parent,y,target))
    check(len(examples)==82 and len(omit)==16 and len({r[1] for r in examples})==7,'Wrong old cohort')
    return examples,alg,omit


def stats(rows,arm):
    return dict(n=len(rows),nll=float(np.mean([r[arm]['nll'] for r in rows])),
                **{key:sum(r[arm]['kind']==key for r in rows) for key in
                   ('exact','early','missed','quiet','spurious')})


def screen(errors,summary,a,b):
    prior=errors['measured']['absolute_p90']
    now=errors['command']['absolute_p90']
    return bool(now<=.1 and now<prior*.5 and summary['representation_study'] and
                b['exact']>=a['exact'] and b['early']+b['spurious']<=a['early']+a['spurious']
                and b['nll']<=a['nll'])


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify(ROOT,load(AUTH)['sources'])
    verify(observer.STORE,load(observer.RESULT)['checkpoints'])
    baseline,model,err=reference()
    cfg=load(observer.PLAN)
    episodes,omitted=assisted(model)
    before,after,missing=previous(baseline,model)
    check(not {r[1] for r in episodes}.intersection(r[1] for r in after),'Overlapping groups')
    earlier=[dict(key=k,group=g,n=len(x),onset=t) for k,g,x,t in before]
    recorded=[dict(key=k,group=g,n=len(x),inputs=digest(x.tobytes()),onset=t) for k,g,x,t in episodes]
    files={}
    for name in cfg['arms']:
        arrays=observer.batch(episodes,cfg['history'],name=='current')
        for fold,(held,ids) in enumerate(arrays[-1].items()):
            preds=[]
            for seed in cfg['seeds']:
                torch.manual_seed(seed)
                net=observer.Observer().cuda()
                dest=STORE/name/f'{fold}-{seed}.pt'
                if write and not dest.exists():
                    observer.train(net,arrays,held,seed,cfg)
                    publish(dest,observer.j.save_tensor({k:v.cpu() for k,v in net.state_dict().items()}))
                files[str(dest.relative_to(STORE))]=digest(dest)
                net.load_state_dict(torch.load(dest,weights_only=True,map_location='cuda'))
                with torch.inference_mode():preds.append(net.eval()(arrays[0][ids]).sigmoid().cpu())
            estimate=torch.stack(preds).mean(0)
            for j,i in enumerate(ids.tolist()):
                r=recorded[i]
                check(held==r['group'] and name not in r,'Invalid fold')
                r[name]=observer.outcome(estimate[j,:r['n']].numpy(),r['onset'])
            print(name,fold,flush=True)
    transfer={}
    for arm,records,root in (('measured',before,observer.STORE),('command',after,STORE)):
        features=observer.batch(records,cfg['history'],False)[0]
        preds=[]
        for fold in range(4):
            for seed in cfg['seeds']:
                net=observer.Observer().cuda()
                path=root/'history'/f'{fold}-{seed}.pt'
                net.load_state_dict(torch.load(path,weights_only=True,map_location='cuda'))
                with torch.inference_mode():preds.append(net.eval()(features).sigmoid().cpu())
        ensemble=torch.stack(preds).mean(0)
        for i,r in enumerate(earlier):
            r[arm]=observer.outcome(ensemble[i,:r['n']].numpy(),r['onset'])
        transfer[arm]=stats(earlier,arm)
    summary=observer.summarize(recorded)
    return dict(authority=digest(AUTH),reference=model,errors=err,checkpoints=files,
                records=recorded,omitted=omitted,summary=summary,earlier=earlier,missing=missing,transfer=transfer,
                permits_representation_study=screen(err,summary,transfer['measured'],transfer['command']),
                actor_update=False,live=False,promotion=False,external=False,confirmation=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Finished')
        data=evaluate(True)
        publish(RESULT,data)
        print(data['errors'],data['transfer'],data['permits_representation_study'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Mismatch')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
