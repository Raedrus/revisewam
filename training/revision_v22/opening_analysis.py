"""Diagnose the operative jaw mechanism exclusively on signed P1 motor practice."""
import sys
import time
import numpy as np
import torch
from training.revision_v2.contracts import DEST
from training.revision_v2.replay import unpack
from training.revision_v2.features import robot
from training.revision_v2.policy import tensor
from training.revision_v21.executor import LOG
from . import opening_practice as run
from .contracts import ROOT,HERE,check,load,digest,verify,publish,hashes
from .release_actor import ReleaseActor,predicted_frame

AUTH=run.REPORT/'decomposition-authority.json'
RESULT=run.REPORT/'decomposition.json'


def register():
    check(not run.REPLAY.exists() and not RESULT.exists(),'Retrospective registration')
    run.jobs()
    files=[run.AUTH,run.PLAN,HERE/'opening_analysis.py',HERE/'tests/test_opening_analysis.py',
           HERE/'release_actor.py',ROOT/'training/revision_v2/features.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),policy=load(run.AUTH)['actor'],
         purpose='Apply the thresholds registered before capture. Count qualifying episodes once. '
                 'For disagreement require opposite member decisions on a consequential partial tick. '
                 'Count trigger support separately by distinct parents. No outcome access.'))


def characterize(targets,gaps,members):
    n=len(targets)
    check(gaps.shape==(n+1,) and members.shape==(n,3) and np.isfinite(members).all()
          and np.isfinite(gaps).all() and np.isfinite(targets).all(),'Bad support')
    full=np.flatnonzero(targets>=45.)
    t=int(full[0]) if len(full) else n
    partial=np.flatnonzero((targets[:t]>=16.) & (targets[:t]<45.))
    moved=[int(i) for i in partial if targets[i]>=gaps[i]+1 and gaps[i+1]>=gaps[i]+.25]
    split=(members.min(1)<45.)&(members.max(1)>=45.)
    return dict(request=t if t<n else None,partial=partial.tolist(),consequential=moved,
        split=[i for i in moved if split[i]],loss=bool((gaps[:t+1]<16.).any()),
        different=int(np.count_nonzero(split)),max_range=float(np.ptp(members,axis=1).max()),
        observations=[dict(k=int(i),gap=float(gaps[i]),next_gap=float(gaps[i+1]),
              mean=float(targets[i]),members=members[i].tolist()) for i in np.unique(
                   np.concatenate((partial,np.arange(max(0,t-2),min(t+2,n)))))])


def summary(rows):
    def count(criterion):
        keep=[r for r in rows if r['metrics'] is not None and criterion(r['metrics'])]
        return dict(examples=len(keep),groups=len({r['parent'] for r in keep}))
    counts={k:count(lambda x:bool(x[k])) for k in ('partial','consequential','split','loss')}
    counts['request']=count(lambda x:x['request'] is not None)
    widen=counts['consequential']
    support=(widen['examples']>=4 and widen['groups']>=2) or counts['loss']['groups']>=2
    coordination=bool(support and widen['examples']>0 and counts['split']['examples']*2>=widen['examples'])
    return dict(counts=counts,timing_evidence=support,coordination_evidence=coordination,
                assigned=len(rows),place_steps=sum(r['n'] for r in rows))


def load_models():
    src,files,frame=run.components()
    verify(src,files)
    models=[]
    for name in sorted(files):
        m=ReleaseActor()
        m.load_state_dict(torch.load(src/name,weights_only=True,map_location='cpu'))
        models.append(m.cuda().eval().requires_grad_(False))
    check(len(models)==3,'Changed ensemble')
    return models,frame


@torch.inference_mode()
def record(row,book,seen,models,frame):
    f=run.STORE/row['slot']
    check(digest(f/'seal.json')==book.sources[f.name].payload==seen['seal'] and
          book.slots[f.name].role=='actor_rollin_fit','Unpermitted archive')
    seal=load(f/'seal.json')
    verify(f,{k:seal[k] for k in ('motor.bin','motion.npz')})
    m=unpack(f/'motion.npz')
    where=np.flatnonzero(m['stage']==2)
    result=dict(slot=f.name,parent=book.slots[f.name].parent,n=len(where),metrics=None)
    check(len(where)==seen['place'],'Incomplete replay')
    if not len(where):return result
    verify(f,{'admission.json':seal['admission.json']})
    obs=load(f/'admission.json')
    check(obs['decision']['admit'] is True and obs['tick']==where[0] and
          np.all(np.diff(where)==1),'Admission or stage drift')
    log=np.fromfile(f/'motor.bin',LOG)
    x=np.asarray(DEST,np.float32)
    predicted=predicted_frame(frame,obs['measurement']['parameters'][:6],x)
    ref=tensor(predicted)[None]
    goal=tensor(x)[None]
    members=[]
    outputs=[]
    poses=[]
    for i in where:
        check(log[i]['stage']==2 and np.array_equal(m['targets'][i],log[i]['target']),'Veto mismatch')
        angles,_,inv=robot(m['q'][i])
        poses.append(angles)
        basis=tensor(inv)[None]
        state=tensor(log[i]['raw'][88:280].copy()).reshape(3,1,64)
        actions=[]
        events=[]
        for j,net in enumerate(models):
            u,y,_=net.head(state[j],goal,basis,ref)
            actions.append(u)
            events.append(y)
        stacked=torch.stack(actions)
        members.append(stacked[:,0,0,7])
        outputs.append(torch.cat([stacked.mean(0).flatten(),torch.stack(events).mean(0).flatten()]))
    check(np.array_equal(torch.stack(outputs).cpu().numpy(),log['raw'][where,:88]),'Cannot identify member effects')
    members=torch.stack(members).cpu().double().numpy()*2000
    jaw=m['targets'][where,7:].sum(axis=1,dtype=np.float64)*1000
    check(np.max(abs(members.mean(1)-jaw))<.00002,'Jaw changed by guard')
    gap=m['q'][where[0]:where[-1]+2,7:].sum(axis=1,dtype=np.float64)*1000.
    metrics=characterize(jaw,gap,members)
    t=metrics['request']
    if t is not None:
        pose=np.asarray(poses)
        metrics.update(xy_error_mm=float(np.linalg.norm(pose[t,:2]-predicted[:2])*1000),
            z_error_mm=float((pose[t,2]-predicted[2])*1000),
            delta_mm=float(np.linalg.norm(pose[t,:3]-pose[max(0,t-1),:3])*1000),
            gap=float(gap[t]),request_range_mm=float(np.ptp(members[t])))
    result['metrics']=metrics
    return result


def run_analysis():
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    verify(ROOT,load(AUTH)['sources'])
    rows=run.jobs()
    book=run.ledger.authorize(run.CYCLE,run.prior())
    report=load(run.REPLAY)
    check(report['head']==book.head and report['authority']==digest(run.AUTH)
          and len(rows)==report['assigned']==56,'Unsigned motor practice')
    seen={s['slot']:s for s in report['records']}
    models,frame=load_models()
    records=[record(r,book,seen[r['slot']],models,frame) for r in rows]
    stats=summary(records)
    publish(RESULT,dict(summary=stats,records=records,authority=digest(AUTH),source=digest(run.REPLAY),
                 head=book.head,selection=False,training=False,external=False))
    print(stats)


if __name__=='__main__':
    {'register':register,'analyze':run_analysis}[sys.argv[1]]()
