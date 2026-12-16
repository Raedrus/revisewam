"""Reconstruct every invocation from native frames. Neither the live model nor the reviewer can open grades."""
import sys,time
import numpy as np
import cv2
from training.revision_v2.contracts import DEST
from training.revision_v2.replay import unpack,camera
from training.revision_v2.sensors import images
from training.revision_v2.rgb import read_native
from training.revision_v21.journal import consumed
from training.revision_v22.contracts import Observation22
from training.revision_v22 import journal,reviewer,joint_audit
from training.revision_v22.events import SKILLS,Scope,Invocation,reduce_events
from training.revision_v22.clearance_replay import written
from training.revision_v22.controller import bounded
from .common import *
from . import live as t,port,ledger

CACHE=BASE/'live-replay'
PROOF=REPORT/'live-replay.json'


def events(m,meta,answer):
    history=[]
    for v in meta['visits']:
        j=v['skill']
        history.append(Invocation(SKILLS[j],v['start'],v.get('end',int((m['stage']!=3).sum())),
                    v.get('exit','incomplete'),meta.get('arrived') if j==2 else None))
    return reduce_events(Scope(SKILLS,True),history,m['q'],m['targets'],
                         joint_audit.termination(meta['status']),answer)


def audit(row,model,judge):
    key=row['slot']
    f=t.RECORDS/key
    check(consumed(f,row,digest(t.AUTHORITY)),'Unrecorded launch')
    meta=load(f/'outcome.json')
    cmd=load(f/'command.json')
    m=unpack(f/'motion.npz')
    u=written(f,m)
    issued=int((m['stage']!=3).sum())
    check(meta['bundle']==model.identity and not meta['assistance'] and not meta['engineered_control']
          and meta['ticks']==len(u) and meta['arm']==row['arm'] and meta['source']==cmd['source']=='actor'
          and meta['role']==row['role'] and len(meta['profiling_ns'])==issued,'Wrong model or scope')
    check((meta['status']=='withdrawn' and len(u)==issued+45 and (u[issued:]==u[issued-1]).all())
          or (meta['status']!='withdrawn' and len(u)==issued),'Wrong settlement')
    trace=journal.read(f/'decisions.jsonl',model.identity,meta['head'])
    pos=0
    def consume(name,tick):
        nonlocal pos
        item=trace[pos]
        check((item['kind'],item['tick'])==(name,tick),'Decision, dispatch or receipt out of order')
        pos+=1
        return item['data']
    rgb=unpack(f/'images.npz')['crops']
    ticks=m['frames'].tolist()
    check(ticks==sorted(set(range(0,issued+1,3))|set(meta['boundaries'].values()))
          and len(ticks)==len(rgb),'Changed exposure cadence')
    native=read_native(f,ticks)
    frames=0
    def expose():
        nonlocal frames
        t0,ws,wr=next(native)
        check(np.array_equal(images(ws,wr),rgb[frames]),'Crop mismatch')
        for k,q in meta['boundaries'].items():
            if q==t0:
                for where,image in [('wrist',wr),('workspace',ws)]:
                    check(np.array_equal(image,camera(f/(k+'-'+where+'.png'))),'Altered boundary')
        frames+=1
        return t0,ws,wr
    history=np.vstack([m['initial'][:-1],m['q']])
    previous=np.vstack([m['rest'],u])
    start=0
    recent=-1
    calls=0
    valid=0
    ambiguous=0
    changed=0
    mode='world' if row['arm']=='cold' else row['arm']
    model.start(mode)
    entries=[]
    severe=0
    first=None
    for tick in range(issued+1):
        if frames<len(ticks) and ticks[frames]==tick:recent,ws,wr=expose()
        def observe():
            return Observation22(ws,wr,history[tick:tick+5],previous[tick],tick-start,recent-start)
        if tick in meta['cuts']:
            check(row['arm']=='cold' and recent==tick,'Unauthorized interruption')
            check(consume('cold',tick)==dict(key=observe().key()),'Wrong cut')
            model.interrupt(observe(),previous[tick])
            start=tick
        o=observe()
        d=consume('decision',tick)
        candidate=model.decide(o,None if tick==start else previous[tick])
        check(serial(d)==serial(candidate),'Decision replay differs')
        j=t.selected(d,o)
        if tick==0:
            first=d
            check(d['intent']==cmd['goal'],'Assigned goal substitution')
        if d['fresh']:
            possible={0 if i<7 else i-6 for i,r in enumerate(d['veto']) if r is None}
            if possible:valid+=1
            if len(possible)>1:
                ambiguous+=1
                changed+=int(j is not None and not d.get('resume',False))
        if j is None:
            check(tick==issued and ((d['skill']=='STOP')==(meta['status']=='withdrawn')),'Unrecorded stop')
            break
        if tick==issued and pos<len(trace) and trace[pos]['kind']=='veto':
            check(consume('veto',tick)['reason']=='already_invoked' and meta['status']=='abstain','False veto')
            break
        if not d['resume']:
            entries.append([tick,j,d['goal']])
            severe=0
        p=consume('proposal',tick)
        check(serial(model.decode(digest(serial(d))))==serial(p),'Decoder or context replay differs')
        calls+=1
        applied,guard=bounded(m['q'][tick],np.array(p['raw'],np.float32),severe)
        severe=guard['severe']
        check(guard==p['guard'] and applied.tolist()==p['target'],'Wrong generic bound')
        if guard['veto']:
            check(tick==issued and meta['status'].startswith('abort'),'Unrecorded rejection')
            break
        rec=consume('applied',tick)
        check(tick<issued and m['stage'][tick]==j and np.array_equal(u[tick],applied) and
              rec==dict(target=u[tick].tolist(),q=m['q'][tick+1].tolist()),'Wrong applied command')
    while frames<len(ticks):expose()
    check(next(native,None) is None and pos==len(trace) and
          entries==[[v['start'],v['skill'],v['goal']] for v in meta['visits']],'Lost decision')
    note=t.BLIND/(key+'.json')
    blind=load(note)
    check(blind['seal']==digest(f/'seal.json') and
          all(blind[name]==v for name,v in t.b.read_rgb(f,meta['status'],judge).items()),'Reviewer mismatch')
    evt=events(m,meta,blind['answer'])
    values=None
    if 'grasp' in first['details']:
        seeds=first['details']['grasp']
        values={arm:np.array([s['scores'][arm] for s in seeds]).mean(0).tolist() for arm in port.ARMS}
    return dict(slot=key,draw=row['draw'],layout=row['layout'],arm=row['arm'],status=meta['status'],
           first=first,choice=cmd['goal'],predictions=values,entries=entries,cuts=meta['cuts'],
           seal=digest(f/'seal.json'),head=meta['head'],blind=digest(note),rgb=blind['answer'],
           calls=calls,active=issued,writes=len(u),frames=frames,fresh=valid,ambiguous=ambiguous,switch=changed,
           reset=dict(cmd['local'],joints=m['q'][0].tolist()),events=evt.pack(),
           release=evt.O.value is True and evt.W.value is True,
           sensor=evt.Y.value is True,hold=len(u)-issued)


def run(full=False):
    cv2.setNumThreads(1)
    rows=t.jobs()
    pattern={r['slot']:r for r in rows}
    if full:check(t.LOCK.exists(),'Missing closure')
    b=ledger.open_book(t.CYCLE2,t.history())
    with port.client() as model,reviewer.clean() as judge:
        for i in range(len(rows)):
            source=BASE/'signed-sources'/t.CYCLE2/f'{i:05d}.json'
            while not source.exists():
                if full:raise ValueError('Missing trial')
                time.sleep(4)
            item=load(source)
            ledger.ingest(b,item)
            k=item['source']['slot']
            note=t.BLIND/(k+'.json')
            while not note.exists():time.sleep(.5)
            path=CACHE/(k+'.json')
            if full or not path.exists():
                row=audit(pattern[k],model,judge)
                if full:check(serial(row)==path.read_bytes(),'Drift')
                else:publish(path,row)
            check(load(path)['seal']==b.sources[k].payload and load(path)['blind']==digest(note),'Changed source')
            print('REPLAY',i+1,len(rows),flush=True)
    while not t.LOCK.exists():time.sleep(4)
    lock=load(t.LOCK)
    frozen=ledger.authorize(t.CYCLE2,t.history())
    ledger.permit(frozen,t.ROLE,'screen',list(pattern))
    check(lock['head']==frozen.head and lock['authority']==digest(t.AUTHORITY),'Unsigned closure')
    notes=[load(CACHE/(r['slot']+'.json')) for r in rows]
    check(all(x['blind']==lock['rows'][x['slot']] for x in notes),'Unsealed review')
    payload=dict(lock=digest(t.LOCK),records=notes)
    if full:check(serial(payload)==PROOF.read_bytes(),'Different analysis')
    else:publish(PROOF,payload)


if __name__=='__main__':run('--full' in sys.argv)
