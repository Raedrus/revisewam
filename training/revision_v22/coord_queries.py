"""Sensor-only supervision on real learner prefixes. No outcome or intervention input."""
from collections import Counter
import sys
import time
import numpy as np
from training.revision_v2.sensors import finger_gap_m,tip_pose
from training.revision_v2.replay import unpack
from training.revision_v21.events import OpeningMemory,GAP
from . import coord_practice as study,release_queries,clearance_teacher as teacher
from .demo_support import check_command
from .contracts import ROOT,HERE,DESIGN,check,digest,load,hashes,verify,publish

PLAN=ROOT/'plans/revision-v22-coordination-queries.json'
AUTH=study.REPORT/'queries-authority.json'
RESULT=study.REPORT/'query-coverage.json'
APPROACH,REQUEST,WAIT,RETRACT,FINISH,LOST,RISE,UNANSWERED=range(8)


def targets(q,u,optical):
    """One-step teacher. The last command and last measured reply cannot affect their own labels."""
    n=len(u)
    check(n>0 and q.shape==(n+1,9) and u.shape==(n,9) and np.isfinite(q).all()
          and np.isfinite(u).all(),'Incomplete practice')
    # These labels are computed on the factual history, not hypothetical previous commands.
    out=release_queries.queries(q,u,optical,'yaw')
    instructor=study.s.Instructor(optical)
    memory=OpeningMemory()
    anchor=None
    sent=None
    rising=False
    for t in range(n):
        if t:
            request=memory.step(*(x[7:].sum(dtype=np.float64) for x in (q[t-1],u[t-1],q[t])))
            if request and sent is None:sent=t-1
        if anchor is None:
            if instructor.step(q[t])<.0225:
                check(sent is None,'Out-of-protocol release before sensory eligibility')
                if out['events'][t,0]==2:break
                check(out['phase'][t]==APPROACH and out['events'][t,0]==0,'Invalid approach')
                continue
            anchor,R,_=tip_pose(q[t])
            # Remove the reference suffix. Only issue labels until the first terminal event.
            for name,fill in [('chunk',0.),('events',-100),('mask',False),('phase',-1)]:
                out[name][t:]=fill
        point=tip_pose(q[t])[0]
        gap=finger_gap_m(q[t])
        dz=point[2]-anchor[2]
        abort=None
        if not memory.opened_once:
            if sent is None and not .016<=gap<.035:abort=LOST
            elif dz>=.002:abort=RISE
            elif sent is not None and t-sent>12:abort=UNANSWERED
        if abort is not None:
            out['events'][t,0]=2
            out['phase'][t]=abort
            break
        rising|=bool(dz>.002)
        clear=memory.opened_once and (rising or t-sent>=22)
        desired=anchor.copy()
        event=0
        phase=REQUEST if sent is None else WAIT
        if clear:
            desired[2]=min(.115,point[2]+.006)
            event=int(point[2]>=.108 and gap>=GAP)
            if event:desired=point.copy()
            phase=FINISH if event else RETRACT
        target=teacher.step_toward(q[t],desired,R,.04)
        check_command(q[t],target)
        out['events'][t,0]=event
        out['chunk'][t,0,:7]=target[:7]-q[t,:7]
        out['chunk'][t,0,7]=target[7]
        out['mask'][t,0]=True
        out['phase'][t]=phase
        if event:break
    check(not out['mask'][:,1:].any() and (out['events'][:,1:]==-100).all()
          and np.array_equal(out['mask'],np.isin(out['events'],[0,1])),'A correction is one row')
    check((out['opened'][out['phase']==FINISH]==1).all(),'Unconfirmed finish')
    return out


def source():
    book=study.ledger.authorize(study.CYCLE,study.space.previous())
    rows=study.jobs()
    proof=load(study.RESULT)
    records={x['slot']:x for x in proof['records']}
    check(proof['head']==book.head and proof['authority']==digest(study.AUTH)
          and proof['summary']==study.summary(proof['records']) and proof['summary']['eligible']
          and set(records)==set(book.slots)=={r['slot'] for r in rows}
          and proof['assisted'] and not proof['external'],'No authorized correction source')
    return rows,records,book


def register():
    cfg=load(PLAN)
    check(not study.RESULT.exists() and cfg['role']=='actor_rollin_fit' and cfg['design']==digest(DESIGN)
          and not any(cfg[k] for k in ('live','training','promotion','external','confirmation')),
          'Invalid or late protocol')
    study.jobs()
    files=[PLAN,DESIGN,study.AUTH,study.PLAN,study.SCHEDULE,HERE/'coord_queries.py',
           HERE/'coord_practice.py',HERE/'tests/test_coord_queries.py',HERE/'release_queries.py',
           HERE/'clearance_teacher.py',HERE/'demo_support.py',HERE/'settling_practice.py',
           ROOT/'training/revision_v21/events.py',ROOT/'training/revision_v2/sensors.py']
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),training=False,external=False))


def sample(row,record,book):
    k=row['slot']
    f=study.STORE/k
    check(book.slots[k].role==row['role']=='actor_rollin_fit' and book.slots[k].parent==record['group']
          and record['seal']==book.sources[k].payload==digest(f/'seal.json'),'Wrong sensor history')
    seal=load(f/'seal.json')
    verify(f,{'motion.npz':seal['motion.npz']})
    m=unpack(f/'motion.npz')
    ids=np.flatnonzero(m['stage']==2)
    check(len(ids)==record['place'] and (np.diff(ids)==1).all(),'Different learner invocation')
    if not len(ids):return None
    verify(f,{'admission.json':seal['admission.json']})
    a=load(f/'admission.json')
    check(a['decision']['admit'] is True and a['tick']==ids[0],'Missing release observation')
    return targets(m['q'][ids[0]:ids[-1]+2],m['targets'][ids],a['measurement']['parameters'])


def identity(target):
    if target is None:return None
    return {k:digest(np.ascontiguousarray(v).tobytes()) for k,v in target.items()}


def summarize(records):
    check(len(records)==len({v['slot'] for v in records})==64,'Missing assignment')
    prompt={v['pair'] for v in records if v['prompt_open']}
    negative=[v for v in records if v['rise_abort'] and v['pair'] in prompt]
    positive=[v for v in records if v['positive']]
    def groups(rows):
        return dict(n=len(rows),parents=len({v['group'] for v in rows}),
                    layouts=dict(Counter(v['layout'] for v in rows)))
    a,b=groups(negative),groups(positive)
    return dict(assigned=len(records),absent=sum(v['labels'] is None for v in records),
           paired_negative=a,withdrawal=b,finish=sum(v['finish'] for v in records),
           events={str(e):sum(v['events'].get(str(e),0) for v in records) for e in range(3)},
           phases={str(e):sum(v['phase'].get(str(e),0) for v in records) for e in range(8)},
           eligible=bool(a['n']>=6 and a['parents']>=3 and len(a['layouts'])==2 and b['n']>=12 and
                         b['parents']==4 and len(b['layouts'])==2))


def evaluate():
    verify(ROOT,load(AUTH)['sources'])
    rows,records,book=source()
    outputs=[]
    for row in rows:
        r=records[row['slot']]
        y=sample(row,r,book)
        phases=Counter(str(i) for i in y['phase'] if i>=0) if y is not None else Counter()
        events=Counter(str(i) for i in y['events'][:,0] if i>=0) if y is not None else Counter()
        check(events['2']<=1 and events['1']<=1 and events['2']+events['1']<=1,'Repeated terminal')
        outputs.append(dict(slot=row['slot'],group=r['group'],pair=r['pair'],layout=r['rack'],
                 labels=identity(y),phase=dict(phases),events=dict(events),
                 prompt_open=r['condition']=='prompt' and r['opened'] is not None,
                 positive=bool(phases[str(RETRACT)] and phases[str(REQUEST)] and r['opened'] is not None),
                 rise_abort=bool(phases[str(RISE)] and r['condition']=='delayed' and r['upward'] is not None),
                 finish=bool(events['1'])))
    return dict(records=outputs,summary=summarize(outputs),authority=digest(AUTH),head=book.head,
                practice=digest(study.RESULT),live=False,training=False,external=False,promotion=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='audit':
        data=evaluate()
        publish(RESULT,data)
        print(data['summary'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Supervision drift')
    else:raise ValueError('Invalid stage')


if __name__=='__main__':main()
