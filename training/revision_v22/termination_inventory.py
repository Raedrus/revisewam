"""Reconstruct event-label coverage from approved practice sources. No fit or control path."""
from collections import Counter
import time
import sys
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v2.control_data import steps
from training.revision_v2.sensors import tip_pose
from training.revision_v21.corrections import causal_bits
from training.revision_v21.events import OpeningMemory
from . import release_data,release_fit,release_refit,signed_demo as demos
from . import settling_practice as settling,learner_coverage as coverage,release_ledger as ledger
from .contracts import HERE,ROOT,DESIGN,check,digest,load,publish,verify,hashes

PLAN=ROOT/'plans/revision-v22-termination-inventory.json'
AUTH=coverage.REPORT/'termination-authority.json'
RESULT=coverage.REPORT/'termination-inventory.json'


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and cfg['roles']==['demo_fit','actor_rollin_fit'] and
          not any(cfg[k] for k in ('live','training','promotion','external','confirmation')),
          'Wrong archive permission')
    files=[PLAN,DESIGN,HERE/'termination_inventory.py',HERE/'release_data.py',HERE/'release_fit.py',
          HERE/'release_refit.py',HERE/'tests/test_termination_inventory.py',release_fit.LOCK,release_fit.FROZEN,
          release_refit.AUTH,release_refit.FROZEN,ROOT/'training/revision_v2/control_data.py',
          ROOT/'training/revision_v21/corrections.py',ROOT/'training/revision_v21/events.py']
    for m,path in ((demos,demos.RESULT),(settling,settling.REPLAY),(coverage,coverage.RESULT)):
        files.extend([m.AUTH,m.SCHEDULE,path,ledger.signed(m.CYCLE),ledger.locked(m.CYCLE)])
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),training=False,external=False))


def classify(q,u,demo):
    check(len(q)==len(u)+1 and len(u)>0,'Missing response')
    flags=causal_bits(q,u)
    memory=OpeningMemory()
    request=False
    for a,b,c in zip(q[:-1],u,q[1:],strict=True):
        request|=memory.step(*(v[7:].sum(dtype=np.float64) for v in (a,b,c)))
    label=None
    if demo:
        _,events,mask=steps(q,u)
        if not flags.any():events[events==1]=2
        first=events[:,0]
        check(mask[:,0].all() and not first[:-1].any() and first[-1] in (1,2),'Wrong termination targets')
        label='finish' if first[-1]==1 else 'abort'
    post='opened' if memory.opened_once else 'unanswered' if request else 'withheld'
    return dict(label=label,response=post,seen_before_end=bool(flags.any()))


def summarize(rows):
    def counts(sub):
        return dict(n=len(sub),parents=len({r['group'] for r in sub}),
                    status=dict(Counter(r['status'] for r in sub)),
                    supervision=dict(Counter(r['label'] or 'none' for r in sub)),
                    rises=sum(r['rise_mm']>=20 for r in sub))
    return dict(assigned=len(rows),absent=sum(r['response'] is None for r in rows),
                **{k:counts([r for r in rows if r['response']==k]) for k in ('opened','unanswered','withheld')})


def cohort(m,path,history,n):
    demo=m is demos
    role='demo_fit' if demo else 'actor_rollin_fit'
    book=ledger.authorize(m.CYCLE,history)
    result=load(path)
    check(result['head']==book.head and len(book.slots)==len(result['records'])==n and
          {r['slot'] for r in result['records']}==set(book.slots),'Wrong training examples')
    rows=[]
    for r in result['records']:
        k=r['slot']
        f=m.STORE/k
        check(book.slots[k].role==role and book.slots[k].parent==r['group'] and
              r['seal']==book.sources[k].payload==digest(f/'seal.json'),'Wrong source')
        verify(f,{'motion.npz':load(f/'seal.json')['motion.npz']})
        trace=unpack(f/'motion.npz')
        ids=np.flatnonzero(trace['stage']==2)
        check(len(ids)==r['count' if demo else 'place'],'Dropped or invented PLACE states')
        row=dict(slot=k,group=r['group'],status=r['status'],n=len(ids),response=None,label=None)
        rows.append(row)
        if not len(ids):continue
        check(np.all(np.diff(ids)==1),'Interrupted invocation')
        q=trace['q'][ids[0]:ids[-1]+2]
        row.update(classify(q,trace['targets'][ids],demo))
        height=[float(tip_pose(a)[0][2]) for a in q]
        row['rise_mm']=1000.*(height[-1]-min(height))
    return dict(records=rows,summary=summarize(rows))


def evaluate():
    verify(ROOT,load(AUTH)['sources'])
    records,_=release_data.sources()
    check(records==load(release_fit.LOCK)['records'] and
          load(release_refit.FROZEN)['summary']['extra_demo']['weights']==settling.old.components()[1],
          'Different optical P1 lineage')
    arms={m.CYCLE:cohort(m,path,prior,n) for m,path,prior,n in
          ((demos,demos.RESULT,(),56),(settling,settling.REPLAY,settling.prior(),56),
           (coverage,coverage.RESULT,coverage.previous(),112))}
    return dict(authority=digest(AUTH),arms=arms,training=False,promotion=False,external=False,confirmation=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='audit':
        data=evaluate()
        publish(RESULT,data)
        print({k:v['summary'] for k,v in data['arms'].items()})
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Event inventory changed')
    else:raise ValueError('Unknown stage')


if __name__=='__main__':main()
