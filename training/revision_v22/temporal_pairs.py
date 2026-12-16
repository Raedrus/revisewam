"""Diagnose a paired motor comparison after the score lock. No model or training API."""
from collections import Counter
import time
import sys
import numpy as np
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from . import entry_audit,shared_prefix as history,temporal_validation as test
from .contracts import HERE,ROOT,DESIGN,digest,verify,hashes,publish,load,check

PLAN=ROOT/'plans/revision-v22-temporal-pairs.json'
AUTH=test.REPORT/'pair-authority.json'
RESULT=test.REPORT/'pair-audit.json'


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and cfg['role']=='actor_valid' and
          not test.BLIND.exists() and not test.RESULT.exists() and
          not any(cfg[k] for k in ('live','promotion','training','confirmation','external')),
          'Assessment already locked or invalid scope')
    sources=[PLAN,DESIGN,HERE/'temporal_pairs.py',test.AUTH,test.SCHEDULE,
             entry_audit.MATCH,history.PLAN,HERE/'shared_prefix.py',HERE/'entry_audit.py']
    publish(AUTH,dict(sources=hashes(sources),assigned=42,time_ns=time.time_ns()))


def describe(r,book):
    f=test.STORE/r['slot']
    check(book.sources[f.name].payload==digest(f/'seal.json')==r['seal'],'Changed source')
    seal=load(f/'seal.json')
    verify(f,{k:seal[k] for k in ('motion.npz','command.json','readback.bin')})
    m=unpack(f/'motion.npz')
    actual=np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)
    check(np.array_equal(actual,m['targets']),'Different upstream writes')
    local=load(f/'command.json')['local']
    n=history.prefix(m)
    result=dict(reset=dict(local,joints=m['q'][0].tolist()),prefix_count=n,
                prefix=digest(actual[:n].tobytes()),entry=None)
    if r['entry']:
        names=('arrival-workspace.png','arrival-wrist.png')
        verify(f,{k:seal[k] for k in (*names,'admission.json')})
        gate=load(f/'admission.json')
        check(gate['decision']['admit'] is True and gate['tick']==n and n>=4,'Different arrival')
        q=m['q'][n]
        xyz,rot,_=tip_pose(q)
        result['entry']=dict(p=gate['measurement']['parameters'][:6],xyz=(xyz*1000).tolist(),
               rot=rot.tolist(),gap=float(q[7:].sum(dtype=np.float64)*1000),
               joints=digest(m['q'][n-4:n+1].tobytes()),camera=[seal[k] for k in names])
    return result


def reason(r):
    if r['win']:return 'confirmed'
    if not r['entry']:return 'upstream'
    if not r['opened']:return 'opening'
    if not r['clear']:return 'withdrawal'
    if r['answer']=='u':return 'unknown_rgb'
    if r['answer']=='m':return 'clear_rgb_miss'
    return 'other'


def evaluate():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    book=test.ledger.authorize(test.CYCLE,test.previous(),use='screen')
    data=load(test.RESULT)
    check(data['head']==book.head and a['time_ns']<load(test.BLIND)['created']
          and data['blind']==digest(test.BLIND) and data['summary']==test.summary(data['records']),
          'Missing motor verdict')
    pairs={}
    for r in data['records']:pairs.setdefault(r['pair'],{})[r['policy']]=r
    rows=[]
    limits=load(entry_audit.MATCH)['matching']
    for key in sorted(pairs):
        left,right=[pairs[key][k] for k in test.ARMS]
        x,y=[describe(r,book) for r in (left,right)]
        stats=history.compare(x,y)
        # Evaluate the pose inequalities alone as a separate descriptive flag.
        pose_close=bool(x['entry'] and y['entry'] and stats['centre_mm']<=.5 and
            stats['rotation_deg']<=1 and stats['tip_mm']<=.5 and
            stats['tip_rotation_deg']<=.5 and stats['gap_mm']<=.2)
        check(stats['comparable']==(stats['prefix'] and pose_close),'Changed similarity rule')
        effect=int(right['win'])-int(left['win'])
        rows.append(dict(pair=key,slots=[left['slot'],right['slot']],goal=left['goal'],layout=left['layout'],
                reason=[reason(left),reason(right)],effect=effect,mutual=left['entry'] and right['entry'],
                compatible=entry_audit.compatible(x['reset'],y['reset'],limits),pose_close=pose_close,
                **stats))
    def counts(subset):
        return {k:sum(r[k] for r in subset) for k in
                ('compatible','mutual','prefix','pose_close','comparable')}|dict(n=len(subset))
    summary=dict(all_pairs=counts(rows))
    for name,sign,k in [('gains',1,0),('lost',-1,1)]:
        subset=[r for r in rows if r['effect']==sign]
        check(len(subset)==data['summary'][name],'Changed paired totals')
        summary[name]=dict(counts(subset),unconfirmed=dict(Counter(r['reason'][k] for r in subset)))
    return dict(summary=summary,records=rows,verdict=digest(test.RESULT),authority=digest(AUTH),
                external=False,training=False,promotion=False,confirmation=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='check':
        value=evaluate()
        publish(RESULT,value)
        print(value['summary'])
    else:raise ValueError('Invalid stage')


if __name__=='__main__':main()
