"""Descriptive common-window comparison. No new threshold or motor decision."""
import sys
import numpy as np
from . import completion_response as study
from .contracts import load,verify,check,digest,publish,hashes,HERE

RESULT=study.REPORT/'common-window.json'


def audit():
    book=study.signed_screen()
    source=load(study.RESULT)
    check(book.head==source['head'] and study.summary(source['records'])==source['summary'],
          'Detached response study')
    records=[]
    for row in source['records']:
        if row['condition']!='delay':continue
        path=study.STORE/row['slot']
        check(digest(path/'seal.json')==book.sources[path.name].payload==row['seal'],'Wrong source')
        verify(path,load(path/'seal.json'))
        m=study.unpack(path/'motion.npz')
        proposed=np.fromfile(path/'learner.bin','<f4').reshape(-1,study.executor.FLOATS)
        t=row['trigger']
        step=t-int(np.flatnonzero(m['stage']==2)[0])
        n=study.DELAY
        check(step>=0 and row['assisted']==n and np.all(m['stage'][t:t+n]==2) and
              np.all(m['targets'][t:t+n,7:]==np.float32(.002)),'Incomplete delay')
        commands=proposed[step:step+n,7]
        xyz=np.stack([study.tip_pose(q)[0] for q in m['q'][t:t+n+1]])*1000.
        delta=xyz-xyz[0]
        check(len(delta)==n+1 and len(commands)==n,'Wrong time interval')
        records.append(dict(slot=path.name,policy=row['policy'],response=row['response'],
              rise=float(delta[:,2].max()),net=delta[-1].tolist(),max_abs=np.max(abs(delta),0).tolist(),
              request_ticks=int((commands>=.0225).sum()),time_to_open=row['opened']-t))
    check(len(records)==24,'Different denominator')
    stats={}
    for arm in study.POLICIES:
        rows=[r for r in records if r['policy']==arm]
        stats[arm]={k:np.quantile([v[k] for v in rows],[0,.5,1],axis=0).tolist()
                    for k in ('rise','net','max_abs','request_ticks','time_to_open')}
    return dict(sources=hashes([HERE/'response_window.py',study.RESULT,study.PROTOCOL]),post_hoc=True,
                ticks=study.DELAY,records=records,summary=stats,training=False,task_credit=False)


if __name__=='__main__':
    proof=audit()
    if sys.argv[1:]==['write']:publish(RESULT,proof)
    else:check(sys.argv[1:]==['verify'] and load(RESULT)==proof,'Changed table')
