"""Post-hoc motor audit of paired starts. Observed histories only, no policy fitting or selection."""
from collections import Counter
import sys
import numpy as np
import torch
from . import completion_live as t
from .contracts import HERE,verify,load,check,publish,digest,hashes

FILE=t.REPORT/'release-diagnosis.json'


def measured(folder,row):
    m=t.unpack(folder/'motion.npz')
    log=np.fromfile(folder/'motor.bin',t.executor.LOG)
    check(len(log)==row['calls'] and (log['ns']>0).all(),'Missing timing')
    record=dict(slot=row['slot'],paired=row['pair'],condition=row['policy'],group=row['group'],
        layout=row['layout'],goal=row['goal'],opened=row['opened'],seat=row['win'],
        status=row['status'],phase='upstream' if not row['entry'] else 'placed')
    per_stage={i:log['ns'][log['stage']==i].astype(np.float64)/1e6 for i in range(3)}
    if not row['request']:return record,per_stage
    at=row['events']['D']['tick']
    start=row['events']['place_entry']
    opened=row['events']['O']['tick'] if row['opened'] else None
    check(0<start<=at and m['stage'][at]==2,'Unknown first opening')
    gate=load(folder/'admission.json')
    xy=t.robot(m['q'][at])[0]
    frame=t.predicted_frame(load(t.roll.CONTEXT)['context']['model'],
         gate['measurement']['parameters'][:6],np.array(t.DEST,np.float32))
    error=(xy-frame)*np.array([1000,1000,1000,180/np.pi,180/np.pi,180/np.pi])
    tip=t.robot(m['q'][max(at-1,0)])[0]
    motion=(xy-tip)*np.array([1000,1000,1000,180/np.pi,180/np.pi,180/np.pi])
    record.update(first_request_in_place=at-start,response_ticks=opened-at if opened else None,
          partial=row['motion']['partial'],widening=row['motion']['consequential'],
          frame_error=error.tolist(),horizontal_mm=float(np.linalg.norm(error[:2])),
          movement=motion.tolist(),measured_gap_mm=float(m['q'][at,7:].sum()*1000),
          previous_gap_target_mm=float(m['targets'][at-1,7:].sum()*1000),
          finish_height_mm=row['before_mm'],settled_height_mm=row['settled_mm'])
    return record,per_stage


def evidence():
    proof=load(t.RESULT)
    check(proof['blind']==digest(t.BLIND) and proof['summary']==t.summary(proof['records'])
          and proof['authority']==digest(t.AUTH),'Unlocked assessment')
    book=t.ledger.authorize(t.CYCLE,t.previous(),use='screen')
    seen=[]
    timing={k:{i:[] for i in range(3)} for k in t.ARMS}
    for r in proof['records']:
        f=t.STORE/r['slot']
        check(digest(f/'seal.json')==r['seal']==book.sources[f.name].payload,'Different episode')
        verify(f,load(f/'seal.json'))
        row,values=measured(f,r)
        seen.append(row)
        for stage,x in values.items():timing[r['policy']][stage].extend(x.tolist())
    def quantile(x):
        return dict(n=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(max(x)))
    runtime={arm:{str(k):quantile(v) for k,v in ticks.items()} for arm,ticks in timing.items()}
    cells={}
    for row in seen:cells.setdefault(row['paired'],{})[row['condition']]=row
    summary={}
    for arm in t.ARMS[1:]:
        stats=Counter()
        for pair in cells.values():
            a,b=pair['original'],pair[arm]
            key='retained' if a['seat'] and b['seat'] else 'lost' if a['seat'] else 'gained' if b['seat'] else 'neither'
            stats[key]+=1
            if key=='lost':stats['lost_'+b['phase']]+=1
        summary[arm]=dict(stats)
    return dict(inputs=hashes([t.RESULT,t.BLIND,HERE/'completion_diagnosis.py']),
        runtime_ms=runtime,paired=summary,records=seen,post_hoc=True,external=False,
        selection=False,training=False,physical_ground_truth=False)


if __name__=='__main__':
    data=evidence()
    if sys.argv[1:]==['write']:publish(FILE,data)
    else:check(sys.argv[1:]==['verify'] and data==load(FILE),'Different audit')
    print(data['runtime_ms'],data['paired'])
