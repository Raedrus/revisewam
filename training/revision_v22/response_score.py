"""Score the registered two-axis development perturbations from RGB and robot sensors."""
from collections import Counter, defaultdict
from pathlib import Path
import time
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.actuator import dispatch, event
from training.revision_v2.sensors import tip_pose,TOP_DOWN
from training.revision_v2.replay import camera
from training.revision_v21.executor import LOG, guarded
from training.revision_v21.journal import consumed
from training.revision_v21_repair.contour import estimate
from .contracts import OUT, REPORT, HERE, check,digest,load,publish,publish_once
from .response import jobs,AUTH,BASE,PLAN

LOCK=REPORT/'carry-response-readout.json'
RESULT=REPORT/'carry-response-result.json'
STORE=OUT/'carry-observations'


def angle(direction):
    return -float(np.rad2deg(np.arcsin(np.clip(direction[2],-1,1))))


def measure(wrist,workspace,history):
    tip,R,_=tip_pose(history[-1])
    axes=R@TOP_DOWN
    data=dict(hand=[float(1000*tip[0]),angle(axes[:,0])])
    optical=estimate(wrist,workspace,history)
    if 'parameters' not in optical:
        return dict(data,missing=optical['reason'])
    p=np.array(optical['parameters'])
    centre=1000*tip+axes@p[:3]
    tabaxis=axes@Rotation.from_euler('ZYX',p[3:6],degrees=True).as_matrix()[:,0]
    return dict(data,tab=[float(centre[0]),angle(tabaxis)],y=float(centre[1]),
                relative=p[:6].tolist(),spread=optical['spread'],sensitivity=optical['sensitivity'])


def observation(row,authority):
    f=BASE/row['slot']
    check(consumed(f,row,authority),'Missing record')
    info=load(f/'outcome.json')
    check(info['actor']==load(AUTH)['anchor'] and info['source']=='actor' and
          not info['assistance'] and info['requested_extra']==row['extra'],'Changed action')
    raw=np.fromfile(f/'motor.bin',dtype=LOG)
    result=dict(seal=digest(f/'seal.json'),status=info['status'],extra=info['requested_extra'],
                total=info.get('total_dx_mm'),lift=None,arrival=None)
    with np.load(f/'motion.npz',allow_pickle=False) as m:
        q=m['q']
        target=m['targets']
        stages=m['stage']
        check(len(q)==len(target)+1 and len(raw) in (len(target),len(target)+1) and
              np.array_equal(target,np.asarray(load(f/'readback.json'),np.float32).reshape(-1,9)) and
              np.array_equal(stages,raw['stage'][:len(stages)]) and np.isin(stages,[0,1]).all(),
              'Readback or dispatch discrepancy')
        prior=0
        for t,r in enumerate(raw):
            stage=int(r['stage'])
            if t and raw[t-1]['stage']!=stage:
                prior=0
            u,code,why,prior,override=guarded(q[t],r['raw'],stage,'P1',prior)
            check(not override and not r['override'] and np.array_equal(u,r['target'])
                  and r['reason']==why and (t==len(target))==(code==2 or prior>=5),
                  'Inconsistent actor guard')
            if t<len(target):
                check(np.array_equal(u,target[t]),'Changed proposal')
        result.update(writes=len(target),carry_ticks=int((stages==1).sum()),
                      clamps=int(((raw['reason']&3)>0).sum()))
        for phase in ('lift','arrival'):
            t=info['boundaries'].get(phase)
            if t is None:continue
            check(t>=4 and t in m['frames'] and stages[t-1]==int(phase=='arrival'),'Missing exposure')
            result[phase]=measure(camera(f/(phase+'-wrist.png')),camera(f/(phase+'-workspace.png')),q[t-4:t+1])
        if result['arrival'] and result['lift']:
            l,a=result['lift'],result['arrival']
            if 'relative' in l and 'relative' in a:
                result['slip_mm']=float(np.linalg.norm(np.subtract(l['relative'][:3],a['relative'][:3])))
    return result


def contrasts(records,axis):
    pairs=defaultdict(dict)
    for row,item in records:
        x=row['extra']
        if x[1-axis]==0 and x[axis]!=0:
            pairs[row['match']][int(np.sign(x[axis]))]=(row,item)
    comparison=[]
    for k,sides in pairs.items():
        r,left=sides[-1]
        s,right=sides[1]
        check(r['group']==s['group'] and r['goal']==s['goal'],'Unmatched starts')
        if not all(x['arrival'] and 'tab' in x['arrival'] for x in (left,right)):
            continue
        span=right['extra'][axis]-left['extra'][axis]
        delta={name:(right['arrival'][name][axis]-left['arrival'][name][axis])/span for name in ('hand','tab')}
        comparison.append(dict(match=k,parent=r['group'],family=r['mode'],**delta))
    values=np.array([[a['hand'],a['tab']] for a in comparison]).reshape(-1,2)
    n=len(values)
    parents=len({r['parent'] for r in comparison})
    families=Counter(r['family'] for r in comparison)
    both=len(families)==2 and parents>=6 and n>=8
    hand,tab=np.median(values,axis=0).tolist() if n else (None,None)
    sign=float((values[:,0]>0).mean()) if n else None
    return dict(issued_pairs=len(pairs),measured=n,parents=parents,families=families,median_hand=hand,
                median_tab=tab,sign_agreement=sign,eligible=bool(both and hand>.25 and tab>.25 and sign>=.75),
                pairs=comparison)


def score(rows):
    records=[(r,load(STORE/(r['slot']+'.json'))) for r in rows]
    by_action={}
    for command in load(PLAN)['interventions']:
        cases=[x for r,x in records if r['extra']==command]
        slip=[x['slip_mm'] for x in cases if 'slip_mm' in x]
        by_action[str(command)]=dict(n=len(cases),status=dict(Counter(x['status'] for x in cases)),
            measurable=len(slip),median_slip=float(np.median(slip)) if slip else None,
            clamps=sum(x['clamps'] for x in cases),writes=sum(x['writes'] for x in cases))
    x,pitch=contrasts(records,0),contrasts(records,1)
    doc=dict(lock=digest(LOCK),n=len(rows),by_action=by_action,x=x,pitch=pitch,
             eligible_for_two_axis_fit=x['eligible'] and pitch['eligible'],
             writes=sum(x['writes'] for r,x in records),
             cases={r['slot']:digest(STORE/(r['slot']+'.json')) for r,x in records})
    publish_once(RESULT,doc)
    print({k:v for k,v in doc.items() if k not in ('cases','x','pitch')})
    for group in x,pitch:
        print({k:v for k,v in group.items() if k!='pairs'})


def main(follow):
    cv2.setNumThreads(1)
    rows=jobs()
    authority=digest(AUTH)
    publish_once(LOCK,dict(authority=authority,readout=digest(Path(__file__)),plan=digest(PLAN),
            training_only=True,assessment=False,external=False))
    while True:
        n=0
        for row in rows:
            f=BASE/row['slot']
            p=STORE/(row['slot']+'.json')
            if not (f/'seal.json').exists():continue
            if not p.exists():
                publish(p,observation(row,authority))
            check(load(p)['seal']==digest(f/'seal.json'),'Changed training record')
            n+=1
        if n==len(rows):
            score(rows)
            return
        if not follow:
            print('awaiting',len(rows)-n)
            return
        time.sleep(7)


if __name__=='__main__':
    main(sys.argv[1:]==['follow'])
