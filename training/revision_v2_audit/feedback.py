"""Post-closure diagnostics only. No thresholds, models, or choices are fitted here."""
from collections import Counter
import cv2
import numpy as np

from training.revision_v2.contracts import OUT, REPORT, load, check, digest, serial
from training.revision_v2.visual_judge import restore, pair, masks, BASE
from training.revision_v2.sensors import tip_pose, wrist_camera, workspace_camera
from training.revision_v2.feedback import feedback
from training.revision_v2.probes import observed
from training.revision_v2.dataset import sensor_observation
from training.revision_v2.replay import camera, unpack
from training.revision_v2.support_audit import estimate
from training.revision_v2.acquisition import ordering
from training.revision_v2.qualify import summarize
from training.revision_v2.handoff import arrival
from .provenance import DEST


def depth(rgb,q):
    d=estimate(rgb,q)
    d['decision']=arrival(rgb,q)
    if "inferred_mm" not in d:
        return d
    im=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(12,60,85),(20,255,255))
    contours,_=cv2.findContours(im,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    c=max(contours,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(c)
    tip,rot,_=tip_pose(q)
    cam=wrist_camera(workspace_camera(1280,960),q)
    def estimate_mm(top,bottom):
        def span(z):
            ends=[cam.on_plane([x+w/2,py],tip[2]+z+height)
                  for py,height in ((top,.006),(bottom,-.006))]
            return (ends[1]-ends[0])@rot[:,0]
        return float(10*(.09-span(0))/(span(.01)-span(0)))
    check(abs(estimate_mm(y,y+h-1)-d["inferred_mm"])<1e-7,"Depth formula")
    v=[estimate_mm(y+i,y+h-1+j) for i in (-1,0,1) for j in (-1,0,1)]
    d.update(box=[x,y,w,h],area=cv2.contourArea(c),tip_mm=float(tip[2]*1000),
        gap_mm=float(1000*q[7:].sum()),spans=[min(v),max(v)],
        edge_width=[int(np.count_nonzero(im[p,x:x+w])) for p in (y,y+h-1)],
        fit_angle_deg=float(cv2.minAreaRect(c)[2]))
    return d


def visual(judge,f):
    near,top=pair(f)
    pred,score=judge.predict(near,top)
    pos=judge.positive.reshape(-1,2,13824)
    tab=masks(near,top).reshape(1,2,13824)
    dist=1.-np.minimum(tab,pos).sum(-1)/np.maximum(tab,pos).sum(-1).clip(1.)
    k=int(dist.max(-1).argmin())
    check(score is not None and score==dist[k].max(),"View replay")
    return dict(visual=pred,distance=score,closest=k,views=dist[k].tolist(),
                best_independent=dist.min(0).tolist(),area=tab.sum(2)[0].tolist())


def record(r,judge,blind):
    slot=r['slot']
    f=OUT/'slots'/slot
    seal=load(f/'seal.json')
    for p in ('motion.npz','outcome.json','settled-comparison.png','settled-workspace.png','arrival-wrist.png'):
        if p in seal or p in ('motion.npz','outcome.json'):
            check(digest(f/p)==seal[p],'Changed '+p)
    info=load(f/'outcome.json')
    m=unpack(f/'motion.npz')
    b=info['boundaries']
    role=r['role']
    if role=="actor_valid":
        role+=('-05' if r['draw']<4 else '-06')
    x={k:r[k] for k in ['slot','goal','layout','draw']}
    x.update(role=role,status=info['status'],mode=r.get('mode','free'),gap=r.get('gap'),
             blind=blind.get(slot),visual='u',seal=digest(f/'seal.json'))
    if 'arrival' in b and role in ('judge_transfer','A_fit','A_valid','B_old_fit','B_old_valid','select'):
        z=depth(camera(f/'arrival-wrist.png'),m['q'][b['arrival']])
        x['hand']=z
    if info['status']=='withdrawn':
        x.update(visual(judge,f))
    if role not in ('judge_fit','judge_valid','demo_fit'):
        ev=feedback(m,info,x['visual']).pack()
        revised=observed(m,info,x['visual'])
        x.update(original=ev['task'] if info['status']=='withdrawn' else False,
                 later=revised['task'],targets=sensor_observation(m,info,x['visual']).tolist(),
                 arrival=ev['arrival'],opening=ev['opening'])
        if info['status']=='withdrawn' and ev['opening']:
            p=np.flatnonzero(m['stage']==2)
            i=p[np.flatnonzero(m['targets'][p,7:].sum(1)>=.045)[0]]
            gaps=m['q'][:,7:].sum(1)*1000
            j=i+1+int(np.flatnonzero(gaps[i+1:]>=45)[0])
            x.update(held=bool(min(gaps[j:])>=45),end_gap=float(gaps[-1]),
                     first_open=int(j),withdraw_gap=float(gaps[b['withdrawal']]),
                     min_gap_after=float(min(gaps[j:])),tip_mm=float(tip_pose(m['q'][-1])[0][2]*1000))
    return x


def screens(rows):
    ix={r['slot']:r for r in rows}
    out={}
    for name in ('actor_valid-0-4','actor_valid-4-8','actor_qualify-0-6'):
        doc=load(REPORT/(name+'.json'))
        for r in doc['rows']:
            a=ix[r['slot']]
            check(r['task']==a['original'] and r['visual']==a['visual'],"Original screen mismatch")
        variants={}
        for label in ('original','later','sustained'):
            v=[]
            for r in doc['rows']:
                a=ix[r['slot']]
                credit=a['later'] if label!='original' else a['original']
                if label=='sustained' and credit and not a['held']:
                    credit=False
                v.append(dict(r,task=credit))
            met=summarize(v)
            variants[label]=dict(metrics=met,validation_rank=ordering(met) if 'valid' in name else None)
        out[name]=variants
    return out


def external(r):
    # This function is called only after all sensor records and counterfactual screens are written.
    from training.revision_v2.evaluate import envelope
    from training.fixture_seat_evaluation.terminal import score_terminal, LATERAL_TOL_M
    if r["status"]!="withdrawn":
        return None
    p=OUT/"audit_only"/(r["slot"]+".json")
    h=load(p)
    check(r['seal']==h["seal"],"Physical receipt")
    q=np.array(h["q"],np.float32)
    env=envelope(h["boxes"])
    grade=score_terminal(h['state'],env,tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=float(q[7:].sum()))
    lo,hi=map(np.asarray,grade.pop('footprint_xy_bounds_m'))
    grade.pop('root_link_state_w')
    grade['excess_xy_mm']=(np.maximum(0,np.maximum(env.lower_xy_m-lo,hi-env.upper_xy_m)-LATERAL_TOL_M)*1000).tolist()
    grade['object_only']=all(v for k,v in grade['checks'].items() if k!='gripper_clear')
    return grade


def main():
    cv2.setNumThreads(1)
    judge=restore()
    blind={}
    for role in ('judge_fit','judge_valid'):
        calls=load(BASE/role/'blind.json')['calls']
        for r,l in zip(load(BASE/role/'order.json'),calls,strict=True):
            blind[r['id']]=l
    transfer=load(REPORT/'judge-transfer.json')['rows']
    blind.update({r['slot']:r['blind'] for r in transfer})
    records=[]
    for ledger in ('judge_transfer','acquisition','archive','k0_choice'):
        src=REPORT/"ledgers"
        enrolled=load(src/(ledger+'-schedule.json'))['rows']
        closed={x['slot'] for x in load(src/(ledger+'.json'))['episodes']}
        for r in enrolled:
            if r['role']=='parity' or r['slot'] not in closed:
                continue
            records.append(record(r,judge,blind))
        print(ledger,len(records),flush=True)
    ix={r['slot']:r for r in records}
    check(len(ix)==len(records),"Duplicate")
    for r in transfer:
        a=ix[r['slot']]
        check(a['distance']==r['distance'] and a['visual']==r['automated'],"Transfer replay")
    results=screens(records)
    (DEST/'sensor.json').write_bytes(serial(dict(rows=records,screens=results)))
    audit={r['slot']:external(r) for r in records}
    (DEST/'scoring-only.json').write_bytes(serial(audit))
    print(Counter(x['role'] for x in records))


if __name__=="__main__":
    main()

