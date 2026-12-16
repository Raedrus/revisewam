"""Counterfactual command replay for diagnosis only. No policy, teacher, labels or terminal scores."""
import os
import shutil
import subprocess
import sys
import time
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease,png,npz
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import Q_MIN,Q_MAX,tip_pose,pickup_frame
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from sim.revisewam_v22.readback import apply
from .contracts import ROOT,HERE,OUT,REPORT,DESIGN,check,load,digest,publish,verify,hashes,serial

SRC=OUT/'teacher-support'/'slots'
RESULT=REPORT/'teacher-support-result.json'
BOOK=REPORT/'teacher-support-assignments.json'
PLAN=ROOT/'plans/revision-v22-lip-diagnostic.json'
AUTH=REPORT/'lip-check-authority.json'
SCHEDULE=REPORT/'lip-check-assignments.json'
BASE=OUT/'diagnosis-only'/'lip'
VERDICT=REPORT/'lip-check-result.json'
ORDER=(('IO','original'),('IO','removed'),('OI','removed'),('OI','original'))


def prefix(folder):
    m=unpack(folder/'motion.npz')
    ix=np.flatnonzero(m['stage']==2)
    check(len(ix) and np.array_equal(m['targets'],np.fromfile(folder/'readback.bin',np.float32).reshape(-1,9)),
          'No teacher descent')
    raised=np.flatnonzero(m['targets'][ix,7:].sum(1,dtype=np.float64)>=.045)
    stop=int(ix[raised[0]]) if len(raised) else int(ix[-1])+1
    b=load(folder/'outcome.json')['boundaries']
    check(stop>b['arrival']==int(ix[0]) and b['lift']<b['arrival'],'No closed-jaw interval')
    return m['targets'][:stop],b['lift'],b['arrival'],m['frames'][m['frames']<=stop]


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and not AUTH.exists() and not BASE.exists() and
          not any(cfg[k] for k in ('training','confirmation','promotion','score')),'No live authority')
    result=load(RESULT)
    check(result['role']=='demo_fit' and result['physical_grade'] is False and
          result['assigned']==40 and not result['policy_eval'],'Only existing training prefixes')
    records=[]
    absent=[]
    for r,v in zip(load(BOOK)['rows'],result['rows'],strict=True):
        f=SRC/r['slot']
        check(v['slot']==f.name and r['role']=='demo_fit' and v['seal']==digest(f/'seal.json'),'Wrong source')
        verify(f,load(f/'seal.json'))
        if not v['demonstrated']:
            absent.append(f.name)
            continue
        u,lift,arrival,_=prefix(f)
        for assembly in ('original','removed'):
            slot=digest(serial([f.name,assembly]))
            records.append(dict(r,source=f.name,seal=v['seal'],slot=slot,role=cfg['role'],assembly=assembly,
                              ticks=len(u),commands=digest(u.tobytes()),lift=lift,arrival=arrival))
    check(len(records)==64 and len(absent)==8,'Unexpected command population')
    publish(SCHEDULE,dict(rows=records,no_prefix=absent))
    files=[PLAN,BOOK,DESIGN,RESULT,HERE/'lip_audit.py',SCHEDULE,REPORT/'descent-evidence.json']
    for pkg,names in {'sim':'revisewam_v22/diagnostic_rack revisewam_v22/readback revisewam_v2/preparation revisewam_v2/scene rack_scene scene cameras',
                      'training/revision_v2':'sensors collect replay'}.items():
        files.extend(ROOT/pkg/(k+'.py') for k in names.split())
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),order=ORDER,training=False,
                      score=False,promotion=False,confirmation=False))


def rows():
    meta=load(AUTH)
    verify(ROOT,meta['sources'])
    check(not any(meta[k] for k in ('training','score','promotion','confirmation')),'Diagnostic only')
    return load(SCHEDULE)['rows']


def within(q,u):
    return bool(np.isfinite(u).all() and np.max(abs(q[:7]-u[:7]))<=.090001 and
                (u[:7]>=Q_MIN-1.e-6).all() and (u[:7]<=Q_MAX+1.e-6).all() and
                u[8]==u[7] and 0<=u[7]<=.040001)


def trial(env,r):
    f=BASE/r['slot']
    source=SRC/r['source']
    check(digest(source/'seal.json')==r['seal'],'Changed training trace')
    verify(source,load(source/'seal.json'))
    targets,lift,arrival,refresh=prefix(source)
    check(r['commands']==digest(targets.tobytes()),'Different target sequence')
    claim(f,r,digest(AUTH))
    q=[env.prepare(r)[-1]]
    written=[]
    exposures=set(refresh.tolist())|{0,lift,arrival}
    def record(kind,item):
        if kind=='response':written.append(item['readback'])
    status='complete'
    for k,u in enumerate(targets):
        if k in exposures:
            images,observed=env.capture()
            check(np.array_equal(observed,q[-1]),'Noncausal sensor')
            if k in (0,lift,arrival):
                for view in ('workspace','wrist'):
                    png(f/(str(k)+'-'+view+'.png'),images[view])
        if not within(q[-1],u):
            status='command_limit'
            break
        q.append(apply(env,u,record))
    u=np.asarray(written,np.float32).reshape(-1,9)
    check(np.array_equal(u,targets[:len(u)]),'Substituted actuator command')
    npz(f/'path.npz',q=np.stack(q),targets=u)
    publish(f/'result.json',dict(status=status,writes=len(u),source=r['source'],observations=len(q)))
    publish(f/'seal.json',{p.name:digest(p) for p in f.iterdir()})
    return status


def run(layout,assembly):
    check((layout,assembly) in ORDER,'Unknown intervention')
    records=rows()
    for earlier in ORDER[:ORDER.index((layout,assembly))]:
        check(all(consumed(BASE/r['slot'],r,digest(AUTH)) for r in records
                  if (r['layout'],r['assembly'])==earlier),'Prior diagnostics incomplete')
    selected=[]
    for r in records:
        if (r['layout'],r['assembly'])!=(layout,assembly):continue
        if not consumed(BASE/r['slot'],r,digest(AUTH)):selected.append(r)
    if not selected:return
    Path('/proc/self/oom_score_adj').write_text('850')
    cv2.setNumThreads(1)
    with lease(1):
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>20_000_000_000,
              'Resource threshold')
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v22.diagnostic_rack import make
        env=make(layout,assembly)
        for i,r in enumerate(selected):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Resource floor')
            result=trial(env,r)
            print('REPLAY',layout,assembly,i+1,len(selected),result,flush=True)


def pose(q):
    p,R,_=tip_pose(q)
    return dict(xyz=(1000*p).tolist(),gap=float(q[7:].sum(dtype=np.float64)*1000),
                pitch=float(-np.degrees(np.arcsin(np.clip(R[2,0],-1,1)))))


def measure(r):
    f=BASE/r['slot']
    check(consumed(f,r,digest(AUTH)),'Missing active control')
    data=unpack(f/'path.npz')
    q=data['q']
    tick=r['arrival']
    log=load(f/'result.json')
    out=dict(slot=f.name,status=log['status'],seal=digest(f/'seal.json'),writes=len(q)-1)
    if log['status']!='complete':return out
    check(digest(data['targets'].tobytes())==r['commands'] and len(q)==r['ticks']+1,
          'Actuator sequence mismatch')
    point,axis=pickup_frame(camera(f/'0-workspace.png'),camera(f/'0-wrist.png'),q[0])
    low=min(float(1000*tip_pose(j)[0][2]) for j in q[tick+1:])
    return dict(out,lift=pose(q[r['lift']]),arrival=pose(q[tick]),low=low,
                reset=(1000*point[:2]).tolist(),axis=axis.tolist())


def pair(r,original,removed):
    out=dict(source=r['source'],layout=r['layout'],goal=r['goal'],group=r['group'],
             original=original,removed=removed,matched=False)
    a,b=original,removed
    if 'low' not in a or 'low' not in b:return out
    u=unpack(SRC/r['source']/'motion.npz')
    reference=min(float(1000*tip_pose(q)[0][2]) for q in u['q'][r['arrival']+1:r['ticks']+1])
    arrival=float(np.linalg.norm(np.subtract(a['arrival']['xyz'],b['arrival']['xyz'])))
    jaws=abs(a['arrival']['gap']-b['arrival']['gap'])
    xy=float(np.linalg.norm(np.subtract(a['reset'],b['reset'])))
    angle=float(np.degrees(np.arccos(np.clip(np.dot(a['axis'],b['axis']),-1.,1.))))
    matched=(all(18<=x[t]['gap']<=30 for x in (a,b) for t in ('lift','arrival')) and
             arrival<=.5 and jaws<=.5 and xy<=2 and angle<=2 and abs(a['low']-reference)<=1)
    return dict(out,reference=reference,matched=bool(matched),start_xy=xy,start_angle=angle,
                gap=jaws,arrival_error=arrival,delta=a['low']-b['low'])


def analyze():
    grouped={}
    for r in rows():
        grouped.setdefault(r['source'],{})[r['assembly']]=measure(r)
    cases=[pair(r,**grouped[r['source']]) for r in rows() if r['assembly']=='original']
    summaries={}
    for rack in ('IO','OI'):
        for goal in ([12,13],[12,17],[22,13],[32,17]):
            a=[r for r in cases if r['layout']==rack and r['goal']==goal]
            check(len(a)==len({r['group'] for r in a})==4,'Missing source parents')
            ok=[r for r in a if r['matched']]
            summaries[rack+' '+str(goal)]=dict(n=len(a),matched=len(ok),above_2=sum(r['delta']>2 for r in ok),
                delta=[round(r['delta'],4) for r in ok])
    outer=[v for k,v in summaries.items() if '22,' in k or '32,' in k]
    passed=all(v['matched']==4 and v['above_2']>=3 for v in outer)
    publish(VERDICT,dict(authority=digest(AUTH),scope='Diagnostic replay only, no task performance.',
                       training=False,score=False,qualification=False,observed_outer_effect=passed,
                       unavailable=len(load(SCHEDULE)['no_prefix']),replays=64,cases=cases,stats=summaries))
    print(summaries,'outer effect',passed)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['analyze']:analyze()
    else:
        try:run(sys.argv[1],sys.argv[2])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
