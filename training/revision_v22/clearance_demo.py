"""M2 training-only demonstration feasibility. Never imported by a deployed model."""
from collections import Counter
from pathlib import Path
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import cv2
import numpy as np
from . import demo_support,clearance_teacher as teacher
from .demo_support import TeachingTrace,check_command
from training.revision_v2.collect import lease
from training.revision_v2.contracts import PickupV2,TICKS
from training.revision_v2.replay import camera,unpack
from .contracts import PANEL
from training.revision_v21 import opening,executor
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from .contracts import HERE,ROOT,REPORT,OUT,DESIGN,check,digest,load,verify,hashes,serial,publish
from . import joint,entry,calibrate,teaching,instruments,reviewer
from .carry_client import client
from .response import Logged,End
from .fit_identified import WEIGHTS
from .events import Invocation,Scope,SKILLS,reduce_events

PLAN=ROOT/'plans/revision-v22-clearance-demo.json'
DESTINATION=ROOT/'reports/revision-v22-release-20261215'
SCHEDULE=DESTINATION/'clearance-demo-assignments.json'
AUTH=DESTINATION/'clearance-demo-authority.json'
RESULT=DESTINATION/'clearance-demo-result.json'
BASE=OUT/'clearance-demo'


def assign(plan):
    check(plan['role']=='demo_fit' and plan['parents']==4 and plan['trials']==112 and
          plan['goals']==[[g.x,g.z] for g in PANEL] and plan['arms']==list(teacher.ARMS),'Pilot mismatch')
    known=calibrate.previous()
    for config in (calibrate.LEDGER,entry.SCHEDULE,joint.SCHEDULE,demo_support.SCHEDULE):
        known.update(tuple(x['jitter']) for x in load(config)['rows'])
    rng=random.Random(plan['seed'])
    rows=[]
    for i in range(plan['parents']):
        jitter=[round(rng.uniform(-m,m),4) for m in (2,3,4)]
        check(tuple(jitter) not in known,'Prior exposure')
        known.add(tuple(jitter))
        parent=digest(serial(['clearance22',jitter]))
        for layout in ('IO','OI'):
            cells=[(arm,g) for arm in teacher.ARMS for g in plan['goals']]
            rng.shuffle(cells)
            for arm,goal in cells:
                slot=digest(serial([parent,layout,goal,arm]))
                rows.append(dict(slot=slot,group=parent,goal=goal,jitter=jitter,layout=layout,
                         mode='flat2',gap=16,role='demo_fit',teacher=arm))
    check(len({r['slot'] for r in rows})==112,'Duplicate slot')
    return rows


def register():
    plan=load(PLAN)
    check(not BASE.exists() and not AUTH.exists() and plan['design']==digest(DESIGN) and
          not any(plan[k] for k in ('confirmation','promotion','external','fit_weights')),
          'No qualification or model changes')
    check(load(teaching.REPORT_FILE)['outer']==dict(n=60,nonempty=60,opening=0),
          'No training evidence for this question')
    joint.verify_plan()
    files=[PLAN,DESIGN,HERE/'demo_support.py',HERE/'clearance_demo.py',HERE/'clearance_teacher.py',
           HERE/'tests/test_clearance.py',demo_support.SCHEDULE,teaching.REPORT_FILE,joint.AUTH,
           joint.SCHEDULE,entry.AUTH,calibrate.RESULT,WEIGHTS,reviewer.FREEZE,opening.FIT,
           HERE/'events.py',HERE/'joint.py',HERE/'instruments.py',HERE/'reviewer.py',
           ROOT/'training/revision_v2/sensors.py',ROOT/'training/revision_v2/contracts.py',
           ROOT/'sim/revisewam_v2/preparation.py',*instruments.sources()]
    rows=assign(plan)
    publish(SCHEDULE,dict(rows=rows,plan=digest(PLAN)))
    publish(AUTH,dict(sources=hashes([*files,SCHEDULE]),actor=load(entry.AUTH)['actors']['arrival'],
          reviewer=reviewer.verify_reviewer(),role='demo_fit',external=False,promotion=False,
          confirmation=False,registered_ns=time.time_ns()))


def jobs():
    ctx=load(AUTH)
    verify(ROOT,ctx['sources'])
    check(ctx['role']=='demo_fit' and not ctx['external'] and not ctx['promotion'] and
           not ctx['confirmation'] and load(SCHEDULE)['rows']==assign(load(PLAN)),'Wrong authority')
    joint.verify_plan()
    return load(SCHEDULE)['rows']


def demonstrate(tr,optical,arm):
    now=len(tr.targets)
    observation=optical('arrival',tr.views[1],tr.views[0],np.stack(tr.q[-5:]))
    publish(tr.folder/'admission.json',dict(observation,issued=time.time_ns(),tick=now))
    tr.info['arrived']=observation['decision']['admit']
    if tr.info['arrived'] is not True:return 'unadmitted'
    parameters=observation['measurement']['parameters']
    tr.stage=2
    def teach(u):
        if len(tr.targets)-now>=TICKS[2]:raise End('teacher_budget')
        check_command(tr.q[-1],u)
        tr.step(u)
    try:
        result=teacher.execute(tr.sense,teach,parameters,arm)
    except End as stop:
        return str(stop)
    tr.info.update(teacher_release=bool(result['released']),teacher_stall=bool(result['stalled']),
                   min_height_mm=float(1000*result['min_tip_z_m']),deflection_mm=float(1000*result['xy_deflect_m']))
    tr.boundary('withdrawal')
    return 'withdrawn'


def trial(env,r,actor,optical,judge):
    f=BASE/'slots'/r['slot']
    claim(f,r,digest(AUTH))
    tr=TeachingTrace(Logged(env),f,env.prepare(r),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant='both'
    tr.carry=actor
    actor.extra=None
    tr.instrument=optical
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    try:
        status=executor.execute(tr,PickupV2(*r['goal']),actor,'P1')
    except End as stop:
        status=str(stop)
        if status=='training_handoff':status=demonstrate(tr,optical,r['teacher'])
    tr.info.update(source='demonstration_suffix',role=r['role'],place_source=r['teacher'],
                   upstream_only=actor.identity)
    tr.finish(status)
    call=dict(seal=digest(f/'seal.json'),answer='u',visibility=False)
    if status=='withdrawn':
        rgb=np.stack([camera(f/(t+'-'+k+'.png')) for t in ('start','settled')
                      for k in ('comparison','workspace')])
        verdict=judge(rgb)
        check(verdict.instrument==load(AUTH)['reviewer'],'Changed optical instrument')
        call.update(answer=verdict.answer,packet=verdict.pixels,visibility=True)
    publish(BASE/'reviews'/(f.name+'.json'),call)
    return status


def worker(layout):
    cv2.setNumThreads(1)
    check(layout in ('IO','OI'),'Unknown rack')
    rows=jobs()
    todo=[]
    for r in rows:
        if r['layout']!=layout:continue
        f=BASE/'slots'/r['slot']
        if f.exists():check(consumed(f,r,digest(AUTH)) and (BASE/'reviews'/(f.name+'.json')).exists(),
                          'Open lease')
        else:todo.append(r)
    if not todo:return
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),client() as actor,instruments.isolated(motor=load(WEIGHTS),
             calibration=load(calibrate.RESULT)['radius']) as optical,reviewer.clean() as judge:
        check(actor.identity==load(AUTH)['actor'],'Wrong actor')
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>20_000_000_000,
              'Resource floor')
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            result=trial(env,r,actor,optical,judge)
            print('DEMO',layout,i+1,len(todo),result,flush=True)


def reconstruct(f,m,info):
    start=info['boundaries']['arrival']
    stop=info['boundaries']['withdrawal']
    i=start
    def observe():
        return None,None,m['q'][i]
    def write(u):
        nonlocal i
        check(i<stop and np.array_equal(m['targets'][i],u) and m['stage'][i]==2,'Teacher mismatch')
        check_command(m['q'][i],u)
        i+=1
    gate=load(f/'admission.json')
    check(gate['tick']==start and gate['decision']['admit'] is True,'Unapproved entry')
    result=teacher.execute(observe,write,gate['measurement']['parameters'],info['place_source'])
    check(i==stop and result['released']==info['teacher_release'] and
          np.all(m['targets'][stop:]==m['targets'][stop-1]),'Inconsistent demonstration')
    return stop-start


def summarize(rows):
    stats={}
    eligible=[]
    goals=load(PLAN)['goals']
    check(len(rows)==112 and len({r['slot'] for r in rows})==112 and
          len({r['group'] for r in rows})==4,'Unexpected population')
    for arm in teacher.ARMS:
        cells={}
        totals={}
        for layout in ('IO','OI'):
            subset=[r for r in rows if r['teacher']==arm and r['layout']==layout]
            for goal in goals:
                data=[r for r in subset if r['goal']==goal]
                check(len(data)==len({x['group'] for x in data})==4,'Missing parent')
                n=sum(x['positive'] for x in data)
                cells[layout+' '+str(goal)]=dict(assigned=4,demonstrations=sum(x['demonstrated'] for x in data),
                             requested=sum(x.get('release',False) for x in data),
                             clear=sum(x.get('clear',False) for x in data),positive=n,
                             replicated=n>=2,status=dict(Counter(x['status'] for x in data)))
            a=sum(x['demonstrated'] for x in subset)
            w=sum(x.get('clear',False) for x in subset)
            y=sum(x['positive'] for x in subset)
            totals[layout]=dict(assigned=len(subset),admitted=a,clear=w,wins=y,
                                 sufficient=w>0 and 5*w>=4*a and 4*y>=3*w)
        supported=[g for g in goals if g[0]>=22 and all(
            cells[k+' '+str(g)]['replicated'] for k in ('IO','OI'))]
        stats[arm]=dict(cells=cells,totals=totals,replicated_outer=supported)
        if supported and all(t['sufficient'] for t in totals.values()):
            eligible.append((min(t['wins'] for t in totals.values()),arm=='yaw',arm))
    return stats,max(eligible)[-1] if eligible else None


def review():
    cv2.setNumThreads(1)
    rows=[]
    with reviewer.clean() as reader,instruments.isolated(motor=load(WEIGHTS),
             calibration=load(calibrate.RESULT)['radius']) as optical:
        for r in jobs():
            f=BASE/'slots'/r['slot']
            check(consumed(f,r,digest(AUTH)),'Incomplete pilot')
            info=load(f/'outcome.json')
            call=load(BASE/'reviews'/(f.name+'.json'))
            m=unpack(f/'motion.npz')
            check(info['source']=='demonstration_suffix' and info['place_source']==r['teacher']
                  and info['role']=='demo_fit' and call['seal']==digest(f/'seal.json') and
                  np.array_equal(m['targets'],np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)),
                  'Bad demo provenance')
            log=np.fromfile(f/'motor.bin',executor.LOG)
            check(np.isin(log['stage'],[0,1]).all() and not log['override'].any(),'Substitute motor')
            item=dict(slot=f.name,teacher=r['teacher'],group=r['group'],goal=r['goal'],layout=r['layout'],status=info['status'],
                      seal=call['seal'],demonstrated=info['status']=='withdrawn',positive=False)
            if 'arrival' in info['boundaries']:
                t=info['boundaries']['arrival']
                obs=optical('arrival',camera(f/'arrival-wrist.png'),camera(f/'arrival-workspace.png'),
                            m['q'][t-4:t+1])
                gate=load(f/'admission.json')
                check(gate['tick']==t and all(gate[k]==obs[k] for k in ('decision','measurement'))
                      and (gate['decision']['admit'] is True)==item['demonstrated'],'Optical replay')
            if item['demonstrated']:
                n=reconstruct(f,m,info)
                b=info['boundaries']
                rgb=np.stack([camera(f/(t+'-'+k+'.png')) for t in ('start','settled')
                              for k in ('comparison','workspace')])
                ref=reader(rgb)
                check(call['packet']==ref.pixels and ref.answer==call['answer'] and info['arrived'] is True,
                      'Detached blind teacher evidence')
                activities=[Invocation('GRASP',0,b['lift'],'finish'),Invocation('CARRY',b['lift'],b['arrival'],'finish'),
                            Invocation('PLACE',b['arrival'],b['withdrawal'],'finish',True)]
                event=reduce_events(Scope(SKILLS,True),activities,m['q'],m['targets'],'withdrawn',ref.answer)
                item.update(teacher_commands=n,release=event.D.value is True,clear=event.W.value is True,
                            review=ref.answer,positive=event.Y.value is True,stall=info['teacher_stall'],
                            height=info['min_height_mm'],deflection=info['deflection_mm'])
            rows.append(item)
    stats,allowed=summarize(rows)
    publish(RESULT,dict(role='demo_fit',authority=digest(AUTH),assigned=len(rows),rows=rows,
                       stats=stats,refit_evidence=allowed,policy_eval=False,physical_grade=False,
                       promotion=False,confirmation=False))
    print('Training demonstration support only',allowed,flush=True)


if __name__=='__main__':
    if sys.argv[1:] in (['register'],['review']):
        {'register':register,'review':review}[sys.argv[1]]()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
