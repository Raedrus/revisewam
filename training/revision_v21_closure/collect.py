"""A2. Seven-intent handoffs under frozen GRASP and CARRY. No PLACE."""
from contextlib import ExitStack
from unittest.mock import patch
import math,os,random,sys,time,traceback
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import ROOT,DEST,STRIDE,PickupV2,check,load,digest,publish,serial,verify
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.revision_v2.collect import png
from training.revision_v21.contracts import OLD,REPORT,HERE
from training.revision_v21 import opening,executor,gate_adapter,foreground_study as fg,handoff_fit as ref
from training.revision_v21.journal import capacity,lease,verify_authority,claim,consumed
from training.revision_v21.recovery import wait_memory
from .compatibility import M,N,C,PLAN,LOCK,RESULT,REG,bind

PROTOCOL=ROOT/'plans/revision-v21-closure-handoff.json'
LEDGER=M/'A2-assignments.json'
AUTH=M/'A2-authority.json'
BASE=N/'handoff'
ROLE='closure_handoff'

def past():
    return [REPORT/'place-schedule.json',*sorted((OLD/'cohorts').glob('*/schedule.json')),*sorted(REPORT.glob('*-assignments.json'))]

def prior():
    return historical()|{tuple(r['jitter']) for r in scheduled()}|{tuple(r['jitter']) for f in past() for r in load(f)['rows']}

def allocate(p,cfg,seen):
    rng=random.Random(p['seed'])
    rows=[]
    for draw in range(p['parents']):
        jitter=[round(rng.uniform(-bound,bound),4) for bound in (2,3,4)]
        check(tuple(jitter) not in seen,'Reused jitter')
        seen.add(tuple(jitter))
        g=digest(serial([ROLE,jitter]))[:20]
        for rack in p['layouts']:
            tasks=[(mode,goal) for mode in p['modes'] for goal in cfg['goals']]
            for order,(mode,goal) in enumerate(rng.sample(tasks,len(tasks))):
                slot=digest(serial([g,rack,mode,goal]))[:20]
                rows.append(dict(slot=slot,group=g,draw=draw,ordinal=order,layout=rack,mode=mode,
                    jitter=jitter,gap=16 if mode=='flat2' else None,goal=goal,role=ROLE))
    check(len({r['slot'] for r in rows})==len(rows)==p['n']==112,'Cost')
    return rows

def register():
    cfg=load(PLAN)
    p=load(PROTOCOL)
    check(load(RESULT)['handoff_screen'] and load(RESULT)['locked']==digest(LOCK) and
          load(LOCK)['registered']==digest(REG) and not any(t['confirmation'] for t in (cfg,p)),'A1 missing')
    verify(ROOT,load(REG)['sources'])
    ctx=verify_authority(opening.TEST,digest(opening.LOCK))
    rows=allocate(p,cfg,prior())
    publish(LEDGER,dict(plan=digest(PROTOCOL),rows=rows))
    files=[REG,RESULT,LOCK,PROTOCOL,PLAN,LEDGER,*past(),ref.PLAN,opening.LOCK,opening.FIT,fg.FIT,fg.CAL,
           *gate_adapter.files(),C/'compatibility.py',C/'collect.py',
           *(HERE/(k+'.py') for k in ('opening','carry_probe','carry_fit','contrast_collect','executor',
            'record','actors','motor_worker','journal','recovery','handoff_fit','foreground_study','gate_adapter','hold_reference')),
           *(ROOT/'training/revision_v2'/(k+'.py') for k in ('contracts','sensors','collect','features','actors',
                  'executor','isolation','policy','handoff','actuator','feedback')),
           *sorted((ROOT/'sim/revisewam_v2').glob('*.py')),
           *(fg.BUNDLE/k for k in load(fg.FIT)['models'] if k.startswith('multi-'))]
    bind(AUTH,files,place=ctx['place'],bundles=ctx['bundles'],confirmation=False,allow_place=False)
    print('Registered',len(rows),digest(AUTH),flush=True)

class Arrived(Exception):
    pass

def stop(w,q):
    raise Arrived

def window(q):
    xyz=tip_pose(q)[0]
    return bool(np.linalg.norm(xyz[:2]-np.asarray(DEST[:2]))<=.048 and
                abs(xyz[2]-.09)<=.010 and .018<=finger_gap_m(q)<=.030)

class Trace(opening.Trace):
    def capture(self):
        super().capture()
        t=len(self.targets)
        if self.stage!=1 or t%STRIDE or t<4 or not window(self.q[-1]):
            return
        frames=self.info.setdefault('near',[])
        if len(frames)<12:
            frames.append(t)
            for k,img in zip(('workspace','wrist','comparison'),(*self.views,self.comparison)):
                png(self.folder/f'near{t}-{k}.png',img)

def worker(layout,key):
    auth=load(AUTH)
    check(digest(AUTH)==key and not auth['allow_place'] and not auth['confirmation'],'Wrong authority')
    verify(ROOT,auth['sources'])
    verify_authority(opening.TEST,digest(opening.LOCK))
    cfg=opening.runtime()
    cfg['workers']=1
    rows=[r for r in load(LEDGER)['rows'] if r['layout']==layout]
    check(len(rows)==56,'Layout count')
    todo=[]
    for r in rows:
        f=BASE/'slots'/r['slot']
        if not f.exists():
            todo.append(r)
        elif (f/'seal.json').is_file():
            check(consumed(f,r,key),'Unverified start')
        else:
            check(load(f/'started.json')['authority']==key,'Unknown charge')
            print('CHARGED INCOMPLETE',r['slot'],flush=True)
    if not todo:return
    fit=load(opening.FIT)
    wait_memory(12900,cfg)
    with lease(cfg),ExitStack() as stack,patch.object(executor,'arrival',stop):
        motor=opening.actor(stack,'conditioned',auth)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in todo:
            wait_memory(5100,cfg)
            capacity(cfg)
            f=BASE/'slots'/r['slot']
            claim(f,r,key)
            before=time.monotonic()
            tr=Trace(env,f,env.prepare(r),'actor',native=False)
            tr.practice=False
            tr.delta=np.asarray(fit['delta_mm']['conditioned'])
            tr.info['carry_bundle']=fit['bundles']['conditioned']
            try:
                status=executor.execute(tr,PickupV2(*r['goal']),motor,'P1')
            except opening.RangeStop:
                status='abstain'
            except Arrived:
                status='handoff_only'
            except ValueError as e:
                if tr.targets or str(e) not in ('No visible tab contour','Insufficient visible tab area','Tab not localized'):
                    raise
                tr.info.update(actor=motor.identity,assistance=0,start_error=str(e))
                status='unlocalized'
            check(all(j in (0,1) for j in tr.stages),'Forbidden dispatch')
            tr.finish(status)
            print('CLOSED',r['slot'],round(time.monotonic()-before,2),flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=='register':
        register()
    else:
        try:
            worker(*sys.argv[1:])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
