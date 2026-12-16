"""Isolated Phase B system identification. Prescribed perturbations are fit data only."""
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
from training.revision_v2.contracts import PickupV2
from training.revision_v2.collect import lease
from training.revision_v21 import contrast_collect,executor,opening,carry_fit
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from training.revision_v21_repair.common import past,parents
from sim.revisewam_v22.readback import apply
from .contracts import (OUT, ROOT, REPORT, HERE, DESIGN, load, hashes, digest,
                        serial, verify, check, publish)
from .carry_client import client
from .carry_probe import compare

PLAN=ROOT/'plans/revision-v22-carry-response.json'
AUTH=REPORT/'carry-response-authority.json'
LEDGER=REPORT/'carry-response-assignments.json'
BASE=OUT/'carry-response'


def allocate(cfg):
    prior=past()|{tuple(load(REPORT/'wiring-authority.json')['schedule']['jitter'])}
    # Balance both conditions across six noncentral intents without tying
    # an intervention to a layout or position in the randomized order.
    rng=random.Random(cfg['seed'])
    result=[]
    for i in range(cfg['parents']):
        jitter=[round(rng.uniform(-m,m),4) for m in (2,3,4)]
        check(tuple(jitter) not in prior,'Reused parent')
        prior.add(tuple(jitter))
        mode=['free','flat2'][i%2]
        layout=['IO','OI'][(i//2+i%2)%2]
        parent=digest(serial([cfg['role'],jitter]))[:20]
        jobs=[(g,e) for g in ([0,13],cfg['noncentral'][i//2]) for e in cfg['interventions']]
        rng.shuffle(jobs)
        for g,e in jobs:
            key=digest(serial([parent,g]))[:20]
            result.append(dict(group=parent,role=cfg['role'],jitter=jitter,mode=mode,
                   gap=16 if mode=='flat2' else None,layout=layout,goal=g,extra=e,match=key,
                   slot=digest(serial([key,e]))[:20]))
    check(len(result)==len(set(x['slot'] for x in result))==cfg['count']==120,'Role budget')
    return result


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and cfg['role']=='carry_response_fit' and
          cfg['workers']==1 and not any(cfg[k] for k in ('place','terminal','confirmation')),
          'Wrong permissions')
    check(load(REPORT/'wiring-verification.json')['wiring_verified'] and
          not AUTH.exists() and not BASE.exists(),'Wiring prerequisite or prior lease')
    arm=parents()['bundles']['arrival']
    paths=[PLAN,DESIGN,REPORT/'wiring-verification.json',REPORT/'optical-development.json',
           opening.FIT,opening.folder('arrival')/'bundle.json']
    for pkg,names in {
        'training/revision_v22':'contracts response carry_client carry_probe motor probe roles practice tests/test_motor',
        'training/revision_v2':'actors contracts isolation executor sensors features control_data registry policy actuator collect feedback',
        'training/revision_v21':'journal carry_fit record contrast_collect executor opening motor_worker recovery',
        'training/revision_v21_repair':'common contour',
        'sim':'revisewam_v22/readback scene rack_scene cameras revisewam_v2/scene revisewam_v2/preparation'
    }.items():
        paths.extend(ROOT/pkg/(k+'.py') for k in names.split())
    files=hashes(paths)
    jobs=allocate(cfg)
    result=compare()
    verify(ROOT,files)
    publish(LEDGER,dict(rows=jobs,plan=digest(PLAN)))
    publish(AUTH,dict(registered_ns=time.time_ns(),sources=files,assignments=digest(LEDGER),
                      probe=result,scope=cfg['role'],anchor=arm,confirmation=False))
    print('REGISTER',digest(AUTH),result,flush=True)


class Logged:
    def __init__(self,env):
        self.env=env
        self.rows=[]
    def __getattr__(self,k):
        return getattr(self.env,k)
    def step(self,command):
        def record(kind,data):
            if kind=='response':
                self.rows.append(data['readback'])
        return apply(self.env,command,record)


class End(Exception):
    pass


class Trace(contrast_collect.Trace):
    def boundary(self,name):
        super().boundary(name)
        if name=='lift':
            adjust=carry_fit.design(self.views[1])@self.delta+self.extra[0]
            self.info['total_dx_mm']=float(adjust)
            if not np.isfinite(adjust) or abs(adjust)>12. or abs(self.extra[1])>8.:
                raise End('range_stop')
        if name=='arrival':
            raise End('carry_completed')


def jobs():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    check(not a['confirmation'] and a['assignments']==digest(LEDGER) and
          a['anchor']==parents()['bundles']['arrival'],'Invalid lock')
    return load(LEDGER)['rows']


def trial(env,r,actor,key):
    f=BASE/r['slot']
    claim(f,r,key)
    initial=env.prepare(r)
    wrapper=Logged(env)
    tr=Trace(wrapper,f,initial,'actor')
    tr.extra=actor.extra=tuple(r['extra'])
    tr.info.update(requested_extra=r['extra'],role='carry_response_fit')
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    try:
        status=executor.execute(tr,PickupV2(*r['goal']),actor,'P1')
    except End as e:
        status=str(e)
    check(all(j in (0,1) for j in tr.stages) and len(tr.targets)==len(wrapper.rows) and
          np.array_equal(tr.targets,np.asarray(wrapper.rows,np.float32)), 'Command proof')
    publish(f/'readback.json',wrapper.rows)
    tr.finish(status)
    return status


def worker(layout):
    check(layout in ('IO','OI'),'Unknown layout')
    rows=[r for r in jobs() if r['layout']==layout]
    key=digest(AUTH)
    todo=[]
    for r in rows:
        f=BASE/r['slot']
        if not f.exists():
            todo.append(r)
        elif (f/'seal.json').exists():
            check(consumed(f,r,key),'Unsealed')
        else:
            check(load(f/'started.json')['authority']==key,'Unknown lease')
            print('Already charged interruption',r['slot'])
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),client() as policy:
        check(policy.identity==load(AUTH)['anchor'],'Changed weights')
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True).strip())
        check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>13500000000,'Resources')
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
                kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>13500000000,'Resource floor')
            tic=time.monotonic()
            status=trial(env,r,policy,key)
            print('CLOSED',layout,i+1,len(todo),r['slot'],status,round(time.monotonic()-tic,2),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['register']:
        register()
    else:
        try:
            worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
