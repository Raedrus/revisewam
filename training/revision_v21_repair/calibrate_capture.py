"""A separate enrollment for calibrating image uncertainty. End before PLACE."""
from contextlib import ExitStack
from unittest.mock import patch
import os,sys,time,traceback
import torch,cv2,numpy as np
from training.revision_v2.contracts import ROOT,load,digest,check,publish,PickupV2
from training.revision_v21 import opening,executor
from training.revision_v21.journal import capacity,lease,claim,consumed
from training.revision_v21.recovery import wait_memory
from training.revision_v21_closure.collect import Arrived,stop
from .common import AUTH,R,D,O,allocate,past,bind,validated,parents

HAND=ROOT/'plans/revision-v21-partial.json'
CAL=O/'calibration'
JOBS=R/'calibration-assignments.json'
LOCK=R/'calibration-authority.json'

def register():
    validated(AUTH)
    cfg=load(HAND)
    check(not cfg['confirmation'] and not JOBS.exists(),'Invalid enrollment')
    rows=allocate('hand_uncertainty',cfg['seed'],4,['arrival'],past())
    publish(JOBS,dict(plan=digest(HAND),rows=rows))
    bind(LOCK,[AUTH,JOBS,HAND,D/'calibrate_capture.py',ROOT/'training/revision_v21_closure/collect.py'],
         n=28,**parents())

def worker(layout,key):
    ctx=validated(LOCK)
    validated(AUTH)
    check(digest(LOCK)==key and all(ctx[k]==v for k,v in parents().items()),'Wrong bundle')
    cfg=opening.runtime()
    rows=[r for r in load(JOBS)['rows'] if r['layout']==layout]
    check(len(rows)==14,'Budget')
    wait_memory(12400,cfg)
    with lease(cfg),ExitStack() as stack,patch.object(executor,'arrival',stop):
        motor=opening.actor(stack,'arrival',ctx)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in rows:
            f=CAL/'slots'/r['slot']
            if f.exists():
                check(consumed(f,r,key),'Attempt already charged')
                continue
            capacity(cfg)
            wait_memory(5000,cfg)
            claim(f,r,key)
            start=time.monotonic()
            tr=opening.Trace(env,f,env.prepare(r),'actor',native=False)
            tr.practice=False
            tr.delta=np.array(load(opening.FIT)['delta_mm']['arrival'])
            tr.info['carry_bundle']=ctx['bundles']['arrival']
            try:status=executor.execute(tr,PickupV2(*r['goal']),motor,'P1')
            except Arrived:status='handoff_only'
            except opening.RangeStop:status='abstain'
            check(all(j in (0,1) for j in tr.stages),'Forbidden motion')
            tr.finish(status)
            print('CLOSED',r['slot'],round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='register':register()
    else:
        try:worker(*sys.argv[1:])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
