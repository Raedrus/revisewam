"""Single-pass practice from identical pre-existing arrival calibration."""
from contextlib import ExitStack
import os,sys,traceback,time
import torch,cv2,numpy as np
from training.revision_v2.contracts import PickupV2,load,digest,check
from training.revision_v21 import executor,opening
from training.revision_v21.journal import capacity,lease,claim,consumed
from training.revision_v21.recovery import wait_memory
from .common import register,validated,parents,SCHEDULE,AUTH,PRACTICE

def worker(layout,key):
    a=validated(AUTH)
    check(key==digest(AUTH) and layout in ('IO','OI') and all(a[k]==v for k,v in parents().items()),'Lease')
    cfg=opening.runtime()
    rows=[r for r in load(SCHEDULE)['rows'] if r['layout']==layout]
    check(len(rows)==42 and all(r['variant']=='arrival' for r in rows),'Practice only')
    wait_memory(12800,cfg)
    with lease(cfg),ExitStack() as stack:
        motor=opening.actor(stack,'arrival',a)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in rows:
            f=PRACTICE/'slots'/r['slot']
            if f.exists():
                if (f/'seal.json').is_file():check(consumed(f,r,key),'Lost seal')
                else:check(load(f/'started.json')['authority']==key,'Unknown charge')
                continue
            wait_memory(5000,cfg)
            capacity(cfg)
            claim(f,r,key)
            t=time.monotonic()
            tr=opening.Trace(env,f,env.prepare(r),'actor',native=False)
            tr.practice=True
            tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
            tr.info['carry_bundle']=a['bundles']['arrival']
            try:
                status=executor.execute(tr,PickupV2(*r['goal']),motor,'P1')
            except opening.StopPractice:
                status='practice_stopped'
            except opening.RangeStop:
                status='abstain'
            check(status!='withdrawn' and 3 not in tr.stages,'No settlement in practice')
            tr.finish(status)
            print('CLOSED',r['slot'],round(time.monotonic()-t,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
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
