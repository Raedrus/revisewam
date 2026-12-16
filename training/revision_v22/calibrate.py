"""New calibration: fixed actor maneuvers stop before admitting any PLACE."""
from pathlib import Path
import os
import sys
import traceback
import time
import shutil
import subprocess
import cv2
from training.revision_v2.collect import lease
from training.revision_v21.journal import consumed
from training.revision_v21.recovery import host_available
from training.revision_v21_repair.common import allocate,past,parents
from .response import client,LEDGER as PRACTICE,AUTH as PARENT
from .contracts import REPORT,OUT,DESIGN,HERE,ROOT,digest,load,hashes,publish,verify,check
from .handoff import candidate,calibration
from .practice import sample
from .reference import optical

PLAN=ROOT/'plans/revision-v22-handoff-cal.json'
AUTH=REPORT/'handoff-cal-authority.json'
LEDGER=REPORT/'handoff-cal-assignments.json'
STORE=OUT/'hand-cal'
PRED=REPORT/'handoff-cal-predictions.json'
RESULT=REPORT/'handoff-cal.json'


def previous():
    seen=past()|{tuple(load(REPORT/'wiring-authority.json')['schedule']['jitter'])}
    seen.update(tuple(x['jitter']) for x in load(PRACTICE)['rows'])
    return seen


def register():
    check(not STORE.exists() and not AUTH.exists(),'Re-enrollment')
    cfg=load(PLAN)
    check(not cfg['place'] and not cfg['confirmation'] and cfg['design']==digest(DESIGN)
          and cfg['arms']==['anchor'],'Disallowed plan')
    rows=allocate(cfg['role'],cfg['seed'],cfg['parents'],cfg['arms'],previous())
    for r in rows:
        r['extra']=[0.,0.]
    check(len(rows)==cfg['count']==56,'Budget')
    publish(LEDGER,dict(plan=digest(PLAN),rows=rows))
    files=[HERE/x for x in ('calibrate.py','practice.py','reference.py','handoff.py','tests/test_handoff.py')]
    files+=[ROOT/'training/revision_v21'/x for x in ('hold_reference.py','handoff.py','foreground.py',
                'geometry.py','stereo.py')]
    files+=[ROOT/'training/revision_v21_repair/contour.py',PLAN,LEDGER,PARENT]
    publish(AUTH,dict(sources=hashes(files),seal=load(PARENT)['sources'],actor=parents()['bundles']['arrival'],
                      ns=time.time_ns(),role=cfg['role'],confirmation=False))


def validate():
    a=load(AUTH)
    for k in ('sources','seal'):
        verify(ROOT,a[k])
    check(a['actor']==parents()['bundles']['arrival'] and not a['confirmation'],'Version')
    return load(LEDGER)['rows']


def acquire(layout):
    from . import response
    from .response_score import RESULT as RESPONSES
    check(load(RESPONSES)['n']==120 and layout in ('IO','OI'),'Wait for practice closure')
    rows=validate()
    todo=[]
    key=digest(AUTH)
    for r in rows:
        if r['layout']!=layout:continue
        f=STORE/r['slot']
        if f.exists():
            if (f/'seal.json').exists():
                check(consumed(f,r,key),'Wrong assignment')
            else:
                check(load(f/'started.json')['authority']==key,'Unexpected interruption')
        else:
            todo.append(r)
    if not todo:return
    Path('/proc/self/oom_score_adj').write_text('850')
    cv2.setNumThreads(1)
    with lease(1),client() as actor:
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
            f=STORE/r['slot']
            from training.revision_v21.journal import claim
            from training.revision_v21 import executor,opening
            from training.revision_v2.contracts import PickupV2
            import numpy as np
            claim(f,r,key)
            wrapper=response.Logged(env)
            tr=response.Trace(wrapper,f,env.prepare(r),'actor')
            tr.extra=actor.extra=(0.,0.)
            tr.info.update(requested_extra=r['extra'],role=r['role'])
            tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
            try:
                status=executor.execute(tr,PickupV2(*r['goal']),actor,'P1')
            except response.End as exc:
                status=str(exc)
            check(np.array_equal(tr.targets,np.asarray(wrapper.rows,np.float32)) and
                  all(k in (0,1) for k in tr.stages),'Actuator discrepancy')
            publish(f/'readback.json',wrapper.rows)
            tr.finish(status)
            print('CLOSED',layout,i+1,len(todo),r['slot'],status,flush=True)


def predict():
    records=[]
    for row in validate():
        folder=STORE/row['slot']
        check(consumed(folder,row,digest(AUTH)),'Uncharged packet')
        obs=sample(folder,'arrival')
        result=candidate(*obs) if obs is not None else dict(reason='missing')
        records.append(dict(role=row['role'],slot=row['slot'],parent=row['group'],
                            seal=digest(folder/'seal.json'),candidate=result))
    publish(PRED,dict(lock=digest(AUTH),rows=records,locked_ns=time.time_ns()))


def calibrate():
    rows=validate()
    data=load(PRED)
    check(data['lock']==digest(AUTH),'Missing prediction lock')
    for row,d in zip(rows,data['rows'],strict=True):
        folder=STORE/row['slot']
        check(d['slot']==folder.name and d['seal']==digest(folder/'seal.json'),'Unpaired calibration')
        obs=sample(folder,'arrival',True)
        if obs is None:
            d['reference']=dict(reason='missing')
        else:
            w,s,c,h=obs
            d['reference']=optical(s,w,c,h[-1])
    radii=calibration(data['rows'])
    publish(RESULT,dict(radius=radii,lock=digest(PRED),rows=data['rows']))
    print('Sensor margins',radii)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1] in ('IO','OI'):
        try:
            acquire(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        {'register':register,'predict':predict,'calibrate':calibrate}[sys.argv[1]]()
