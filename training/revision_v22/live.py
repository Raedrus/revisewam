"""One nonrepeatable sensor-only wiring attempt. The runner cannot pass an intent."""
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
from training.revision_v2.collect import png,lease
from training.revision_v2.feedback import lift_ok
from training.revision_v21.recovery import host_available
from .contracts import (Observation22, OUT, ROOT, LIVE_PLAN, load, check, digest, serial,
                        publish, verify)
from .controller import bounded
from .isolation import isolated
from .journal import Journal,verify_choice
from .register import AUTH
from sim.revisewam_v22.readback import apply


def capacity():
    cfg=load(LIVE_PLAN)
    free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True).strip())
    check(host_available()>=cfg['min_host_mib'] and free>=cfg['min_device_mib'] and
          shutil.disk_usage(OUT).free>=cfg['min_free_bytes'],'Insufficient resources')


def run(env,policy,folder,auth):
    initial=env.reset(auth['schedule']['jitter'])
    history=initial.copy()
    previous=env.rest[0].detach().cpu().numpy().copy()
    journal=Journal(folder/'journal.jsonl',digest(AUTH))
    journal.append('entry',0,dict(model=policy.identity,initial=history.tolist(),
        rest=previous.tolist(),joints=list(env.scene.robot.joint_names)))
    count=0
    severe=0
    first=None
    status='timeout'
    times=[]
    for t in range(480):
        tic=time.monotonic_ns()
        if t%3==0:
            rgb,q=env.capture()
            check(np.array_equal(q,history[-1]),'Asynchronous RGB')
            ws,wr=rgb['workspace'],rgb['wrist']
            for name,image in (('workspace',ws),('wrist',wr)):
                png(folder/f'{t:04d}-{name}.png',image)
        obs=Observation22(ws,wr,history,previous,t,t-t%3)
        decision=policy.begin(obs)
        verify_choice(obs,decision,first)
        journal.append('decision',t,decision)
        if first is None:
            first=decision
            publish(folder/'before-motion.json',dict(decision=first,chain=journal.head))
            print('PRE-MOTION LOCK',first,flush=True)
            if first['result']!='GRASP':
                status=first['result']
                break
        raw=policy.decode(digest(serial(decision)))
        target,guard=bounded(history[-1],raw,severe)
        severe=guard['severe']
        journal.append('proposal',t,dict(raw=raw.tolist(),bounded=target.tolist(),**guard))
        if guard['veto']:
            status=guard['veto']
            break
        measured=apply(env,target,lambda kind,data:journal.append(kind,t,data))
        history=np.vstack((history[1:],measured))
        previous=target
        count+=1
        times.append(time.monotonic_ns()-tic)
        if guard['event']==1:
            status='lifted' if lift_ok(measured) else 'lift_failed'
            break
    journal.close()
    rgb,q=env.capture()
    check(np.array_equal(q,history[-1]),'Terminal sample')
    for k in ('workspace','wrist'):
        png(folder/f'end-{k}.png',rgb[k])
    result=dict(authority=digest(AUTH),status=status,writes=count,head=journal.head,ns=times)
    publish(folder/'outcome.json',result)
    publish(folder/'seal.json',{p.name:digest(p) for p in folder.iterdir()})
    print('SEALED',status,count,journal.head,flush=True)


def main():
    folder=OUT/'wiring'
    check(not folder.exists(),'Wiring reservation already consumed')
    authority=load(AUTH)
    check(authority['credits']==1 and not authority['confirmation'],'Wrong authority')
    verify(ROOT,authority['sources'])
    capacity()
    Path('/proc/self/oom_score_adj').write_text('850')
    cv2.setNumThreads(1)
    with lease(1), isolated() as client:
        check(client.identity==authority['model'],'Changed worker')
        capacity()
        from isaaclab.app import AppLauncher
        # The single credit is consumed even on a simulator launch failure.
        folder.mkdir(exist_ok=False)
        publish(folder/'started.json',dict(authority=digest(AUTH),ns=time.time_ns()))
        try:
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
            from sim.revisewam_v2.scene import make
            env=make(authority['schedule']['layout'])
            run(env,client,folder,authority)
        except BaseException:
            publish(folder/'interrupted.json',dict(authority=digest(AUTH),trace=traceback.format_exc()))
            raise


if __name__=='__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
