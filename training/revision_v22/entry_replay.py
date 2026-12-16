"""Full assigned-panel motor replay. Independent of handoff prediction and outcome scoring."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import time
import sys
import numpy as np
import cv2
from training.revision_v2.contracts import ControlV2,DEST,PickupV2
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import images,pickup_frame
from training.revision_v2.features import wrist_points
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.feedback import lift_ok
from training.revision_v21 import executor,carry_fit,opening
from training.revision_v21.recovery import host_available
from .contracts import check,digest,load,verify,REPORT,HERE,OUT,ROOT,publish,hashes
from . import entry,instruments,entry_audit
from .fit_identified import WEIGHTS
from .carry_client import CarryClient

LOCK=REPORT/'entry-replay-authority.json'
RESULT=REPORT/'entry-replay.json'
STAGING=OUT/'entry-replay'


def register():
    rows=entry.verified()
    check(not LOCK.exists() and not STAGING.exists() and not RESULT.exists(),'Replay re-enrollment')
    files=[entry.AUTH,entry.PLAN,entry.SCHEDULE,HERE/'entry_replay.py',HERE/'entry_audit.py',
           HERE/'carry_client.py',HERE/'motor.py',WEIGHTS,*instruments.sources(),
           ROOT/'training/revision_v2/control_data.py',ROOT/'training/revision_v2/feedback.py']
    publish(LOCK,dict(sources=hashes(files),registered_ns=time.time_ns(),required=len(rows),
            phase='Supplementary motor verification after launch. No filtering or model selection.',
            inputs='All sealed starts. Reconstruct assigned goal, decoder state, raw commands, guards and actuator targets.',
            ctrl=None,live=False,training=False,confirmation=False,external=False))


def motor_goal(folder,m,row,info,perception):
    t=info['boundaries'].get('lift')
    if t is None or not lift_ok(m['q'][t]):
        check(not np.any(m['stage']==1),'CARRY after failed lift')
        return None
    w,s,h=camera(folder/'lift-wrist.png'),camera(folder/'lift-workspace.png'),m['q'][t-4:t+1]
    extra=(0.,0.)
    name=row['arm']
    if name in ('constant','x','both'):
        predicted=perception('lift',w,s,h)[name]
        check(predicted==info['adapter'],'Optical lift adapter drift')
        if 'reason' in predicted:
            check(info['status']==predicted['reason'] and not np.any(m['stage']==1),
                  'Motion after unresolved lift')
            return None
        extra=tuple(np.asarray(predicted['extra'],np.float32).astype(float))
    base='conditioned' if name=='previous' else 'arrival'
    delta=np.asarray(load(opening.FIT)['delta_mm'][base])
    total=float(carry_fit.design(w)@delta+extra[0])
    check(list(extra)==info['requested_extra'] and total==info['total_dx_mm'],'Different physical goal')
    if abs(total)>12 or abs(extra[1])>8:
        check(info['status']=='range_stop' and not np.any(m['stage']==1),'Exceeded motor authority')
        return None
    return extra


def replay(row,client,perception):
    folder=entry.STORE/row['slot']
    proof=entry_audit.motor_check(folder,row,digest(entry.AUTH))
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    command=load(folder/'command.json')
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(np.array_equal(command['local']['tab_xyz'],xyz) and np.array_equal(command['local']['tab_axis'],axis)
          and np.array_equal(images(ws,wr),crops[0]),'Reset observations or localization changed')
    grasp=grasp_goal(dict(tab_xyz=xyz,tab_axis=axis),PickupV2(*row['goal']))
    client.extra=motor_goal(folder,m,row,info,perception)
    destination=np.array((DEST[0]+row['shift_mm']*.001,*DEST[1:]),np.float32)
    data=np.fromfile(folder/'motor.bin',executor.LOG)
    history=np.vstack([m['initial'][:-1],m['q']])
    prior=np.vstack([m['rest'],m['targets']])
    stage=None
    for t,record in enumerate(data):
        j=int(record['stage'])
        if stage!=j:
            check((stage,j) in ((None,0),(0,1)),'Extra invocation')
            stage=j
            pix=wrist_points(wr if not j else camera(folder/'lift-wrist.png'))
        pos=int(np.searchsorted(m['frames'],t,side='right'))-1
        a,b=((0,1),(1,2))[j]
        packet=ControlV2(history[t:t+5],prior[t],crops[pos,b],crops[pos,a],
                         t,int(m['frames'][pos]),j,grasp if not j else destination)
        raw,key=client.predict(packet,pix,'P1')
        check(key==record['sha'].tobytes().hex() and np.array_equal(raw,record['raw']),
              f'Decoder disagreement at {folder.name} tick {t}')
    return dict(seal=digest(folder/'seal.json'),written=proof['n'],grasp=int((data['stage']==0).sum()),
                carry=int((data['stage']==1).sum()),slot=row['slot'],replay_lock=digest(LOCK))


def verify_panel(follow):
    cv2.setNumThreads(1)
    verify(ROOT,load(LOCK)['sources'])
    rows=entry.verified()
    check(not RESULT.exists() and host_available()>=11500,'Duplicate or insufficient offline capacity')
    with ExitStack() as stack:
        clients={}
        for name in ('arrival','conditioned'):
            area=stack.enter_context(TemporaryDirectory(prefix='replay22-'))
            actor=CarryClient(Path(area),opening.folder(name))
            clients[name]=actor
            stack.callback(actor.close)
            check(actor.identity==load(entry.AUTH)['actors'][name],'Actor identity drift')
        perception=stack.enter_context(instruments.isolated(motor=load(WEIGHTS)))
        while True:
            run=[]
            for r in rows:
                tag=r['slot']
                seal=entry.STORE/tag/'seal.json'
                if not seal.exists():continue
                output=STAGING/(tag+'.json')
                if not output.exists():
                    check(host_available()>=6500,'Pause offline audit before exhausting memory')
                    actor=clients['conditioned' if r['arm']=='previous' else 'arrival']
                    record=replay(r,actor,perception)
                    publish(output,record)
                    if len(run)%10==0:print('Verified',len(run)+1,tag,flush=True)
                result=load(output)
                check(result['slot']==tag and result['seal']==digest(seal) and
                      result['replay_lock']==digest(LOCK),'Changed replay receipt')
                run.append(result)
            if len(run)==len(rows):
                totals={k:sum(r[k] for r in run) for k in ('grasp','carry','written')}
                verify(ROOT,load(LOCK)['sources'])
                publish(RESULT,dict(registered=digest(LOCK),assigned=len(run),rows=run,**totals))
                print(totals,flush=True)
                return
            if not follow:return
            time.sleep(10)


if __name__=='__main__':
    {'register':register,'verify':lambda:verify_panel(False),'follow':lambda:verify_panel(True)}[sys.argv[1]]()
