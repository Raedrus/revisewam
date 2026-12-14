"""B2 precondition only. No new action is sent to the simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2, numpy as np, time
from training.revision_v2.contracts import check,digest,publish,load,ControlV2,DEST
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import tip_pose,images
from training.revision_v2.replay import unpack
from training.revision_v21 import executor
from training.revision_v21.route_actor import RoutedActor,START
from .measure import PRED,M,BASE,packet,scope

DIFF=M/'B2-command-replay.json'

def compare(t,actor):
    f=BASE/'slots'/t['id']
    k=t['tick']
    m=unpack(f/'motion.npz')
    check(k<len(m['stage']) and m['stage'][k]==1 and k in m['frames'] and
          t['isolated']['checked'] is True,'No supported observation')
    wr,ws,h=packet(t)
    crops=images(ws,wr)
    check(np.array_equal(crops,unpack(f/'images.npz')['crops'][np.searchsorted(m['frames'],k)]),
          'Different visual input')
    obs=ControlV2(h,m['targets'][k-1],crops[2],crops[3],k,k,2,np.array(DEST,np.float32))
    raw,wire=actor.predict(obs,wrist_points(wr),START)
    u,event,guard,_,forced=executor.guarded(h[-1],raw,2,'P1',0)
    cur=np.fromfile(f/'motor.bin',dtype=executor.LOG)[k]
    check(not forced and cur['stage']==1 and not cur['override'] and np.array_equal(cur['target'],m['targets'][k]),
          'CARRY provenance')
    v=cur['target']
    return dict(id=t['id'],seal=t['seal'],tick=k,packet=wire,request=digest(raw.tobytes()),
        carry=cur['sha'].tobytes().hex(),place_guard=int(guard),place_event=int(event),
        motor_veto=bool(guard&(executor.LIMIT|executor.ABORT)),
        max_arm_mrad=1000.*float(np.abs(v[:7]-u[:7]).max()),
        tip_distance_mm=1000.*float(np.linalg.norm(tip_pose(v)[0]-tip_pose(u)[0])),
        gap_change_mm=1000.*float(u[7:].sum()-v[7:].sum()),
        same_target=bool(np.array_equal(u,v)))

def run():
    scope()
    data=load(PRED)
    rows=[]
    identity=None
    if data['interior']:
        with TemporaryDirectory(prefix='rw-closure-') as d:
            actor=RoutedActor(Path(d))
            try:
                identity=actor.identity
                for t in data['interior']:
                    rows.append(compare(t,actor))
            finally:
                actor.close()
    publish(DIFF,dict(source=digest(PRED),actor=identity,rows=rows,dispatched=0,locked_ns=time.time_ns()))
    print('Offline comparisons locked. No dispatch.')

if __name__=='__main__':
    cv2.setNumThreads(1)
    run()
