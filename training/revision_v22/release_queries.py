"""One-step DAgger-style queries from charged fit prefixes. Never available in the actor."""
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.sensors import finger_gap_m,tip_pose
from training.revision_v21.events import OpeningMemory,GAP
from . import clearance_teacher as teacher
from .demo_support import check_command
from .contracts import check


def queries(q,u,optical,arm):
    """No target is copied from the learner. Read u[t-1] only after its observation."""
    n=len(u)
    check(n>0 and q.shape==(n+1,9) and u.shape==(n,9),'Missing measured reply')
    point,R=teacher.align(optical,arm)
    start,A,_=tip_pose(q[0])
    rotation=Rotation.from_matrix(R@A.T).as_rotvec()
    phase=np.full(n,-1,np.int8)
    events=np.full((n,8),-100,np.int64)
    chunk=np.zeros((n,8,8),np.float32)
    mask=np.zeros((n,8),bool)
    opened=np.zeros(n,np.float32)
    mem=OpeningMemory()
    anchor=None
    previous=None
    stable=0
    rising=False
    done=False
    for t in range(n):
        if t:
            request=mem.step(*(x[7:].sum(dtype=np.float64) for x in (q[t-1],u[t-1],q[t])))
            if request and anchor is None:
                onset=t-1
                anchor,attitude,_=tip_pose(q[t-1])
        opened[t]=mem.opened_once
        if done:continue
        pos,B,_=tip_pose(q[t])
        gap=finger_gap_m(q[t])
        event=0
        if anchor is not None:
            # After a measured request supervise only a safe, open withdrawal.
            # Never label a return to an earlier closed descent.
            rising|=bool(pos[2]>anchor[2]+.002)
            if not mem.opened_once and t-onset>12:
                done=True
                continue
            clear=mem.opened_once and (rising or t-onset>=22)
            desired=anchor.copy()
            if clear:
                desired[2]=min(.115,pos[2]+.006)
                event=int(pos[2]>=.108 and gap>=GAP)
                if event:desired=pos.copy()
            target=teacher.step_toward(q[t],desired,attitude,.04)
            label=4 if event else 3 if clear else 2
        elif not .016<=gap<.035:
            # No competent continuation for a lost hold. Ask abort once, never
            # label a fabricated next motor movement.
            events[t,0]=2
            phase[t]=5
            done=True
            continue
        elif t<30:
            z=(t+1)/30
            z=z*z*(3-2*z)
            desired=start*(1-z)+np.r_[point[:2],start[2]]*z
            target=teacher.step_toward(q[t],desired,Rotation.from_rotvec(rotation*z).as_matrix()@A,.002)
            label=0
        else:
            settled=(previous is not None and np.linalg.norm(pos-previous)<.0002 and
                     np.linalg.norm(pos[:2]-point[:2])<=.0015 and abs(pos[2]-point[2])<=.0015 and
                     Rotation.from_matrix(B@R.T).magnitude()<.018)
            stable=stable+1 if settled else 0
            previous=pos
            label=int(stable>=6)
            desired=np.r_[point[:2],max(point[2],pos[2]-.004)]
            target=teacher.step_toward(q[t],desired,R,.04 if label else .002)
        check_command(q[t],target)
        chunk[t,0,:7]=target[:7]-q[t,:7]
        chunk[t,0,7]=target[7]
        mask[t,0]=True
        events[t,0]=event
        phase[t]=label
        done=event==1
    return dict(opened=opened,events=events,mask=mask,chunk=chunk,phase=phase)
