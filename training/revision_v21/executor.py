"""Assigned motor screen only. The learned progress router is a separate comparison."""
import os
import time
import subprocess
import sys
import shutil
from multiprocessing import Pipe
import numpy as np
from training.revision_v2.contracts import ROOT, ControlV2, check, digest, array, DEST, TICKS, load, verify
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.actuator import dispatch, event
from training.revision_v2.executor import Broker
from training.revision_v2.isolation import assemble
from training.revision_v2.policy import pack
from training.revision_v2.features import wrist_points
from training.revision_v2.feedback import lift_ok
from training.revision_v2.handoff import arrival
from training.revision_v2.sensors import pickup_frame
from .contracts import HERE, PARENT, OUT
from .motor_worker import FLOATS, ARMS

LOG=np.dtype([("sha","u1",32),("ns","<u8"),("raw","<f4",FLOATS),
              ("stage","u1"),("reason","u1"),("override","u1"),("target","<f4",9)])
ARM_CLAMP=1
JAW_CLAMP=2
ABORT=4
LIMIT=8


class Isolated(Broker):
    def __init__(self,d,base,weights,identity):
        self.identity=identity
        self.channel,child=Pipe()
        self.process=subprocess.Popen([sys.executable,"-B","-u","-m","training.revision_v21.motor_worker",
              str(child.fileno()),str(base),str(weights)],cwd=d,pass_fds=(child.fileno(),),
              env={**os.environ,"PYTHONPATH":str(d),"PYTHONNOUSERSITE":"1"})
        child.close()
        check(self.channel.poll(100) and self.channel.recv_bytes()==identity.encode(),"Invalid isolated actor")

    def predict(self,p,pixel,arm):
        wire=bytes([ARMS.index(arm)])+pack(p,pixel)
        self.channel.send_bytes(wire)
        check(self.channel.poll(10),"Policy timeout")
        raw=np.frombuffer(self.channel.recv_bytes(FLOATS*4),np.float32)
        return array(raw,(FLOATS,)),digest(wire)


def isolated(d,identity):
    src=OUT/"actors"
    check(digest(src/"bundle.json")==identity,"Unsealed models")
    verify(src,load(src/"bundle.json"))
    base=assemble(d,PARENT)
    for f in ("__init__.py","actors.py","motor_worker.py","events.py"):
        dest=d/(HERE/f).relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy(HERE/f,dest)
    shutil.copy(ROOT/"training/revision_v2/feedback.py",d/"training/revision_v2/feedback.py")
    weights=d/"weights"
    for name in ["bundle.json",*load(src/"bundle.json")]:
        (weights/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copy(src/name,weights/name)
    return Isolated(d,base,weights,identity)


def guarded(q,raw,stage,arm,consecutive):
    row=raw[:8].copy()
    override=arm=="P5" and stage==2 and raw[-1]==1
    if override:
        row[7]=.04
    u=dispatch(q,row)
    arm_error=float(abs(q[:7]+row[:7]-u[:7]).max())
    jaw_error=abs(float(row[7]-u[7]))
    severe=arm_error>.010 or jaw_error>.005
    consecutive=consecutive+1 if severe else 0
    code=event(raw[64:67])
    reason=(ARM_CLAMP if arm_error>1e-6 else 0)|(JAW_CLAMP if jaw_error>1e-6 else 0)
    if code==2:
        reason|=ABORT
    elif consecutive>=5:
        reason|=LIMIT
    return u,code,reason,consecutive,bool(override)


def execute(tr,intent,broker,arm):
    check(arm in ARMS and tr.info["source"]=="actor","Unassigned policy")
    xyz,axis=pickup_frame(*tr.views,tr.q[0])
    tr.goal=intent
    tr.local=dict(tab_xyz=xyz,tab_axis=axis)
    tr.intent()
    tr.info.update(arm=arm,actor=broker.identity,assistance=0,engineered_control=arm=="P5")
    prev=tr.rest
    past=list(tr.initial)
    with (tr.folder/"motor.bin").open("xb",buffering=0) as f:
        for j,name in enumerate(("lift","arrival","withdrawal")):
            tr.stage=j
            pixels=wrist_points(tr.views[1])
            goal=grasp_goal(tr.local,intent) if j==0 else np.array(DEST,np.float32)
            a,b=((0,1),(1,2),(3,2))[j]
            consecutive=0
            for _ in range(TICKS[j]):
                tick=len(tr.targets)
                frame=tr.rgb[-1]
                packet=ControlV2(np.stack(past[-5:]),prev,frame[b],frame[a],tick,tr.frames[-1],j,goal)
                begin=time.monotonic_ns()
                raw,signature=broker.predict(packet,pixels,arm)
                ns=time.monotonic_ns()-begin
                u,code,reason,consecutive,override=guarded(packet.q[-1],raw,j,arm,consecutive)
                f.write(bytes.fromhex(signature)+ns.to_bytes(8,"little")+raw.tobytes()+
                        bytes((j,reason,override))+u.tobytes())
                if reason&ABORT:
                    return "abort_"+name
                if reason&LIMIT:
                    return "abort_limit_"+name
                tr.step(u)
                past.append(tr.q[-1])
                prev=u
                if code==1:
                    tr.boundary(name)
                    break
            else:
                tr.boundary("timeout")
                return "timeout_"+name
            if j==0 and not lift_ok(tr.q[-1]):
                return "lift_failed"
            if j==1:
                ok=arrival(tr.views[1],tr.q[-1])
                tr.info["arrived"]=ok
                if not ok:
                    return "sensor_fault" if ok is None else "arrival_failed"
    return "withdrawn"
