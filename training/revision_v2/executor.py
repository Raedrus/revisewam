"""Actuator-side broker. No controller may request a teacher action."""
import atexit
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

from .actuator import dispatch,event
from .contracts import (HERE,OUT,ROOT,ControlV2,check,array,load,digest,publish,DEST,TICKS)
from .control_data import grasp_goal
from .feedback import lift_ok
from .features import wrist_points
from .handoff import arrival
from .policy import pack
from .sensors import pickup_frame


class Broker:
    def __init__(self,bundle):
        self.bundle=bundle
        self.identity=digest(bundle/"bundle.json")
        self.channel,child=Pipe()
        self.process=subprocess.Popen([sys.executable,"-B","-u","-m","training.revision_v2.policy",
                                      str(child.fileno()),str(bundle)],cwd=ROOT,pass_fds=(child.fileno(),))
        child.close()
        atexit.register(self.close)
        check(self.channel.poll(90) and self.channel.recv_bytes()==self.identity.encode(),"Policy startup")

    def close(self):
        if not self.channel.closed:
            if self.process.poll() is None:
                self.channel.send_bytes(b"")
            self.channel.close()
            self.process.wait(timeout=15)

    def predict(self,packet,pixel):
        raw=pack(packet,pixel)
        self.channel.send_bytes(raw)
        check(self.channel.poll(10),"Actor deadline")
        response=self.channel.recv_bytes(152*4)
        out=array(np.frombuffer(response,np.float32),(152,))
        return out[:64].reshape(8,8),out[64:88].reshape(8,3),out[88:],digest(raw)


def run_policy(trace,intent,broker):
    check(trace.info["source"]=="actor","Actor-only executor")
    xyz,axis=pickup_frame(*trace.views,trace.q[0])
    trace.goal=intent
    trace.local={"tab_xyz":xyz,"tab_axis":axis}
    trace.intent()
    trace.info.update(actor=broker.identity,open_commanded=False,assistance=0)
    prior=trace.rest
    past=list(trace.initial)
    with (trace.folder/"policy.bin").open("xb",buffering=0) as out:
        for j,name in enumerate(("lift","arrival","withdrawal")):
            trace.stage=j
            goal=grasp_goal(trace.local,intent) if j==0 else np.array(DEST,np.float32)
            pixels=wrist_points(trace.views[1])
            consecutive=0
            for _ in range(TICKS[j]):
                tick=len(trace.targets)
                view=trace.rgb[-1]
                ia,ib=((0,1),(1,2),(3,2))[j]
                packet=ControlV2(np.stack(past[-5:]),prior,view[ib],view[ia],tick,trace.frames[-1],j,goal)
                start=time.monotonic_ns()
                actions,logits,latent,signature=broker.predict(packet,pixels)
                elapsed=time.monotonic_ns()-start
                out.write(bytes.fromhex(signature)+elapsed.to_bytes(8,"little")+
                          actions.tobytes()+logits.tobytes()+latent.tobytes())
                outcome=event(logits[0])
                if outcome==2:
                    return "abort_"+name
                u=dispatch(packet.q[-1],actions[0])
                # Numerical clipping near full-open is visible in policy.bin. A sustained,
                # substantial clamp indicates an unsupported trajectory and stops dispatch.
                requested=packet.q[-1,:7]+actions[0,:7]
                severe=np.max(np.abs(requested-u[:7]))>.010 or abs(float(actions[0,7]-u[7]))>.005
                consecutive=consecutive+1 if severe else 0
                if consecutive>=5:
                    return "abort_limit_"+name
                if j==2 and float(u[7]+u[8])>=.045:
                    trace.info["open_commanded"]=True
                trace.step(u)
                past.append(trace.q[-1])
                prior=u
                if outcome==1:
                    trace.boundary(name)
                    break
            else:
                trace.boundary("timeout")
                return "timeout_"+name
            if j==0 and not lift_ok(trace.q[-1]):
                return "lift_failed"
            if j==1:
                ok=arrival(trace.views[1],trace.q[-1])
                trace.info["arrived"]=ok
                if not ok:
                    return "sensor_fault" if ok is None else "arrival_failed"
        return "withdrawn"


def bind(args):
    check(args.role in ("actor_rollin_fit","actor_valid","actor_qualify"),"Unregistered execution role")
    check(args.bundle and Path(args.bundle).name==args.bundle,"Invalid bundle")
    folder=OUT/"actors"/args.bundle
    from .contracts import verify
    from .registry import MANIFEST
    for k in range(args.lo,args.hi):
        record=load(OUT/"allocations"/(args.role+f"-{k}.json"))
        check(record["model"]==digest(folder/"bundle.json") and record["manifest"]==digest(MANIFEST)
              and (args.role,args.lo,args.hi)==(record["role"],record["lo"],record["hi"]),"Bundle allocation")
        verify(ROOT,record["programs"])
    if args.role=="actor_qualify":
        check(load(OUT/"actor_selection.json")["bundle"]==digest(folder/"bundle.json"),"Wrong actor selection")
    broker=Broker(folder)
    extra=[HERE/name for name in ("executor.py","policy.py","actuator.py","handoff.py","feedback.py",
                                  "control_data.py","actors.py","features.py")]
    return lambda tr,goal:run_policy(tr,goal,broker),extra+[folder/"bundle.json"]

