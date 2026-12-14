"""Read-isolated bridge to the learned invocation selected by the router."""
import os
import shutil
import subprocess
import sys
from multiprocessing import Pipe
import numpy as np
from training.revision_v2.contracts import ROOT,check,array,digest,load,publish,verify
from training.revision_v2.isolation import assemble
from training.revision_v2.executor import Broker
from training.revision_v2.policy import pack
from .contracts import OUT,HERE,PARENT,REPORT
from .invocation import START,SWITCH,CONTINUE,WIDTH


class RoutedActor(Broker):
    def __init__(self,d):
        info=load(REPORT/"place-screen.json")
        src=OUT/"actors"
        check(info["decision"]["candidate"]=="P1" and digest(src/"bundle.json")==info["bundle"],
              "Unbound motor")
        base=assemble(d,PARENT)
        for p in [*(HERE/k for k in ("__init__.py","actors.py","events.py","invocation.py")),
                  ROOT/"training/revision_v2/feedback.py"]:
            q=d/p.relative_to(ROOT)
            q.parent.mkdir(exist_ok=True,parents=True)
            shutil.copy(p,q)
        weights=d/"weights"
        kept={k:v for k,v in load(src/"bundle.json").items() if k.startswith("P1-")}
        verify(src,kept)
        for k in kept:
            (weights/k).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy(src/k,weights/k)
        publish(weights/"bundle.json",kept)
        key=(digest(PARENT/"bundle.json")+digest(weights/"bundle.json")+digest(HERE/"invocation.py")).encode()
        self.identity=digest(key)
        self.channel,child=Pipe()
        self.process=subprocess.Popen([sys.executable,"-B","-u","-m","training.revision_v21.invocation",
              str(child.fileno()),str(base),str(weights)],cwd=d,pass_fds=(child.fileno(),),
              env={**os.environ,"PYTHONPATH":str(d),"PYTHONNOUSERSITE":"1"})
        child.close()
        try:
            check(self.channel.poll(90) and self.channel.recv_bytes()==key,"Unverified invocation process")
        except BaseException:
            self.channel.close()
            self.process.terminate()
            self.process.wait(timeout=15)
            raise

    def predict(self,p,pixel,mode):
        check(type(mode) is int and mode in (START,SWITCH,CONTINUE),"Unknown invocation mode")
        wire=bytes([mode])+pack(p,pixel)
        self.channel.send_bytes(wire)
        check(self.channel.poll(10),"Invocation timeout")
        raw=np.frombuffer(self.channel.recv_bytes(WIDTH*4),np.float32)
        return array(raw,(WIDTH,)),digest(wire)
