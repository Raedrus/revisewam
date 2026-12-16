"""Physical CARRY goal RPC. No file names, condition or proposed grip is sent to CARRY."""
from contextlib import contextmanager
from multiprocessing import Pipe
from tempfile import TemporaryDirectory
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from training.revision_v2.contracts import check, digest, array
from training.revision_v2.executor import Broker
from training.revision_v2.policy import pack
from training.revision_v2.isolation import assemble
from training.revision_v21 import opening, executor
from .contracts import HERE
from .motor import GOAL


class CarryClient(Broker):
    def __init__(self,area,anchor):
        bundle=assemble(area,anchor)
        pkg=area/'training/revision_v22'
        pkg.mkdir()
        for name in ('__init__.py','motor.py'):
            shutil.copyfile(HERE/name,pkg/name)
        self.channel,child=Pipe()
        self.identity=digest(bundle/'bundle.json')
        self.extra=None
        self.process=subprocess.Popen([sys.executable,'-u','-B','-m','training.revision_v22.motor',
               str(child.fileno())],cwd=area,pass_fds=(child.fileno(),),
               env={**os.environ,'PYTHONPATH':str(area),'PYTHONNOUSERSITE':'1'})
        child.close()
        check(self.channel.poll(100) and self.channel.recv_bytes()==self.identity.encode(),'Wrong anchor')

    def predict(self,p,pixel,arm):
        check(arm=='P1' and p.stage in (0,1),'Unsupported actor')
        extra=(0.,0.) if p.stage==0 else self.extra
        check(extra is not None,'Missing carry goal')
        wire=GOAL.pack(*extra)+pack(p,pixel)
        self.channel.send_bytes(wire)
        check(self.channel.poll(20),'Slow decoder')
        base=array(np.frombuffer(self.channel.recv_bytes(608),np.float32),(152,))
        raw=np.zeros(executor.FLOATS,np.float32)
        raw[:152]=base
        return raw,digest(wire)


@contextmanager
def client():
    with TemporaryDirectory(prefix='carry22-') as tmp:
        actor=CarryClient(Path(tmp),opening.folder('arrival'))
        try:
            yield actor
        finally:
            actor.close()
