"""Minimal policy interpreter, two command-free RPC messages, no environment access."""
from contextlib import contextmanager
from multiprocessing import Pipe
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from training.revision_v2.contracts import ROOT, HERE as BASE, check, digest, load, serial, array
from .contracts import HERE, REPORT, OUT
from .controller import pack

POLICY = ([BASE/k for k in ('__init__.py','actors.py','contracts.py','sensors.py','features.py',
                            'control_data.py','actuator.py')] +
          [HERE/k for k in ('__init__.py','decision.py','controller.py','contracts.py')] +
          [ROOT/'sim'/k for k in ('workspace_mount.py','wrist_mount.py')])
GRASP=ROOT/'outputs/revision-v2-20261214/actors/bc05/grasp.pt'
MODEL=OUT/'lift-selector.npz'


class Client:
    def __init__(self,conn,key):
        self.pipe=conn
        self.identity=key

    def begin(self,obs):
        self.pipe.send_bytes(b'O'+pack(obs))
        check(self.pipe.poll(30), "No decision")
        raw=self.pipe.recv_bytes(16384)
        check(serial(json.loads(raw))==raw, "Uncanonical receipt")
        return json.loads(raw)

    def decode(self,key):
        self.pipe.send_bytes(b'D'+key.encode())
        check(self.pipe.poll(20), "No motor output")
        return array(np.frombuffer(self.pipe.recv_bytes(152*4),np.float32).copy(),(152,))


@contextmanager
def isolated():
    fit=load(REPORT/'wiring-fit.json')
    lock=load(REPORT/'wiring-fit-lock.json')
    check(digest(REPORT/'wiring-fit-lock.json')==fit['lock'] and
          digest(GRASP)==lock['actor']['grasp'] and digest(MODEL)==fit['selector'],"Actor mismatch")
    key=digest((digest(GRASP)+digest(MODEL)).encode())
    with TemporaryDirectory(prefix='revise22-') as tmp:
        area=Path(tmp)
        for source in POLICY:
            new=area/source.relative_to(ROOT)
            new.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,new)
        for name in ('training','sim'):
            (area/name/'__init__.py').touch()
        for model in GRASP,MODEL:
            shutil.copyfile(model,area/model.name)
        parent,child=Pipe()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.controller',
            str(child.fileno())],cwd=area,pass_fds=(child.fileno(),),
            env={**os.environ,'PYTHONPATH':str(area),'PYTHONNOUSERSITE':'1'})
        child.close()
        try:
            check(parent.poll(120) and parent.recv_bytes()==key.encode(), "Wrong worker")
            yield Client(parent,key)
        finally:
            try:
                if proc.poll() is None:
                    parent.send_bytes(b'')
            except (BrokenPipeError, ConnectionResetError):
                pass
            parent.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)
