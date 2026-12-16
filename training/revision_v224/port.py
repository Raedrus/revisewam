"""Only the forecast worker receives a common menu. No predicted output can replace a motor target."""
from multiprocessing import Pipe
from contextlib import contextmanager
import json
import subprocess
import sys
import numpy as np
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.contracts import DEST
from . import worker
from .common import ROOT,check,serial,digest,LOCK,PANEL


def request(p,pixel,loc):
    menu=np.stack([grasp_goal(loc,a) for a in PANEL]) if not p.stage else np.array([DEST],np.float32)
    return worker.encode(p,pixel,menu)


@contextmanager
def forecaster():
    parent,child=Pipe()
    server=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v224.worker',
                       str(child.fileno())],cwd=ROOT,pass_fds=(child.fileno(),))
    child.close()
    try:
        identity=digest(LOCK)
        check(parent.poll(120) and parent.recv_bytes()==identity.encode(),'Predictor unavailable')
        def predict(wire):
            parent.send_bytes(wire)
            check(parent.poll(40),'Forecast timeout')
            value=json.loads(parent.recv_bytes(1048576))
            check(value['observation']==digest(wire) and value['model']==identity,'Detached prediction')
            return value
        yield predict
    finally:
        if server.poll() is None:
            try:parent.send_bytes(b'')
            except (EOFError,BrokenPipeError):pass
        parent.close()
        server.wait(timeout=20)


def smoke():
    from .tests.test_model import sample
    p,px,g=sample()
    with forecaster() as invoke:
        a=invoke(worker.encode(p,px,g))
        b=invoke(worker.encode(p,px,g))
        check(serial(a)==serial(b),'Unstable shadow')
        for z in a['seeds'].values():
            check(len(z['arms']['blind'])==7 and np.ptp(np.array(z['arms']['blind']),axis=0).max()<.001,
                  'Masked predictor is sensitive to goal identity')
    print('Isolated forecast and menu invariant')


if __name__=='__main__':smoke()
