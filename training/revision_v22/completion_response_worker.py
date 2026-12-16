"""Instrumented response challenge only. No intervention variable reaches the actor."""
from multiprocessing.connection import Connection
from pathlib import Path
import os
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ControlV2,DEST,check,load,verify,digest
from training.revision_v2.policy import LENGTH
from training.revision_v21.invocation import START
from .completion_worker import Ensemble,parse


def acknowledge(clock,blob):
    check(blob in (b'0',b'1'),'Unknown response acknowledgement')
    if blob==b'1':
        check(not clock.finished and not clock.blocked,'Cannot alter a terminal request')
        clock.applied[7:]=np.float32(.002)


def run(fd):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    port=Connection(fd)
    weights=Path('weights')
    verify(Path('.'),load(Path('runtime.json')))
    actor=Ensemble(weights)
    image=np.zeros((128,128,3),np.uint8)
    p=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),image,image,
                4,4,2,np.array(DEST,np.float32))
    actor.run(p,np.zeros(7,np.float32),START,np.zeros(6,np.float64))
    forbidden=('training.revision_v22.completion_fit','training.revision_v22.completion_live',
               'training.revision_v22.completion_response','training.revision_v22.continuation_teacher',
               'training.revision_v22.finish_learning','training.revision_v22.clearance_teacher','training.revision_v22.release_data',
               'training.revision_v22.release_fit','training.revision_v22.reviewer','training.rack_skills',
               'training.revision_v2.evaluate','training.revision_v2.demonstrator','isaaclab','sim.scene')
    check(not set(forbidden).intersection(sys.modules),'Unexpected import')
    identity=digest(Path('runtime.json'))
    def deny(evt,args):
        if evt in ('open','subprocess.Popen','os.system','socket.connect','os.listdir','os.scandir'):
            raise PermissionError('No worker file or network access')
        if evt=='import' and args[0] in forbidden:raise PermissionError('No external action source')
    sys.addaudithook(deny)
    port.send_bytes(identity.encode())
    while True:
        raw=port.recv_bytes(LENGTH+49)
        if not raw:return
        port.send_bytes(actor.run(*parse(raw)).tobytes())
        ack=port.recv_bytes(1)
        if not ack:return
        acknowledge(actor.clock,ack)


if __name__=='__main__':
    run(int(sys.argv[1]))
    os._exit(0)
