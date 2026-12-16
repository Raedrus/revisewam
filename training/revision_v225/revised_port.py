"""Versioned read-only stream worker. Only the authorized probability residual is added."""
import json,sys,subprocess
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
import cv2
from training.revision_v2.contracts import DEST
from training.revision_v22.controller import pack,unpack,MAX_PACKET
from .common import ROOT,BASE,REPORT,check,load,digest,serial
from .inference import ReleaseWAM,ARMS,Member
from .revision import correction
from . import port

BUNDLE=REPORT/'stream-bundle.json'


class RevisedMember(Member):
    def __init__(self,member,counts):
        self.__dict__.update(member.__dict__)
        self.counts=counts

    def pickups(self,x,menu):
        original=super().pickups(x,menu)
        return correction(self,original,self.counts)


def production():
    original,paths=port.production()
    manifest=load(BUNDLE)
    check(manifest['parent']==original and manifest['update']==digest(REPORT/'stream-bank.json')
          and not manifest['promotion'],'Foreign repair')
    paths.update(counts=load(REPORT/'stream-bank.json')['counts'])
    return digest(BUNDLE),paths


def serve(fd,identity,paths):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    channel=Connection(fd)
    wam=ReleaseWAM(identity,paths)
    wam.members=[RevisedMember(m,h) for m,h in zip(wam.members,paths['counts'],strict=True)]
    # Eagerly initialize the lazy PyTorch contraction backend before revoking I/O.
    torch.einsum("ij,jk->ik",torch.ones(1,1),torch.ones(1,1))
    forbidden=('isaaclab','sim.scene','training.rack_skills','training.fixture_seat_evaluation',
               'training.revision_v2.evaluate','training.revision_v2.demonstrator',
               'training.revision_v2.visual_judge','training.revision_v225.practice',
               'training.revision_v225.fit','training.revision_v225.live')
    check(not any(name in sys.modules for name in forbidden),'Forbidden import in controller')
    def guard(event,args):
        if event in ('open','os.listdir','os.scandir','os.system','subprocess.Popen','socket.connect'):
            raise PermissionError('No inference-time filesystem or network')
        if event=='import' and args[0].startswith(forbidden):raise PermissionError('Unapproved import')
    sys.addaudithook(guard)
    channel.send_bytes(identity.encode())
    old=None
    while True:
        try:msg=channel.recv_bytes(MAX_PACKET+38)
        except EOFError:return
        if not msg:return
        if msg[:1]==b'R':
            check(len(msg)==2 and msg[1]<len(ARMS),'Unknown comparison')
            wam.reset(ARMS[msg[1]])
            old=None
            channel.send_bytes(b'OK')
        elif msg[:1]==b'P':
            # A registered cold interruption consumes the final acknowledgement.
            # The replacement session receives no last option, goal, recurrent history or clock.
            check(old is not None and wam.proposed is not None and wam.proposed[2]
                  and not wam.closed and not wam.pending,'No open handoff')
            ack=np.frombuffer(msg,dtype='<f4',count=9,offset=1).copy()
            handoff=unpack(msg[37:],old)
            wam.accept(handoff,ack)
            check(not wam.done and handoff.exposure==handoff.tick,'Cut requires a fresh nonterminal handoff')
            wam.closed=True
            wam.reset(wam.arm)
            old=None
            channel.send_bytes(handoff.key().encode())
        elif msg[:1]==b'D':
            check(len(msg)==33,'Wrong proof length')
            channel.send_bytes(serial(wam.decode(msg[1:].hex())))
        else:
            check(msg[:1]==b'O' and msg[1]==int(old is not None),'Unknown request')
            ack=None if old is None else np.frombuffer(msg,dtype='<f4',count=9,offset=2).copy()
            old=unpack(msg[2 if ack is None else 38:],old)
            channel.send_bytes(serial(wam.step(old,DEST,ack)))


Client=port.Client

@contextmanager
def client():
    parent,child=Pipe()
    job=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v225.revised_port',str(child.fileno())],
                         cwd=ROOT,pass_fds=(child.fileno(),))
    child.close()
    try:
        key=digest(BUNDLE)
        check(parent.poll(120) and parent.recv_bytes()==key.encode(),'Incompatible WAM')
        yield Client(parent,key)
    finally:
        if job.poll() is None:
            try:parent.send_bytes(b'')
            except (EOFError,BrokenPipeError,ConnectionResetError):pass
        parent.close()
        job.wait(timeout=20)


if __name__=='__main__':serve(int(sys.argv[1]),*production())
