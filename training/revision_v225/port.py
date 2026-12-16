"""Two-phase, fixed-size observation and target-acknowledgement protocol for the isolated WAM."""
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
from .inference import ReleaseWAM,ARMS

BUNDLE=REPORT/'release-bundle.json'


def production():
    note=load(BUNDLE)
    check(not note['qualified'] and not note['seating_fit'] and len(note['weights'])==3,
          'Wrong deployment permission')
    paths=dict(actor=ROOT/note['actor'],p1=ROOT/note['p1'],weights=[ROOT/k for k in note['weights']])
    for p in (paths['actor'],paths['p1']):
        check(p.resolve().is_relative_to((ROOT/'outputs').resolve()),'Outside actor store')
        check(digest(p/'bundle.json')==note['files'][str((p/'bundle.json').relative_to(ROOT))],'Changed actor')
    for path in paths['weights']:
        check(path.parent==BASE/'models' and digest(path)==note['files'][str(path.relative_to(ROOT))],
              'Unsealed model')
    return digest(BUNDLE),paths


def serve(fd,identity,paths):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    channel=Connection(fd)
    wam=ReleaseWAM(identity,paths)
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


class Client:
    def __init__(self,conn,identity):
        self.conn,self.identity=conn,identity

    def exchange(self,body):
        self.conn.send_bytes(body)
        check(self.conn.poll(60),'Model timeout')
        return self.conn.recv_bytes(1_048_576)

    def start(self,arm):
        check(self.exchange(b'R'+bytes([ARMS.index(arm)]))==b'OK','Failed start')
        self.pending=None

    def interrupt(self,o,ack):
        check(self.pending is None and np.array_equal(o.previous,ack),'Unacknowledged cut')
        check(self.exchange(b'P'+ack.tobytes()+pack(o))==o.key().encode(),'Cold episode mismatch')

    def decide(self,o,ack):
        check(self.pending is None,'Missing decision acknowledgement')
        if ack is not None:
            check(ack.dtype==np.float32 and ack.shape==(9,) and np.array_equal(o.previous,ack),
                  'Wrong applied command')
        value=json.loads(self.exchange(b'O'+bytes([int(ack is not None)])+
                         (b'' if ack is None else ack.tobytes())+pack(o)))
        check(value['model']==self.identity and value['observation']==o.key() and value['tick']==o.tick,
              'Different observation')
        if value['selected'] is not None:self.pending=digest(serial(value))
        return value

    def decode(self,locked):
        check(locked==self.pending and locked is not None,'Wrong decision hash')
        result=json.loads(self.exchange(b'D'+bytes.fromhex(locked)))
        check(result['receipt']==locked,'Unbound actor')
        self.pending=None
        return result


@contextmanager
def client():
    parent,child=Pipe()
    job=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v225.port',str(child.fileno())],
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
