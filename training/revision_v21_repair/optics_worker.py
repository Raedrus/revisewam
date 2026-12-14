"""The two matched fits receive the same two views and encoders. No mode or role input."""
import sys,json,os
from multiprocessing.connection import Connection
import numpy as np
import cv2
from .contour import estimate

SIZE=960*1280*3
WIRE=2*SIZE+5*9*4
def decode(buf):
    if type(buf) is not bytes or len(buf)!=WIRE:
        raise ValueError('Only a complete sensor packet is accepted')
    w,s=np.frombuffer(buf,np.uint8,count=SIZE*2).reshape(2,960,1280,3)
    h=np.frombuffer(buf,'<f4',offset=SIZE*2).reshape(5,9)
    if not np.isfinite(h).all():raise ValueError('Missing encoder data')
    return w,s,h

def main(fd):
    cv2.setNumThreads(1)
    pipe=Connection(fd)
    def deny(name,args):
        if name in ('open','os.system','subprocess.Popen','os.listdir','os.scandir') or name.startswith('socket.'):
            raise PermissionError(name)
    sys.addaudithook(deny)
    pipe.send_bytes(b'partial-1')
    while True:
        buf=pipe.recv_bytes(WIRE)
        if not buf:break
        obs=decode(buf)
        result={k:estimate(*obs,censor=k=='partial') for k in ('partial','full')}
        pipe.send_bytes(json.dumps(result,allow_nan=False).encode())
