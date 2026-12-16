"""Standalone optical inference. Exactly two images and five nine-channel encoder rows."""
import json
import sys
from multiprocessing.connection import Connection
from pathlib import Path
import cv2
from training.revision_v2.contracts import digest,check,serial
from training.revision_v21_repair.optics_worker import decode,WIRE
from .identified import prediction,CONTROLS
from .handoff import candidate,assess


def main(fd):
    cv2.setNumThreads(1)
    pipe=Connection(fd)
    payload=Path("frozen.json").read_bytes()
    config=json.loads(payload)
    check(set(config)=={'motor','radii'},'Unexpected context')
    motor=config['motor']
    if motor is not None:
        check(set(motor)=={'coefficient','support','constant','radius','endpoint'},'Unknown motor field')
    cal=config['radii']
    if cal is not None:
        check(set(cal)=={'clear','housing'} and all(set(v)=={'eligible','radius'} for v in cal.values()),
              'Unexpected metadata in calibration')
    def deny(name,args):
        if name in ('open','os.listdir','os.scandir','os.system','subprocess.Popen') or name.startswith('socket.'):
            raise PermissionError(name)
    sys.addaudithook(deny)
    pipe.send_bytes(digest(payload).encode())
    while True:
        wire=pipe.recv_bytes(WIRE+1)
        if not wire:break
        kind=wire[:1]
        w,s,h=decode(wire[1:])
        if kind==b'L':
            check(motor is not None,'No motor fit')
            result={arm:prediction(motor,w,s,h,arm) for arm in CONTROLS}
        else:
            check(kind==b'A','Unknown sensor call')
            measurement=candidate(w,s,h)
            result=dict(measurement=measurement,decision=assess(measurement,h,cal) if cal else None)
        pipe.send_bytes(serial(result))
