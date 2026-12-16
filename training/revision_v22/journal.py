"""Durable decisions, proposals and actuator writes. Preserve incomplete prefixes."""
import json
import os
import time
import numpy as np
from training.revision_v2.sensors import pickup_frame
from .contracts import PANEL, check, digest, serial


def verify_choice(o, row, first=None):
    check(row['packet']==o.key() and row['tick']==o.tick and row['exposure']==o.exposure,
          'Stale decision')
    if first is not None:
        check(row['result']=='CONTINUE' and row['selected']=='GRASP' and
              all(row[k]==first[k] for k in ('pick','intent','goal')), 'Goal changed mid-invocation')
        return
    check(o.tick==0 and row['panel']==[[a.x,a.z] for a in PANEL] and
          row['options']==['GRASP']*7+['CARRY','PLACE'], 'Different authority')
    usable=[]
    for i,(reason,value) in enumerate(zip(row['rejected'],row['scores'],strict=True)):
        if reason is None:
            check(isinstance(value,float) and 0<=value<=1, 'Non-probability')
            if value>0:
                usable.append(i)
        else:
            check(isinstance(reason,str) and value is None,'Masked score')
    check(len(row['scores'])==len(row['options']), 'Incomplete menu')
    if not usable:
        check(row['pick'] is row['intent'] is None and row['result']=='ABSTAIN', 'Missing abstention')
        return
    k=max(usable,key=row['scores'].__getitem__)
    check(row['pick']==k and row['result']==row['options'][k], 'Substituted winner')
    if row['result']!='GRASP':
        return
    x,z=row['panel'][k]
    check(row['intent']==[x,z], 'Substituted offset or height')
    center,axis=pickup_frame(o.workspace,o.wrist,o.history[-1])
    check(np.array_equal(center,row['center']) and np.array_equal(axis,row['axis']), 'Wrong exposure')
    expected=np.array([center[0]+axis[0]*x*.001,center[1]+axis[1]*x*.001,z*.001,
                       np.arctan2(axis[1],axis[0]),(x-10)/22,(z-15)/2],np.float32)
    check(row['goal']==expected.tolist(),'Actor goal differs from selected pose')


class Journal:
    def __init__(self,path,registration):
        self.file=path.open('xb',buffering=0)
        self.head=registration
        self.seq=0

    def append(self,kind,tick,payload):
        rec=dict(seq=self.seq,prev=self.head,kind=kind,tick=tick,ns=time.monotonic_ns(),data=payload)
        blob=serial(rec)
        check(self.file.write(blob+b'\n')==len(blob)+1,'Journal short write')
        os.fsync(self.file.fileno())
        self.head=digest(blob)
        self.seq+=1

    def close(self):
        self.file.close()


def read(path,registration,head):
    records=[]
    before=registration
    for i,line in enumerate(path.read_bytes().splitlines()):
        rec=json.loads(line)
        check(rec['seq']==i and rec['prev']==before and serial(rec)==line and
              (not i or records[-1]['ns']<=rec['ns']), 'Broken receipt chain')
        before=digest(line)
        records.append(rec)
    check(before==head,'Truncated journal')
    return records
