"""First live readback was logged, but its host-side list did not support ndarray methods."""
from dataclasses import asdict
from unittest.mock import patch
import numpy as np
import time,sys,os,traceback
from training.revision_v22.response import Logged
from training.revision_v22.registry import Source,envelope
from training.revision_v22 import journal
from .common import *
from . import live as t,stream,ledger,port

KEY='ed141e5b7124081c78d8719abe6b60ea64c3020749d5d26bc1f43a3b155f2d7f'
LOG=BASE/'logs/live-IO-1797329180.log'
RECEIPT=REPORT/'readback-recovery.json'


def canonical(row):
    value=np.asarray(row,dtype=np.float32)
    check(value.shape==(9,) and np.isfinite(value).all() and np.array_equal(value,row),
          'Lossy or malformed readback')
    return value.copy()


class FloatReadback(Logged):
    def step(self,command):
        result=super().step(command)
        self.rows[-1]=canonical(self.rows[-1])
        return result


def interrupted():
    f=t.RECORDS/KEY
    records=(f/'decisions.jsonl').read_bytes().splitlines()
    check(len(records)==2,'Unexpected command history')
    head=digest(records[-1])
    d,p=journal.read(f/'decisions.jsonl',digest(port.BUNDLE),head)
    proposal=p['data']
    u=np.fromfile(f/'issued.bin',dtype=[('stage','i1'),('target','<f4',9)])
    readback=np.fromfile(f/'readback.bin',np.float32)
    check(d['kind']=='decision' and p['kind']=='proposal' and d['tick']==p['tick']==0 and
          proposal['receipt']==digest(serial(d['data'])) and
          d['data']['arm']=='fixed' and d['data']['skill']=='GRASP' and
          d['data']['intent']==load(f/'command.json')['goal'] and
          len(u)==1 and u[0]['stage']==0 and np.array_equal(u[0]['target'],readback)
          and np.array_equal(proposal['target'],readback),'Interrupted proposal mismatch')
    return d['data'],head


def register():
    rows=t.jobs()
    check(rows[0]['slot']==KEY and set(t.RECORDS.iterdir())=={t.RECORDS/KEY}
          and not t.LOCK.exists() and not RECEIPT.exists()
          and not list((BASE/'signed-sources'/t.CYCLE2).glob('*.json')),'No recovery authority')
    f=t.RECORDS/KEY
    first,head=interrupted()
    check("AttributeError: 'list' object has no attribute 'tolist'" in LOG.read_text(errors='replace')
          and not (f/'motion.npz').exists() and not (f/'outcome.json').exists(),'Different interruption')
    pub=load(f/'started.json')
    check(pub['authority']==digest(t.AUTHORITY) and pub['slot']==KEY,'Incorrect lease')
    proof=dict(slot=KEY,bundle=digest(port.BUNDLE),authority=digest(t.AUTHORITY),log=digest(LOG),
       original=hashes([*f.iterdir(),LOG]),sources=hashes([HERE/(x+'.py') for x in
             ('recovery','partial','recovered_score','recovered_external','tests/test_recovery')]),
       charged=True,replaced=False,calls=1,writes=1,head=head,created=time.time_ns(),
       incident='Readback returned as list. One accepted target matched proposal and issued file exactly. The post-action observation and initial full joint window were not persisted. Full causal replay is unavailable for this slot.',
       remedy='Represent each hardware response as an identical float32 vector immediately after the inherited readback check. No change to model, decoder, guards, tasks, films, scoring endpoints or assignment order. Same readback adapter for the later engineering stream.',
       analysis='Charge the incomplete fixed comparator as an unsuccessful start and leave its matched contrast unavailable. Keep all other pairs. Do not invent a pose, sensor or physical label. Exclude only the absent timing record from performance profiling.')
    publish(RECEIPT,proof)
    publish(f/'interruption.json',dict(reason=digest(RECEIPT),head=head))
    publish(f/'seal.json',{x.name:digest(x) for x in f.iterdir()})
    book=ledger.open_book(t.CYCLE2,t.history())
    src=Source(KEY,'interrupted',pub['started_ns'],time.time_ns(),digest(f/'seal.json'),
         (digest(f/'start-workspace.png'),),(ledger.sketch(f/'start-workspace.png'),))
    stamp=time.time_ns()
    sig=ledger.private().sign(envelope('source',book.plan,book.head,stamp,(src,)))
    book.ingest(src,stamp,sig)
    publish(BASE/'signed-sources'/t.CYCLE2/'00000.json',dict(source=asdict(src),stamp=stamp,signature=sig.hex()))
    publish(t.BLIND/(KEY+'.json'),dict(answer='u',packet=None,slot=KEY,seal=src.payload,time=time.time_ns()))
    verify_recovery()


def verify_recovery():
    note=load(RECEIPT)
    verify(ROOT,note['sources'])
    verify(ROOT,note['original'])
    f=t.RECORDS/KEY
    verify(f,load(f/'seal.json'))
    check(note['authority']==digest(t.AUTHORITY) and note['bundle']==digest(port.BUNDLE) and
          note['charged'] and not note['replaced'] and load(f/'interruption.json')['reason']==digest(RECEIPT)
          and interrupted()[1]==note['head'],'Unbound readback amendment')


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    else:
        try:
            verify_recovery()
            with patch.object(t,'Logged',FloatReadback),patch.object(stream,'Logged',FloatReadback):
                if len(sys.argv)==2:t.worker(sys.argv[1])
                else:stream.run(*sys.argv[1:])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
