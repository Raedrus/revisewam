"""Frozen full-fit motor adapter qualification on training sensors, without actuation."""
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import shutil
import subprocess
import sys
import time
import cv2
import torch
import numpy as np
from training.revision_v21.gate_adapter import payload
from training.revision_v2.replay import camera,unpack
from training.revision_v21 import opening,executor
from training.revision_v2.policy import models
from . import carry_choice as choice,carry_port_worker as worker
from .contracts import ROOT,HERE,load,check,hashes,verify,digest,publish,serial

t=choice.t
REPORT=ROOT/'reports/revision-v22-carry-port-20261215'
AUTH=REPORT/'authority.json'
RESULT=REPORT/'preflight.json'
ARMS=choice.ARMS


def runtime_files():
    return [p for p in t.roll.instruments.sources() if p.name not in ('handoff.py','instrument_worker.py')]+[
        HERE/'carry_range_model.py',HERE/'carry_port_worker.py']


def frozen():
    cfg=dict(candidate=load(choice.fit.MODEL),prior=load(t.roll.WEIGHTS))
    check(digest(choice.fit.MODEL)==load(choice.fit.RESULT)['model'] and
          digest(t.roll.WEIGHTS)==load(choice.fit.old.VERDICT)['model'],'Untrusted weights')
    worker.validate(cfg)
    return cfg


@contextmanager
def isolated():
    raw=serial(frozen())
    with TemporaryDirectory(prefix='rw22-carry-choice-') as tmp:
        root=Path(tmp)
        for file in runtime_files():
            dst=root/file.relative_to(ROOT)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(file,dst)
            (dst.parent/'__init__.py').touch()
        (root/'training/__init__.py').touch()
        (root/'frozen.json').write_bytes(raw)
        left,right=Pipe()
        script="import sys;sys.path.insert(0,'.');from training.revision_v22.carry_port_worker import main;main(int(sys.argv[1]))"
        proc=subprocess.Popen([sys.executable,'-I','-B','-u','-c',script,str(right.fileno())],
            pass_fds=(right.fileno(),),cwd=root,env={k:os.environ[k] for k in
            ('PATH','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS') if k in os.environ})
        right.close()
        try:
            check(left.poll(60) and left.recv_bytes()==digest(raw).encode(),'Mismatched adapter')
            def infer(wrist,workspace,history):
                wire=payload(wrist,workspace,history)
                left.send_bytes(wire)
                check(left.poll(60),'Sensor timeout')
                result=json.loads(left.recv_bytes(4096))
                check('reason' in result or set(result['arms'])==set(ARMS),'Missing response')
                return dict(sensor=digest(wire),proposals=result)
            yield infer
            left.send_bytes(b'')
            check(proc.wait(timeout=30)==0,'Invalid worker exit')
        finally:
            left.close()
            if proc.poll() is None:proc.kill();proc.wait()


def register():
    evidence=t.REPORT/'verification.json'
    receipt=load(evidence)
    verify(ROOT,receipt['artifacts'])
    check(receipt['replay'] and receipt['choice'] and not receipt['promotion'] and
          load(choice.RESULT)['summary']['necessary_screen'] and not RESULT.exists(),'No prior')
    files=[evidence,t.PLAN,t.AUTH,t.SCHEDULE,t.RESULT,choice.RESULT,choice.AUTH,choice.fit.MODEL,
           choice.fit.RESULT,t.roll.WEIGHTS,opening.folder('arrival')/'bundle.json',
           HERE/'carry_port.py',HERE/'tests/test_carry_port.py',HERE/'carry_choice.py',*runtime_files(),
           ROOT/'training/revision_v21/gate_adapter.py',ROOT/'training/revision_v21/executor.py',
           ROOT/'training/revision_v2/actuator.py']
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),identity=digest(serial(frozen())),
        purpose='Require every original and isolated proposal to match before use, including each refusal. '
                'Check all first command decodes, guarded targets and total goal limits on the unchanged practice sensors.',
        required=96,live=False,training=False,external=False,promotion=False,confirmation=False))


def reference(config,w,s,h):
    base=t.reference(w)
    if not executor.lift_ok(h[-1]):return dict(reason='invalid_lift')
    if not np.isfinite(base) or abs(base)>12:return dict(reason='range_stop')
    direct=choice.options(config['candidate'],config['prior'],w,s,h)
    if 'reason' in direct:
        return dict(base=base,arms={k:(dict(extra=[0.,0.]) if k=='anchor' else
                    dict(reason='outside_prior_support' if direct['reason']=='outside_support' and k!='previous'
                              else direct['reason'])) for k in ARMS})
    return dict(base=base,arms={k:dict(extra=p['extra']) if 'extra' in p else dict(reason=p['reason'])
                for k,p in direct['arms'].items()})


def preflight():
    verify(ROOT,load(AUTH)['sources'])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    book=t.ledger.authorize(t.CYCLE,t.previous())
    config=frozen()
    decoder=choice.audit.CarryGoal(models(opening.folder('arrival'))[1])
    cases={}
    with isolated() as service:
        for slot,src in book.sources.items():
            f=t.STORE/slot
            check(digest(f/'seal.json')==src.payload,'Changed source')
            verify(f,load(f/'seal.json'))
            info=load(f/'outcome.json')
            tick=info['boundaries']['lift']
            h=unpack(f/'motion.npz')['q'][tick-4:tick+1]
            w,s=[camera(f/('lift-'+name+'.png')) for name in ('wrist','workspace')]
            call=service(w,s,h)
            a=call['proposals']
            check(a==reference(config,w,s,h),'Isolated proposal drift')
            sample=dict(wire=call['sensor'],result=digest(serial(a)),requests={})
            if 'reason' in a:
                check(a['reason']==info['status']=='range_stop','Unexplained refusal')
                sample['stop']=a['reason']
            else:
                log=np.fromfile(f/'motor.bin',executor.LOG)[tick]
                check(log['stage']==1,'Wrong belief')
                for key,p in a['arms'].items():
                    if 'reason' in p:
                        sample['requests'][key]=p
                        continue
                    u=p['extra']
                    raw,target,code,why=choice.first_action(decoder,log['raw'],h[-1],u)
                    check(code!=2 and not (why&executor.ARM_CLAMP) and abs(a['base']+u[0])<=12 and
                          abs(u[0])<=10 and abs(u[1])<=8,'Unverified first command')
                    sample['requests'][key]=dict(extra=u,raw=digest(raw.tobytes()),target=digest(target.tobytes()))
            cases[slot]=sample
    n=sum('extra' in p for v in cases.values() for p in v['requests'].values())
    check(len(cases)==load(AUTH)['required'] and n>0,'Missing retained trajectories')
    return dict(cases=cases,commands=n,authority=digest(AUTH),head=book.head,external=False,training=False,
                live=False,qualification=False,promotion=False,confirmation=False)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['preflight']:publish(RESULT,preflight())
    elif sys.argv[1:]==['verify']:check(preflight()==load(RESULT),'Replay changed')
    else:raise ValueError('Unknown action')
