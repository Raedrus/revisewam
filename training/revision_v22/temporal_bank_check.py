"""Verify isolated candidate actor composition, counterfactual preview and original commands."""
from collections import Counter
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys
import time
import random
import numpy as np
from training.revision_v2.isolation import assemble,ALLOW
from training.revision_v2.policy import pack
from training.revision_v2.replay import unpack
from training.revision_v21 import executor,instrument,opening
from training.revision_v21.invocation import START,SWITCH,CONTINUE,WIDTH
from .contracts import HERE,ROOT,OUT,DESIGN,check,load,digest,verify,serial,hashes,publish
from . import bank_replay,temporal_validation as valid,release_rollin as roll,release_ledger as ledger
from .motor import GOAL

from . import temporal_refit as fit,release_bank_isolated as isolated

PLAN=ROOT/'plans/revision-v22-temporal-bank.json'
AUTH=valid.REPORT/'bank-authority.json'
RESULT=valid.REPORT/'bank-replay.json'
WEIGHTS=valid.coverage.s.old.components()[0]


def modules():
    return [p for p in isolated.selected() if p.name!='release_bank_worker.py']+[
        HERE/(name+'.py') for name in ('temporal_bank','temporal_policy','motion_readout','temporal_bank_worker')]


def cohort():
    rows=[r for r in valid.jobs() if r['policy']=='temporal']
    check(len(rows)==42,'Missing temporal assignments')
    return rows


def register():
    cfg=load(PLAN)
    check(not valid.BLIND.exists() and not valid.RESULT.exists() and cfg['design']==digest(DESIGN)
          and cfg['role']=='actor_valid' and not any(cfg[k] for k in
          ('live','training','promotion','confirmation','external')),'Unauthorized or late')
    rows=cohort()
    sources=[PLAN,DESIGN,valid.AUTH,valid.SCHEDULE,fit.RESULT,fit.PARITY,roll.CONTEXT,
             WEIGHTS/'bundle.json',fit.STORE/'bundle.json',opening.folder('arrival')/'bundle.json',
             HERE/'temporal_bank_check.py',HERE/'tests/test_temporal_bank.py',*modules(),
             *(ROOT/'training/revision_v2'/n for n in ALLOW)]
    publish(AUTH,dict(time_ns=time.time_ns(),sources=hashes(sources),slots=[r['slot'] for r in rows],
                    training=False,confirmation=False,live=False))


@contextmanager
def worker():
    with TemporaryDirectory(prefix='release-bank-') as tmp:
        root=Path(tmp)
        assemble(root,opening.folder('arrival'))
        for p in modules():
            target=root/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
        manifest=load(WEIGHTS/'bundle.json')
        check(manifest==valid.coverage.s.old.components()[1],'Candidate swapped')
        verify(WEIGHTS,manifest)
        for item in manifest:
            dst=root/'weights'/item
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(WEIGHTS/item,dst)
        publish(root/'weights/bundle.json',manifest)
        publish(root/'context.json',load(roll.CONTEXT)['context']['model'])
        extra=load(fit.RESULT)['weights']
        verify(fit.STORE,extra)
        (root/'motion').mkdir()
        for name in extra:shutil.copyfile(fit.STORE/name,root/'motion'/name)
        publish(root/'motion/bundle.json',extra)
        publish(root/'runtime.json',{str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file()})
        key=digest(root/'runtime.json')
        a,b=Pipe()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.temporal_bank_worker',
                              str(b.fileno())],pass_fds=(b.fileno(),),cwd=root,
                              env={**os.environ,'PYTHONPATH':str(root),'PYTHONNOUSERSITE':'1'})
        b.close()
        try:
            check(a.poll(90) and a.recv_bytes()==key.encode(),'Runtime identity')
            yield a,key
            a.send_bytes(b'')
            check(proc.wait(timeout=15)==0,'Worker exit')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            a.close()


def audit():
    verify(ROOT,load(AUTH)['sources'])
    rows=cohort()
    book=ledger.authorize(valid.CYCLE,valid.previous(),use='screen')
    check(load(valid.RESULT)['head']==book.head and load(valid.RESULT)['blind']==digest(valid.BLIND),
          'Assessment not locked')
    check(load(AUTH)['slots']==[r['slot'] for r in rows],'Panel drift')
    random.Random(220813).shuffle(rows)
    counts=Counter()
    numerical=Counter()
    largest=np.zeros(2)
    with worker() as (port,key):
        for ix,row in enumerate(rows):
            f=valid.STORE/row['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Source substitution')
            verify(f,load(f/'seal.json'))
            info=load(f/'outcome.json')
            cmd=load(f/'command.json')
            m=unpack(f/'motion.npz')
            crops=unpack(f/'images.npz')['crops']
            raw=np.fromfile(f/'motor.bin',executor.LOG)
            written=np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)
            check(np.array_equal(written,m['targets']),'Incorrect write')
            port.send_bytes(b'NEW')
            check(port.poll(10) and port.recv_bytes()==b'OK','No fresh bank')
            old=None
            for (p,x,on),r in zip(instrument.packets(f,m,info,cmd,crops),raw,strict=True):
                mode=START if old is None else CONTINUE if old==p.stage else SWITCH
                if mode!=CONTINUE:prior=0
                extra=info['requested_extra'] if p.stage==1 else (0.,0.)
                wire=bytes([mode])+GOAL.pack(*extra)+pack(p,x)
                if p.stage==2 and mode!=CONTINUE:
                    gate=load(f/'admission.json')
                    check(gate['tick']==p.tick and gate['decision']['admit'] is True,'Different handoff')
                    wire+=np.asarray(gate['measurement']['parameters'][:6],'<f8').tobytes()
                port.send_bytes(wire)
                check(port.poll(30),'Worker timeout')
                y=np.frombuffer(port.recv_bytes(4*(WIDTH+10)),np.float32)
                check(y.shape==(WIDTH+10,),'Truncated response')
                result,alt=y[:WIDTH],y[WIDTH:]
                n=280 if p.stage==2 else 152
                check(np.array_equal(result[:n],r['raw'][:n]) and result[-1]==r['raw'][-1],
                      f'Decoder mismatch {f.name} {p.tick}')
                u,code,reason,prior,override=executor.guarded(p.q[-1],result,p.stage,'P1',prior)
                check(not override and reason==r['reason'] and np.array_equal(u,r['target'])
                      and (not on or np.array_equal(written[p.tick],u)),'Different command')
                err=abs(alt[:9]-u)
                largest=np.maximum(largest,[err[:7].max(),err[7:].max()])
                numerical['arm']+=int(err[:7].max()>1.e-4)
                numerical['finger']+=int(err[7:].max()>2.e-5)
                numerical['event']+=int(code!=alt[-1])
                counts[str(p.stage)]+=1
                old=p.stage
            print('BANK',ix+1,sum(counts.values()),flush=True)
    verify(ROOT,load(AUTH)['sources'])
    publish(RESULT,dict(authority=digest(AUTH),assessment=digest(valid.RESULT),runtime=key,commands=dict(counts),starts=len(rows),
            largest_delta=largest.tolist(),numerical_disagreements=dict(numerical),
            numerical_pass=not any(numerical.values()),live=False,selection=False,routing_evidence=False))
    print(counts,largest,numerical,flush=True)


if __name__=='__main__':
    {'register':register,'audit':audit}[sys.argv[1]]()
