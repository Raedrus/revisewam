"""Isolated cold-entry compatibility test with raw allowed observations only."""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
from multiprocessing import Pipe
import os
import sys
import shutil
import time
import subprocess
import random
import numpy as np
from training.revision_v2.isolation import assemble,ALLOW
from training.revision_v2.replay import camera,unpack
from training.revision_v21 import executor,opening
from training.revision_v21.invocation import WIDTH
from .contracts import Observation22,ROOT,HERE,DESIGN,check,digest,verify,publish,hashes,load
from . import temporal_validation as valid,temporal_bank_check as base
from . import optical_port_check as old,release_rollin as roll,release_ledger as ledger

REPORT=valid.REPORT
PLAN=ROOT/'plans/revision-v22-temporal-port.json'
AUTH=REPORT/'port-authority.json'
RESULT=REPORT/'port-replay.json'


def sources():
    mods={p for p in (*base.modules(),*old.sources()) if p.name not in
          ('temporal_bank_worker.py','optical_port_worker.py')}
    return sorted(mods|{HERE/(k+'.py') for k in ('temporal_control','temporal_port_worker','temporal_bridge')})


def register():
    cfg=load(PLAN)
    check(not valid.BLIND.exists() and not valid.RESULT.exists() and cfg['role']=='actor_valid'
          and cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('live','training','selection','promotion','confirmation','external')),'Scope violation')
    rows=base.cohort()
    files=[PLAN,DESIGN,base.AUTH,valid.AUTH,valid.SCHEDULE,roll.calibrate.RESULT,roll.CONTEXT,
           HERE/'temporal_port_check.py',HERE/'tests/test_temporal_control.py',HERE/'optical_port_check.py',
           HERE/'tests/test_temporal_bridge.py',*sources(),valid.fit.RESULT,valid.fit.STORE/'bundle.json',
           *(ROOT/'training/revision_v2'/name for name in ALLOW),base.WEIGHTS/'bundle.json',
           opening.folder('arrival')/'bundle.json']
    publish(AUTH,dict(sources=hashes(files),slots=[r['slot'] for r in rows],time_ns=time.time_ns(),
                     live=False,training=False,promotion=False,confirmation=False))


@contextmanager
def process():
    with TemporaryDirectory(prefix='cold-place-') as temp:
        root=Path(temp)
        assemble(root,opening.folder('arrival'))
        for p in sources():
            dst=root/p.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,dst)
        weights=base.WEIGHTS
        manifest=load(weights/'bundle.json')
        verify(weights,manifest)
        for k in manifest:
            dst=root/'weights'/k
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(weights/k,dst)
        publish(root/'weights/bundle.json',manifest)
        publish(root/'context.json',load(roll.CONTEXT)['context']['model'])
        radii=load(roll.calibrate.RESULT)['radius']
        extra=load(valid.fit.RESULT)['weights']
        verify(valid.fit.STORE,extra)
        (root/'motion').mkdir()
        for k in extra:shutil.copyfile(valid.fit.STORE/k,root/'motion'/k)
        publish(root/'motion/bundle.json',extra)
        publish(root/'radii.json',{k:dict(eligible=v['eligible'],radius=v['radius']) for k,v in radii.items()})
        publish(root/'runtime.json',{str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file()})
        key=digest(root/'runtime.json')
        a,b=Pipe()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.temporal_port_worker',
             str(b.fileno())],pass_fds=(b.fileno(),),cwd=root,
             env={**os.environ,'PYTHONPATH':str(root),'PYTHONNOUSERSITE':'1'})
        b.close()
        try:
            check(a.poll(90) and a.recv_bytes()==key.encode(),'Missing runtime identity')
            yield a,key
            a.send_bytes(b'')
            check(proc.wait(timeout=15)==0,'Worker failed')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            a.close()


def run():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    rows=base.cohort()
    book=ledger.authorize(valid.CYCLE,valid.previous(),use='screen')
    data=load(valid.RESULT)
    check(a['slots']==[r['slot'] for r in rows] and data['head']==book.head and
          data['blind']==digest(valid.BLIND) and a['time_ns']<load(valid.BLIND)['created'],
          'Assessment must be complete')
    random.Random(22715).shuffle(rows)
    results={}
    with process() as (port,key):
        for row in rows:results[row['slot']]=old.single(port,valid.STORE/row['slot'],book)
    counts={x:list(results.values()).count(x) for x in ('no_entry','denied','exact')}
    check(sum(counts.values())==42,'Incomplete cold-start assessment')
    publish(RESULT,dict(authority=digest(AUTH),runtime=key,rows=results,counts=counts,live=False,training=False,
                        assessment=digest(valid.RESULT),routing=False,performance=False,promotion=False))
    print(counts)


def main():
    if sys.argv[1]=='startup':
        with process() as (port,key):print(key)
    elif sys.argv[1]=='register':register()
    elif sys.argv[1]=='check':run()
    else:raise ValueError("Unknown mode")


if __name__=="__main__":main()
