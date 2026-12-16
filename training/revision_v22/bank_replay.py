"""Offline consistency checks only. Never emit skill labels for learning or routing."""
from contextlib import contextmanager
from collections import Counter
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import time
import shutil
import subprocess
import numpy as np
from training.revision_v2.isolation import assemble,ALLOW
from training.revision_v2.policy import pack
from training.revision_v21.contracts import PARENT,OUT as OLD,REPORT as BEFORE
from training.revision_v21.roles import schedule,ROLES,SCHEDULE
from training.revision_v21.instrument import read,packets
from training.revision_v21.executor import LOG,guarded
from training.revision_v21.invocation import WIDTH,START,CONTINUE,SWITCH
from .contracts import ROOT,HERE,DESIGN,REPORT,load,check,digest,serial,verify,hashes,publish

PLAN=ROOT/'plans/revision-v22-bank-replay.json'
AUTH=REPORT/'bank-replay-authority.json'
PROOF=REPORT/'bank-replay.json'
PLACE=OLD/'actors'
SCREEN=BEFORE/'place-screen.json'


def modules():
    paths=[]
    for pkg,names in {
        'training/revision_v22':'__init__ motor events invocation actor_worker',
        'training/revision_v21':'__init__ actors events invocation rollout',
        'training/revision_v2':'control_data feedback state_consistency',
        'training/world_model':'__init__ models models_v2'
    }.items():
        paths.extend(ROOT/pkg/(k+'.py') for k in names.split())
    return paths


def bind():
    screen=load(SCREEN)
    check(screen['decision']['candidate']=='P1' and screen['bundle']==digest(PLACE/'bundle.json'),
          'Unbound P1')
    selected={k:v for k,v in load(PLACE/'bundle.json').items() if k.startswith('P1-')}
    check(len(selected)==3,'All members required')
    verify(PLACE,selected)
    verify(PARENT,load(PARENT/'bundle.json'))
    return selected


def register():
    cfg=load(PLAN)
    check(not AUTH.exists() and cfg['design']==digest(DESIGN) and not cfg['training']
          and not cfg['live'] and not cfg['confirmation'] and cfg['screen']==digest(SCREEN),
          'Replay only')
    row=next(r for r in schedule(ROLES[1]) if r['arm']=='P1')
    files=[PLAN,DESIGN,SCREEN,SCHEDULE,PLACE/'bundle.json',PARENT/'bundle.json',HERE/'bank_replay.py',
           *(ROOT/'training/revision_v2'/k for k in ALLOW),*modules(),
           *(ROOT/'training/revision_v21'/(k+'.py') for k in ('instrument','executor','roles')),
           *(ROOT/'sim'/(k+'_mount.py') for k in ('workspace','wrist'))]
    publish(AUTH,dict(sources=hashes(files),created_ns=time.time_ns(),members=bind(),
                     slot=row['slot'],seal=digest(OLD/'slots'/row['slot']/'seal.json')))


@contextmanager
def worker():
    with TemporaryDirectory(prefix='actor-proof22-') as tmp:
        area=Path(tmp)
        base=assemble(area,PARENT)
        for f in modules():
            out=area/f.relative_to(ROOT)
            out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,out)
        place=area/'weights'
        members=bind()
        for k in members:
            (place/k).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(PLACE/k,place/k)
        publish(place/'bundle.json',members)
        identity=digest(serial([digest(base/'bundle.json'),digest(place/'bundle.json'),'P1','baseline']))
        a,b=Pipe()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.actor_worker',
                    str(b.fileno())],cwd=area,pass_fds=(b.fileno(),),
                    env={**os.environ,'PYTHONPATH':str(area),'PYTHONNOUSERSITE':'1'})
        b.close()
        try:
            check(a.poll(90) and a.recv_bytes()==identity.encode(),'Unverified actor process')
            def invoke(p,x,mode):
                a.send_bytes(bytes([mode])+pack(p,x))
                check(a.poll(30),'No motor response')
                return np.frombuffer(a.recv_bytes(4*WIDTH),np.float32)
            yield invoke,identity
            a.send_bytes(b'')
            check(proc.wait(timeout=15)==0,'Worker exit')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            a.close()


def audit():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    check(not PROOF.exists() and bind()==auth['members'],'Wrong actor')
    r=next(r for r in schedule(ROLES[1]) if r['arm']=='P1')
    f=OLD/'slots'/r['slot']
    check(f.name==auth['slot'] and digest(f/'seal.json')==auth['seal'],'Changed source')
    record=read(r,load(SCREEN)['authority'])
    log=np.fromfile(f/'motor.bin',dtype=LOG)
    counts=Counter()
    preview=[]
    with worker() as (call,identity):
        previous=None
        for p,x,applied in packets(f,*record):
            mode=START if previous is None else CONTINUE if previous==p.stage else SWITCH
            if mode!=CONTINUE:count=0
            a=log[p.tick]
            raw=call(p,x,mode)
            width=280 if p.stage==2 else 152
            check(raw.shape==(WIDTH,) and np.array_equal(raw[:width],a['raw'][:width]) and
                  raw[-1]==a['raw'][-1],'Policy discrepancy')
            u,code,reason,count,override=guarded(p.q[-1],raw,p.stage,'P1',count)
            check(not override and np.array_equal(a['target'],u) and a['reason']==reason and
                  (not applied or np.array_equal(record[0]['targets'][p.tick],u)),'Actuator discrepancy')
            preview.append(digest(raw.tobytes()))
            previous=p.stage
            counts[str(p.stage)]+=1
    check(sum(counts.values())==len(log) and len(counts)==3,'Incomplete execution')
    verify(ROOT,auth['sources'])
    publish(PROOF,dict(authority=digest(AUTH),worker=identity,commands=dict(counts),
            equal_preview_and_original=digest(serial(preview)),routing_evidence=False,
            performance_evidence=False,live=False))
    print('Verified preview, execution, historical policy and guard',counts)


if __name__=='__main__':
    {'register':register,'audit':audit}[sys.argv[1]]()
