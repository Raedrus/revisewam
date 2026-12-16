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
from . import release_bank_check as base,release_valid as valid,release_rollin as roll,hold_stability
from .controller import pack

REPORT=hold_stability.REPORT
PLAN=ROOT/'plans/revision-v22-optical-port.json'
AUTH=REPORT/'port-authority.json'
RESULT=REPORT/'port-replay.json'


def sources():
    mods=[p for p in base.modules() if p.name not in ('release_bank_worker.py',)
          and p!=ROOT/'training/world_model/__init__.py']
    for pkg,names in {
        'revision_v22':'controller optical_control optical_port_worker contracts decision planning belief revision dynamics encoder effects handoff',
        'revision_v21':'capability bridge views foreground handoff stereo geometry',
        'revision_v21_repair':'contour'
    }.items():mods.extend(ROOT/'training'/pkg/(x+'.py') for x in names.split())
    return sorted(set(mods))


def register():
    cfg=load(PLAN)
    rows,book=base.cohort()
    check(cfg['role']=='actor_valid' and cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('live','training','selection','promotion','confirmation','external')),'No motion')
    files=[PLAN,DESIGN,base.RESULT,base.AUTH,valid.AUTH,roll.calibrate.RESULT,roll.CONTEXT,
           HERE/'optical_port_check.py',HERE/'tests/test_optical_port.py',*sources(),
           *(ROOT/'training/revision_v2'/name for name in ALLOW),base.WEIGHTS/'bundle.json',
           opening.folder('arrival')/'bundle.json']
    publish(AUTH,dict(sources=hashes(files),slots=[r['slot'] for r in rows],head=book.head,time_ns=time.time_ns(),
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
        publish(root/'radii.json',{k:dict(eligible=v['eligible'],radius=v['radius']) for k,v in radii.items()})
        publish(root/'runtime.json',{str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file()})
        key=digest(root/'runtime.json')
        a,b=Pipe()
        proc=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.optical_port_worker',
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


def single(port,f,book):
    verify(f,load(f/'seal.json'))
    check(book.sources[f.name].payload==digest(f/'seal.json'),'Source drift')
    info=load(f/'outcome.json')
    t=info['boundaries'].get('arrival')
    if t is None:return 'no_entry'
    m=unpack(f/'motion.npz')
    obs=Observation22(camera(f/'arrival-workspace.png'),camera(f/'arrival-wrist.png'),
                      m['q'][t-4:t+1].copy(),m['targets'][t-1].copy(),0,0)
    port.send_bytes(pack(obs))
    check(port.poll(60),'Worker deadline')
    result=port.recv_bytes(1+48+WIDTH*4)
    gate=load(f/'admission.json')
    if gate['decision']['admit'] is not True:
        check(result==b'N' and not (m['stage']==2).any(),'Admission disagreement')
        return 'denied'
    check(result[:1]==b'Y' and len(result)==1+48+WIDTH*4,'Missing available entry')
    parameters=np.frombuffer(result[1:49],'<f8')
    raw=np.frombuffer(result[49:],np.float32)
    log=np.fromfile(f/'motor.bin',executor.LOG)[t]
    check(np.array_equal(parameters,gate['measurement']['parameters'][:6]) and log['stage']==2 and
          np.array_equal(raw[:280],log['raw'][:280]) and raw[-1]==log['raw'][-1],
          'Optical reference or actor changed')
    target,event,reason,_,override=executor.guarded(obs.history[-1],raw,2,'P1',0)
    check(not override and reason==log['reason'] and np.array_equal(target,log['target'])
          and (event==2 or np.array_equal(target,m['targets'][t])),'Target changed')
    return 'exact'


def run():
    verify(ROOT,load(AUTH)['sources'])
    rows,book=base.cohort()
    check(load(AUTH)['head']==book.head and load(AUTH)['slots']==[r['slot'] for r in rows],'Wrong cohort')
    random.Random(22713).shuffle(rows)
    results={}
    with process() as (port,key):
        for row in rows:results[row['slot']]=single(port,valid.STORE/row['slot'],book)
    counts={x:list(results.values()).count(x) for x in ('no_entry','denied','exact')}
    check(sum(counts.values())==42 and counts['exact'] and counts['denied'],'Missing controls')
    publish(RESULT,dict(authority=digest(AUTH),runtime=key,rows=results,counts=counts,live=False,training=False,
                        routing=False,performance=False,promotion=False))
    print(counts)


if __name__=='__main__':
    if sys.argv[1]=='startup':
        with process() as (port,key):print(key)
    elif sys.argv[1]=='register':register()
    elif sys.argv[1]=='check':run()
