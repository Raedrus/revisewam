"""Bounded comparisons with original, common-authority motor behavior through opening."""
from contextlib import ExitStack
from pathlib import Path
from multiprocessing import Pipe
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess,os,sys,shutil,traceback,time
import cv2,torch,numpy as np
from training.revision_v2.contracts import ROOT,load,check,publish,verify,digest,PickupV2
from training.revision_v2.isolation import assemble
from training.revision_v21 import opening,executor,record,carry_fit,contrast_collect
from training.revision_v21.journal import capacity,lease,claim,consumed
from training.revision_v21.recovery import wait_memory
from .common import D,HERE,R,O,OUT,PLAN,AUTH,REPORT,fg,allocate,parents,past,validated,bind
from .fit import METHOD,RULE,RESULT,MODEL
from .kernel import residual,admitted

BASE=O/'comparison'
LEDGER=R/'comparison-assignments.json'
REG=R/'comparison-authority.json'
HAND=ROOT/'plans/revision-v21-partial.json'

class LocalBroker(executor.Isolated):
    def __init__(self,d,ctx,model):
        anchor=opening.folder('arrival')
        check(digest(anchor/'bundle.json')==ctx['bundles']['arrival'] and digest(model)==ctx['model'],'Anchor drift')
        assemble(d,anchor)
        for f in [HERE/(k+'.py') for k in ('__init__','actors','motor_worker','events')]+[
             ROOT/'training/revision_v2/feedback.py',D/'__init__.py',D/'kernel.py',D/'local_worker.py']:
            dst=d/f.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(f,dst)
            check(digest(f)==digest(dst),'Worker code')
        src=OUT/'actors'
        self.identity=ctx['place']
        check(self.identity==digest(src/'bundle.json'),'PLACE drift')
        verify(src,load(src/'bundle.json'))
        for k in ['bundle.json',*load(src/'bundle.json')]:
            path=d/'weights'/k
            path.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src/k,path)
        shutil.copyfile(model,d/'calibration.json')
        self.key=digest(b''.join(f.read_bytes() for f in (anchor/'bundle.json',src/'bundle.json',model)))
        self.channel,child=Pipe()
        code="import sys;sys.path.insert(0,'.');from training.revision_v21_repair.local_worker import worker;worker(int(sys.argv[1]))"
        self.process=subprocess.Popen([sys.executable,'-I','-B','-u','-c',code,str(child.fileno())],cwd=d,
              pass_fds=(child.fileno(),),env={k:os.environ[k] for k in ('HOME','PATH','OMP_NUM_THREADS',
                            'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS') if k in os.environ})
        child.close()
        try:
            check(self.channel.poll(120) and self.channel.recv_bytes()==self.key.encode(),'Unverified policy')
        except BaseException:
            self.channel.close()
            if self.process.poll() is None:self.process.terminate()
            self.process.wait()
            raise

def local_actor(stack,ctx):
    d=Path(stack.enter_context(TemporaryDirectory(prefix='rw21-local-')))
    b=LocalBroker(d,ctx,MODEL)
    stack.callback(b.close)
    return b

class CalibratedTrace(opening.Trace):
    def boundary(self,name):
        if name!='lift' or self.model is None:
            return super().boundary(name)
        # Reuse the original capture cadence. Check the entire predicted adjustment.
        contrast_collect.Trace.boundary(self,name)
        x=carry_fit.design(self.views[1])
        added=residual(self.model,x[1:])
        total=float(x@self.delta)+added
        self.info.update(residual_mm=added,correction_mm=total)
        if not admitted(total):raise opening.RangeStop

def register():
    validated(AUTH)
    validated(RULE)
    fit=load(RESULT)
    cfg=load(METHOD)
    check(fit['model'] and fit['model']==digest(MODEL) and fit['method']==digest(RULE)
          and fit['practice']==digest(AUTH) and not cfg['confirmation'],'No fit')
    check(not (BASE/'slots').exists() and not REG.exists() and not LEDGER.exists(),'Reissue')
    rows=allocate('repair_comparison',cfg['seed'],cfg['assessment_parents'],cfg['variants'],past())
    check(len(rows)==168,'Budget')
    ctx=parents()
    pre=R/'worker-check.json'
    check(load(pre)['model']==digest(MODEL) and load(pre)['passed'],'Unverified isolation')
    files=[AUTH,RULE,PLAN,METHOD,HAND,RESULT,MODEL,D/'execute.py',D/'local_worker.py',D/'kernel.py',
           D/'common.py',D/'check_worker.py',pre,fg.CAL,fg.FIT,REPORT/'face-freeze-authority.json',
           *(HERE/(n+'.py') for n in ('gate_adapter','gate_worker','contrast_analysis','hold_reference','handoff_fit',
                                      'visibility','opening_score','foreground','screen'))]
    for f in files:check(f.is_file(),str(f))
    publish(LEDGER,dict(rows=rows,fit=digest(RESULT),method=digest(METHOD)))
    bind(REG,[LEDGER,*files],**ctx,model=digest(MODEL),n=len(rows),scope='Prefix only. No deployment.')

def worker(layout,key):
    ctx=validated(REG)
    validated(AUTH)
    validated(RULE)
    check(key==digest(REG) and all(ctx[k]==v for k,v in parents().items()),'Identity')
    cfg=opening.runtime()
    jobs=[r for r in load(LEDGER)['rows'] if r['layout']==layout]
    check(len(jobs)==84 and layout in ('IO','OI'),'Scope')
    wait_memory(14700,cfg)
    with lease(cfg),ExitStack() as stack,patch.object(record,'OUT',BASE):
        actors={v:opening.actor(stack,v,ctx) for v in ('arrival','conditioned')}
        actors['local']=local_actor(stack,ctx)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in jobs:
            f=BASE/'slots'/r['slot']
            if f.exists():
                if (f/'seal.json').exists():check(consumed(f,r,key),'Lost record')
                else:check(load(f/'started.json')['authority']==key,'Unknown charge')
                continue
            wait_memory(5100,cfg)
            capacity(cfg)
            claim(f,r,key)
            start=time.monotonic()
            initial=env.prepare(r)
            sensor=record.ResetPair(env,f,r['match'],cfg['matching'])
            tr=CalibratedTrace(sensor,f,initial,'actor',native=False)
            tr.practice=True
            v=r['variant']
            base='arrival' if v=='local' else v
            tr.model=load(MODEL) if v=='local' else None
            tr.delta=np.array(load(opening.FIT)['delta_mm'][base])
            tr.info.update(carry_bundle=ctx['bundles'][base],adapter=ctx['model'] if v=='local' else None)
            try:
                status=executor.execute(tr,PickupV2(*r['goal']),actors[v],'P1')
            except opening.StopPractice:
                status='practice_stopped'
            except opening.RangeStop:
                status='abstain'
            check(status!='withdrawn' and 3 not in tr.stages,'Unexpected placement')
            tr.finish(status)
            print('CLOSED',r['slot'],round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=='register':register()
    else:
        try:worker(*sys.argv[1:])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
