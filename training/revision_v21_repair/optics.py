"""Precommitted calibration and isolated optical predictions. Withheld RGB is unavailable here."""
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,subprocess,os,shutil,time,json
import cv2,torch,numpy as np
from training.revision_v2.contracts import ROOT,check,publish,load,verify,digest
from training.revision_v2.replay import camera,unpack
from training.revision_v21 import (gate_adapter,carry_run,instrument,screen,opening_score,
    carry_score,handoff,handoff_fit,foreground_study as fg)
from training.revision_v21.visibility import observed_hold
from training.revision_v21.journal import consumed
from training.revision_v2.features import dino
from training.revision_v21_closure.measure import details
from .views import cases
from .common import D,HERE,AUTH,O,R,bind,validated,parents
from .calibrate_capture import JOBS,CAL,LOCK,HAND
from .execute import BASE,LEDGER,REG

PLAN=ROOT/'plans/revision-v21-repair-readout.json'
RULE=R/'optics-authority.json'
FIT=R/'optical-uncertainty.json'
PRED=R/'optical-predictions.json'
ARMS=('partial','full')

def sources():
    return [*carry_run.allowed(),D/'optics_worker.py',D/'contour.py']

def register():
    check(not FIT.exists() and not PRED.exists(),'Late rule')
    validated(LOCK)
    validated(REG)
    bind(RULE,[HAND,PLAN,LOCK,REG,D/'views.py',D/'optics.py',*sources(),*gate_adapter.files(),
            HERE/'gate_adapter.py',HERE/'handoff_fit.py',HERE/'foreground_study.py',
            ROOT/'training/revision_v21_closure/measure.py',fg.CAL,fg.FIT,
            *(fg.BUNDLE/k for k in load(fg.FIT)['models'])],scope='Measurement only',dispatch=False)

@contextmanager
def isolated():
    with TemporaryDirectory(prefix='rw21-geometry-') as tmp:
        d=Path(tmp)
        for f in sources():
            t=d/f.relative_to(ROOT)
            t.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,t)
            check(digest(t)==digest(f),'Wrong worker')
            (t.parent/'__init__.py').touch()
        (d/'training/__init__.py').touch()
        a,b=Pipe()
        code="import sys;sys.path.insert(0,'.');from training.revision_v21_repair.optics_worker import main;main(int(sys.argv[1]))"
        p=subprocess.Popen([sys.executable,'-I','-B','-c',code,str(b.fileno())],cwd=d,pass_fds=(b.fileno(),),
            env={k:os.environ[k] for k in ('PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS') if k in os.environ})
        b.close()
        try:
            check(a.poll(60) and a.recv_bytes()==b'partial-1','Worker not ready')
            def run(obs):
                data=gate_adapter.payload(*obs)
                a.send_bytes(data)
                check(a.poll(30),'Timed out')
                return json.loads(a.recv_bytes(100000))
            yield run
            a.send_bytes(b'')
            check(p.wait(timeout=20)==0,'Worker exit')
        finally:
            a.close()
            if p.poll() is None:
                p.kill()
                p.wait()

def packet(f):
    info=load(f/'outcome.json')
    t=info['boundaries'].get('arrival')
    if t is None:return None
    m=unpack(f/'motion.npz')
    check(t in m['frames'] and t>=4 and m['stage'][t-1]==1,'Invalid timestamp')
    return (camera(f/'arrival-wrist.png'),camera(f/'arrival-workspace.png'),m['q'][t-4:t+1])

def margins(items):
    out={}
    for arm in ARMS:
        scores={}
        for r in items:
            for k in r.get('errors',{}):
                e=r['errors'][k].get(arm)
                if e is not None:
                    scores[r['group']]=max(scores.get(r['group'],0.),e)
        v=float(np.quantile(list(scores.values()),.9,method='higher')) if len(scores)>=3 else None
        out[arm]=dict(parents=scores,radius=v)
    return out

def calibrate():
    validated(RULE)
    validated(AUTH)
    validated(LOCK)
    check(not PRED.exists() and not FIT.exists(),'Cannot update')
    ctx,fit,weights,_=opening_score.verify_fit()
    rows=[]
    with isolated() as query,patch.object(instrument,'OUT',CAL):
        for job in load(JOBS)['rows']:
            f=CAL/'slots'/job['slot']
            m,info,cmd,crops=instrument.read(job,digest(LOCK))
            check(info['actor']==ctx['place'] and (m['stage']<2).all(),'Wrong skill')
            log=screen.check_motor(f,m,info,cmd,crops,'P1')
            carry_score.motor_check(f,'arrival',weights,fit)
            r=dict(id=job['slot'],group=job['group'],seal=digest(f/'seal.json'),n=len(log),errors={})
            obs=packet(f)
            base=observed_hold(*obs) if obs else None
            if base:
                for mode,x in cases(obs):
                    if mode=='blackout':continue
                    values=query(x)
                    r['errors'][mode]={k:float(np.linalg.norm(np.array(z['center'])-base.parameters[:3])) if
                         'center' in z else None for k,z in values.items()}
            rows.append(r)
    check(len(rows)==len({r['id'] for r in rows})==28,'Cohort')
    margin=margins(rows)
    publish(FIT,dict(rule=digest(RULE),rows=rows,margin=margin,locked_ns=time.time_ns()))
    print('Sensor uncertainty',margin)

def admission(z,q,radius):
    if 'center' not in z or radius is None:return None
    distance=handoff.location(q,z['center'])
    if distance+radius<=10.:return handoff.gate(q,distance)
    if distance-radius>10.:return False
    return None

def predict():
    validated(RULE)
    validated(REG)
    validated(AUTH)
    parents()
    fit=load(FIT)
    check(fit['rule']==digest(RULE) and fit['margin']==margins(fit['rows']) and not PRED.exists(),'Wrong margin')
    jobs=[r for r in load(LEDGER)['rows'] if r['variant']=='arrival']
    check(len(jobs)==56 and not {x['group'] for x in jobs}&{x['group'] for x in fit['rows']},'Sensor overlap')
    net=dino()
    rows=[]
    with isolated() as geo,gate_adapter.isolated() as original:
        for j in sorted(jobs,key=lambda r:r['slot']):
            f=BASE/'slots'/j['slot']
            check(consumed(f,j,digest(REG)),'Missing test')
            r=dict(id=j['slot'],seal=digest(f/'seal.json'),cases={})
            obs=packet(f)
            if obs:
                for mode,x in cases(obs):
                    gh=geo(x)
                    reply=original(*x)
                    check(reply['packet']==digest(gate_adapter.payload(*x)),'Different sensors')
                    h2=details(x,reply,net)
                    for k in ARMS:
                        gh[k]['accepted']=admission(gh[k],x[-1][-1],fit['margin'][k]['radius'])
                    r['cases'][mode]=dict(**gh,H2=h2,packet=reply['packet'])
            rows.append(r)
            if len(rows)%8==0:print('Sensor comparisons locked in memory',len(rows),flush=True)
    publish(PRED,dict(rule=digest(RULE),calibration=digest(FIT),rows=rows,locked_ns=time.time_ns()))

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    {'register':register,'calibrate':calibrate,'predict':predict}[sys.argv[1]]()
