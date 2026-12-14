"""Practice custody, isolated measurement and split-aware motor fit."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,os,subprocess,shutil,json,time
import numpy as np
import cv2,torch
from training.revision_v2.contracts import ROOT,load,check,verify,publish,digest
from training.revision_v2.replay import camera,unpack
from training.revision_v21 import (opening,carry_fit,carry_run,carry_score,opening_score,screen,instrument)
from training.revision_v21.carry_rgb_replay import sample,BYTES
from .common import R,D,O,AUTH,PRACTICE,SCHEDULE,HERE,bind,validated,parents
from .solver import train
from .kernel import residual

METHOD=ROOT/'plans/revision-v21-repair-method.json'
RULE=R/'fit-authority.json'
RESULT=R/'fit.json'
MODEL=O/'calibration.json'

def register():
    check(not RESULT.exists() and not MODEL.exists(),'Already fitted')
    validated(AUTH)
    bind(RULE,[AUTH,METHOD,D/'kernel.py',D/'solver.py',D/'fit.py',
           *carry_run.allowed(),HERE/'carry_run.py',HERE/'opening_score.py',HERE/'screen.py',HERE/'instrument.py'],
           weights=parents(),use='Training only from sealed new practice wrist frames and encoders.')

@contextmanager
def isolated_reader():
    with TemporaryDirectory(prefix='rw-21-optical-') as tmp:
        d=Path(tmp)
        for f in carry_run.allowed():
            t=d/f.relative_to(ROOT)
            t.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(f,t)
            check(digest(f)==digest(t),'Source drift')
            (t.parent/'__init__.py').touch()
        (d/'training/__init__.py').touch()
        code="""import sys,json
sys.path.insert(0,'.')
from training.revision_v21.carry_rgb_replay import sample,BYTES,cv2
cv2.setNumThreads(1)
def deny(event,*args):
    if event in ('open','os.listdir','os.scandir','os.system','subprocess.Popen') or event.startswith('socket.'):
        raise PermissionError(event)
sys.addaudithook(deny)
while True:
    b=sys.stdin.buffer.read(BYTES)
    if not b:break
    if len(b)!=BYTES:raise ValueError('Partial packet')
    print(json.dumps(sample(b),allow_nan=False),flush=True)
"""
        p=subprocess.Popen([sys.executable,'-I','-B','-u','-c',code],cwd=d,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,env={'PATH':os.environ['PATH'],'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        try:
            def measure(b):
                check(len(b)==BYTES,'Wrong wire')
                p.stdin.write(b)
                p.stdin.flush()
                s=p.stdout.readline()
                check(len(s)>0,'Failed isolation')
                ans=json.loads(s)
                truth=sample(b)
                check((ans is None)==(truth is None) and (ans is None or (ans[0]==truth[0]
                      and abs(ans[1]-truth[1])<1.e-7)),'Measurement not reproducible')
                return ans
            yield measure
            p.stdin.close()
            check(p.wait(timeout=30)==0,'Reader exit')
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

def arrival_bytes(f,m,info):
    t=info['boundaries'].get('arrival')
    if t is None:return None
    check(t in m['frames'] and t>=4 and m['stage'][t-1]==1,'Time mismatch')
    return camera(f/'lift-wrist.png').tobytes()+camera(f/'arrival-wrist.png').tobytes()+np.ascontiguousarray(
         m['q'][t-4:t+1],dtype='<f4').tobytes()

def from_folder(f,path,m,info,reader):
    check(not np.any(m['stage']==3) and 'settled' not in info['boundaries'] and
          not (path/'audit_only').exists(),'Forbidden feedback')
    with patch.object(opening,'BASE',path):
        a=arrival_bytes(f,m,info)
        b=opening.wire(f,True)
    row=dict(status=info['status'],request='request' in info,seal=digest(f/'seal.json'))
    for k,packet in (('arrival',a),('before',b)):
        if packet is None:continue
        row[k+'_wire']=digest(packet)
        obs=reader(packet)
        if obs is not None:
            x,y=obs
            check('x' not in row or row['x']==x,'Inconsistent exposure')
            row.update(x=x,**{k:y})
    return row

def samples(rows,key):
    out=[]
    for r in rows:
        if 'arrival' not in r or (key=='drift' and 'before' not in r):
            continue
        y=r['arrival'] if key=='arrival' else r['before']-r['arrival']
        out.append(dict(group=r['group'],x=r['x'],target=y))
    return out

def fit():
    cfg=load(METHOD)
    ctx=validated(AUTH)
    check(validated(RULE)['weights']==parents() and not RESULT.exists() and not MODEL.exists(),'Refit')
    _,base,w,_=opening_score.verify_fit()
    rows=[]
    jobs=load(SCHEDULE)['rows']
    check({p.name for p in (PRACTICE/'slots').iterdir()}=={r['slot'] for r in jobs} and
          len(jobs)==84,'Incomplete practice')
    with isolated_reader() as reader,patch.object(instrument,'OUT',PRACTICE):
        for j in jobs:
            check(j['role']=='motor_practice' and j['variant']=='arrival','Not practice')
            f=PRACTICE/'slots'/j['slot']
            m,info,cmd,crops=instrument.read(j,digest(AUTH))
            check(info['actor']==ctx['place'] and not info['engineered_control'],'Actor changed')
            log=screen.check_motor(f,m,info,cmd,crops,'P1')
            carry_score.motor_check(f,'arrival',w,base)
            rows.append(dict(slot=j['slot'],group=j['group'],decisions=len(log),**from_folder(f,PRACTICE,m,info,reader)))
    heads={}
    stats={}
    for key,minimum,distinct in [('arrival',18,9),('drift',8,4)]:
        data=samples(rows,key)
        covered={tuple(j['goal']) for j,r in zip(jobs,rows,strict=True)
                 if 'arrival' in r and (key=='arrival' or 'before' in r)}
        count=len({r['group'] for r in data})
        print(key,'optical measurements',len(data),'groups',count,'intents',len(covered),flush=True)
        if len(data)<minimum or count<distinct or len(covered)<2:
            stats[key]=dict(n=len(data),parents=count,insufficient=True)
            if key=='arrival':break
            continue
        heads[key],stats[key]=train(data,cfg['width_px'])
        print(key,stats[key]['cv'],'selected width',heads[key]['h'])
    if heads:
        publish(MODEL,heads)
    publish(RESULT,dict(practice=digest(AUTH),method=digest(RULE),n=len(rows),rows=rows,summary=stats,
          model=digest(MODEL) if heads else None,heads=list(heads),locked_ns=time.time_ns()))

if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {'register':register,'fit':fit}[sys.argv[1]]()
