"""Offline reconstruction of motor supervision. No model fitting, simulator or scoring imports."""
import sys
from collections import Counter
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import OUT as ORIGINAL,PickupV2
from training.revision_v2.registry import scheduled
from training.revision_v2.replay import camera,unpack
from training.revision_v2.demonstrator import teacher
from training.revision_v2 import corrections as initial
from training.revision_v21 import corrections,carry_fit,opening
from training.revision_v21.contracts import OUT as OLD,REPORT as BEFORE,PARENT
from training.revision_v21.roles import schedule,ROLES
from training.revision_v21.journal import consumed
from .contracts import ROOT,REPORT,HERE,digest,serial,publish,check,load,verify,hashes
from .roles import lineage

PROOF=REPORT/'motor-training-audit.json'


def frame(folder,name):
    rec=load(folder/'seal.json')
    files=[name+'-'+k+'.png' for k in ('workspace','wrist')]
    verify(folder,{k:rec[k] for k in files})
    return tuple(camera(folder/f) for f in files)


class Playback:
    """The original demonstration function can only see the current sensors."""
    def __init__(self,folder,motion):
        self.folder=folder
        self.stage=0
        self.motion=motion
        self.q=[motion['q'][0]]
        self.views=frame(folder,'start')
        self.info={}
        self.trace=[]

    def intent(self):
        cmd=load(self.folder/'command.json')
        for k in ('tab_xyz','tab_axis','nest_xy','rack_axis'):
            check(np.allclose(self.local[k],cmd['local'][k],atol=1e-8,rtol=0),'Unreproduced RGB goal')

    def sense(self):
        return None,None,self.q[-1]

    def step(self,u):
        i=len(self.trace)
        check(self.motion['stage'][i]==self.stage and np.array_equal(u,self.motion['targets'][i]),
              f'Demonstration mismatch at {self.folder.name} {i}')
        self.trace.append(self.stage)
        self.q.append(self.motion['q'][i+1])

    def boundary(self,name):
        check(len(self.trace)==load(self.folder/'outcome.json')['boundaries'][name],'Boundary drift')
        if name=='lift':
            self.views=frame(self.folder,name)


def demonstrations(rows):
    stages=Counter()
    for r in rows:
        f=ORIGINAL/'slots'/r['slot']
        m=unpack(f/'motion.npz')
        replay=Playback(f,m)
        status=teacher(replay,PickupV2(*r['goal']))
        check(status==load(f/'outcome.json')['status'] and len(replay.trace)==sum(m['stage']!=3),
              'Incomplete teacher replay')
        stages.update(map(str,replay.trace))
    return dict(n=len(rows),commands=dict(stages),settlement_excluded=True)


def prefix(f,m):
    if 2 not in m['stage']:return []
    frame(f,'start')
    frame(f,'lift')
    try:
        return initial.teacher_prefix(f,m)[0]
    except ValueError:
        return []


def replay_initial():
    rec=load(PARENT/'fit.json')
    book={r['slot']:r for r in scheduled() if r['role']=='actor_rollin_fit'}
    n=0
    for k,h in rec['queries'].items():
        check(k in book and digest(initial.DIR/(k+'.json'))==h,'BC05 role')
        old=initial.read(book[k])
        f=ORIGINAL/'slots'/k
        check(digest(f/'motion.npz')==load(f/'seal.json')['motion.npz'],'Changed initial query sensors')
        m=unpack(f/'motion.npz')
        answer=prefix(f,m)
        check(not old and not len(answer) or old and np.array_equal(answer,old['proposed']),
              'BC05 query mismatch')
        n+=len(answer)
    return dict(slots=len(rec['queries']),commands=n)


def replay_place():
    requested=load(BEFORE/'queries.json')['answers']
    rows=schedule(ROLES[0])
    check(set(requested)=={r['slot'] for r in rows},'Correction role drift')
    n=kept=missing=0
    for r in rows:
        k=r['slot']
        file=corrections.DIR/(k+'.json')
        check(requested[k]==digest(file),'Unbound query source')
        packet=corrections.read(r,True)
        used=corrections.read(r,False)
        if not packet:
            missing+=1
            continue
        f=OLD/'slots'/k
        check(load(file)['source']==digest(f/'seal.json') and
              digest(f/'motion.npz')==load(f/'seal.json')['motion.npz'],'Altered correction')
        m=unpack(f/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        lo,hi=int(ids[0]),int(ids[-1]+1)
        labels=corrections.labels(m['q'][lo:hi+1],m['targets'][lo:hi],prefix(f,m))
        check(all(np.array_equal(v,packet[name]) for name,v in labels.items()),'Correction mismatch')
        n+=int(packet['mask'].sum())
        if used:
            check(not used['mask'][packet['phase']>=2].any() and (used['events']==-100).all(),
                  'P1 correction eligibility')
            kept+=int(used['mask'].sum())
    fit=load(BEFORE/'fit.json')
    auth=BEFORE/'fit-authority.json'
    verify(ROOT,load(auth)['sources'])
    check(fit['authority']==digest(auth) and fit['parent']==digest(PARENT/'bundle.json') and
          fit['bundle']==digest(OLD/'actors/bundle.json'),'Inconsistent P1 fit')
    members={k:r['checkpoint'] for k,r in fit['runs'].items() if r['arm']=='P1'}
    check(len(members)==3 and all(digest(OLD/'actors'/k/'place.pt')==h for k,h in members.items()),
          'Wrong PLACE ensemble')
    return dict(slots=len(rows),no_packet=missing,all_commands=n,used_by_P1=kept,
                members=members,post_opening_corrections_used_by_P1=0)


def replay_transport():
    fit=load(carry_fit.FIT)
    check(fit['authority']==digest(carry_fit.AUTH),'Wrong carry fit')
    rows=[r for r in load(carry_fit.LEDGER)['rows'] if r['role']==carry_fit.TRAIN]
    records=[]
    for row,prev in zip(rows,fit['rows'],strict=True):
        folder=carry_fit.BASE/'practice'/row['slot']
        check(consumed(folder,row,fit['authority']) and prev['slot']==folder.name and
              digest(folder/'seal.json')==prev['seal'],'Transport source')
        data=carry_fit.observe(folder)
        check(all(np.allclose(v,prev[k],rtol=0,atol=1e-8) for k,v in data.items())
              and ('error_mm' in prev)==('error_mm' in data),'Changed calibration')
        records.append(dict(group=row['group'],**data))
    delta=carry_fit.study(records)['delta_mm']['conditioned']
    base=opening.folder('arrival')
    check(np.allclose(delta,fit['delta_mm']['conditioned'],rtol=0,atol=1e-8) and
          digest(base/'bundle.json')==fit['bundles']['conditioned'],'Unbound arrival policy')
    def weights(f):
        return torch.load(f/'carry.pt',map_location='cpu',weights_only=True)
    model=weights(PARENT)
    model['endpoint'][:3,0]+=torch.as_tensor(np.array(fit['delta_mm']['conditioned'])*.001,dtype=model['endpoint'].dtype)
    actual=weights(base)
    check(set(model)==set(actual) and all(torch.equal(x,actual[k]) for k,x in model.items()),
          'Undeclared motor edit')
    return dict(slots=len(rows),measured=fit['n'],anchor=digest(base/'bundle.json'),endpoint=True)


def audit():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    check(not PROOF.exists(),'Already audited')
    files=[HERE/'motor_lineage.py',HERE/'roles.py',initial.MEASURE,ROOT/'training/rack_skills.py',
           ROOT/'training/revision_v2/demonstrator.py',ROOT/'training/revision_v2/corrections.py',
           *[ROOT/'training/revision_v21'/(k+'.py') for k in ('fit_actor','corrections','carry_fit')],
           BEFORE/'fit-authority.json',BEFORE/'fit.json',PARENT/'fit.json',carry_fit.FIT]
    expected=hashes(files)
    first=lineage()
    evidence={}
    for name,run in [('demos',lambda:demonstrations([r for r in scheduled() if r['role']=='demo_fit'])),
                     ('bc05',replay_initial),('place',replay_place),('carry',replay_transport)]:
        evidence[name]=run()
        print(name,evidence[name],flush=True)
    verify(ROOT,expected)
    publish(PROOF,dict(offline=True,scoring=False,training=False,files=expected,grasp=first,**evidence))


if __name__=='__main__':
    audit()
