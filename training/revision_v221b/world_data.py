"""Read only the eligible legacy rack-free archive. Derive aligned local response windows."""
from dataclasses import asdict
import io
import sys
import time
import numpy as np
import cv2
import torch
from training.revision_v2 import features,control_data
from training.revision_v2.dataset import RECORD,timeline
from training.revision_v2.contracts import DEST,PickupV2
from training.revision_v2.feedback import lift_ok
from training.revision_v2.handoff import arrival
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame
from training.revision_v2.policy import models
from training.revision_v21.pools import Lineage,allow_fit,verify_split
from training.revision_v22 import roles
from training.revision_v22.contracts import ROOT,DESIGN,check,load,digest,hashes,serial,verify,publish
from pathlib import Path

HERE=Path(__file__).resolve().parent
PLAN=ROOT/'plans/revision-v221b-world.json'
REPORT=ROOT/'reports/revision-v221b-world-20261215'
BASE=ROOT/'outputs/revision-v221b-world-20261215'
AUTH=REPORT/'motion-authority.json'
CACHE=BASE/'packets'
PACKETS=REPORT/'motion-packets.json'
TRAIN=REPORT/'motion-fit.json'
RESULT=REPORT/'motion-diagnostic.json'
WEIGHTS=BASE/'weights'


def assignment(cfg):
    check(cfg['role']=='A_fit' and cfg['train_draws']==list(range(6)) and
          cfg['diagnostic_draws']==[6,7] and cfg['assigned']==112 and
          cfg['actor']==digest(roles.ACTOR/'bundle.json') and cfg['archive']==digest(roles.ARCHIVE)
          and not any(cfg[k] for k in ('confirmation','live','external')),'Forbidden archive scope')
    index={r['slot']:r['draw'] for r in load(roles.ARCHIVE)['rows'] if r['role']=='A_fit'}
    sources=roles.fit_sources()
    entries=[]
    for f,parent,goal,seal in sources:
        first=load(f/'started.json')
        info=load(f/'outcome.json')
        check(info['actor']==cfg['actor'] and not info['assistance'] and 'intervention' not in info,
              'Off-policy or privileged source')
        lineage=Lineage(f.name,parent,'A_fit',first['started'],info['finished'],seal)
        entries.append(dict(lineage=asdict(lineage),draw=index[f.name],goal=[goal.x,goal.z]))
    allow_fit([Lineage(**r['lineage']) for r in entries],'A_fit')
    check(len(entries)==112 and len(set(r['lineage']['parent'] for r in entries))==8 and
          all(len({r['lineage']['parent'] for r in entries if r['draw']==g})==1 for g in range(8)),
          'Split mismatch')
    return entries


def register():
    check(not any(p.exists() for p in (AUTH,CACHE,PACKETS,TRAIN,RESULT,WEIGHTS)),'Already registered')
    rows=assignment(load(PLAN))
    files=[PLAN,DESIGN,HERE/'world_data.py',HERE/'world_train.py',HERE/'tests/test_world.py',
           roles.ARCHIVE,roles.INDEX,roles.ACTOR/'bundle.json',ROOT/'training/world_model/models_v2.py']
    for module,parts in [('revision_v2','contracts policy actors actuator features control_data feedback sensors dataset replay state_consistency handoff'),
                         ('revision_v21','rollout effects math_mode pools bridge'),
                         ('revision_v22','dynamics roles contracts')]:
        files.extend(ROOT/'training'/module/(name+'.py') for name in parts.split())
    publish(AUTH,dict(rows=rows,sources=hashes(files),dino=features.DINO_SHA,created=time.time_ns(),
                training_only=True,external=False,live=False))


def verify_enrollment():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    check(a['dino']==features.DINO_SHA and a['rows']==assignment(load(PLAN)),'Changed enrollment')
    return a['rows']


def packet(row,actors,net):
    item=Lineage(**row['lineage'])
    f=roles.OLD/'slots'/item.slot
    check(item.role=='A_fit' and digest(f/'seal.json')==item.source,'Detached training sensor')
    seal=load(f/'seal.json')
    verify(f,{k:seal[k] for k in ('motion.npz','policy.bin','images.npz','issued.bin',
            'start-workspace.png','start-wrist.png','command.json','outcome.json')})
    m=unpack(f/'motion.npz')
    cmd=load(f/'command.json')
    log=np.fromfile(f/'policy.bin',RECORD)
    issued=np.fromfile(f/'issued.bin',dtype=[('stage','i1'),('target','<f4',9)])
    check(np.array_equal(issued['stage'],m['stage']) and np.array_equal(issued['target'],m['targets'])
          and len(m['q'])==len(log)+1==len(issued)+1 and np.isin(m['stage'],[0,1]).all()
          and cmd['source']=='actor' and cmd['goal']==row['goal'],'Invalid command history')
    pos,axis=pickup_frame(camera(f/'start-workspace.png'),camera(f/'start-wrist.png'),m['initial'][-1])
    check(np.array_equal(cmd['local']['tab_xyz'],pos) and np.array_equal(cmd['local']['tab_axis'],axis),
          'Nonvisual target')
    crops=unpack(f/'images.npz')['crops']
    arrays={}
    for j,actor in enumerate(actors):
        if j not in m['stage']:continue
        lo,hi,idx,age,hist,prior=control_data.align(m,j)
        goal=control_data.grasp_goal(cmd['local'],PickupV2(*cmd['goal'])) if not j else np.array(DEST,np.float32)
        aligned=timeline(m,log,j,goal)
        check(np.array_equal(aligned['x'][:,-1],age),'Causal camera clock')
        raw=log['values'][lo:hi,:8]
        severe=(np.max(abs(hist[:,-1,:7]+raw[:,:7]-aligned['u'][:,:7]),1)>.010)|(
            abs(raw[:,7]-aligned['u'][:,7])>.005)
        count=np.zeros(len(severe),np.int64)
        for i in range(1,len(severe)):count[i]=count[i-1]+1 if severe[i-1] else 0
        indices,where=np.unique(idx,return_inverse=True)
        desc,spatial=features.vision(net,control_data.views(j,crops[indices]))
        with torch.no_grad():
            v=actor.encode_vision(torch.from_numpy(desc).cuda(),torch.from_numpy(spatial).cuda()).cpu().numpy()
        boundary=load(f/'outcome.json')['boundaries'].get(('lift','arrival')[j])
        flag=2
        if boundary is not None:
            check(boundary==hi and aligned['e'][-1]==1,'Unbound completion')
            if j:
                verify(f,{'arrival-wrist.png':seal['arrival-wrist.png']})
                observed=arrival(camera(f/'arrival-wrist.png'),m['q'][hi])
            else:observed=lift_ok(m['q'][hi])
            flag=-1 if observed is None else (1 if observed else 2)
        label=np.zeros(hi-lo,np.int64)
        label[-1]=flag
        entry=aligned['x'][:,56:64]
        check(np.allclose(entry,entry[:1],rtol=0,atol=1e-6),'Invocation context drift')
        view=v[where]
        check(np.array_equal(view[1:][age[1:]>0],view[:-1][age[1:]>0]),'Cached frame changed')
        fields=dict(actor=aligned['x'][:,:64],history=hist,previous=prior,age=age,phase=np.arange(lo,hi)%3,
                    visual=view,goal=aligned['goal'],severe=count,issued=aligned['u'],post=aligned['q1'],
                    event=aligned['e'],outcome=label)
        for k,value in fields.items():arrays[str(j)+k]=np.ascontiguousarray(value)
    return arrays


def prepare():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    rows=verify_enrollment()
    actors=models(roles.ACTOR)[:2]
    net=features.dino()
    data={}
    for i,row in enumerate(rows):
        key=row['lineage']['slot']
        dest=CACHE/(key+'.npz')
        if not dest.exists():
            q=packet(row,actors,net)
            buf=io.BytesIO()
            np.savez(buf,**q,provenance=np.array(digest(serial([row,digest(AUTH)]))))
            publish(dest,buf.getvalue())
        with np.load(dest,allow_pickle=False) as pack:
            check(str(pack['provenance'])==digest(serial([row,digest(AUTH)])),'Wrong packet')
            data[key]=dict(sha=digest(dest),lengths=[len(pack[str(j)+'history']) if str(j)+'history' in pack else 0
                                                  for j in (0,1)])
        print('PACKET',i+1,flush=True)
    publish(PACKETS,dict(archive=digest(AUTH),rows=data,created=time.time_ns(),placement=False))


if __name__=='__main__':{'register':register,'prepare':prepare}[sys.argv[1]]()
