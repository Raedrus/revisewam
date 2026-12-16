"""Build one-way tensor views. The model never receives folder names, IDs or setup variables."""
import io
import sys
import time
from dataclasses import asdict
import numpy as np
import torch
import cv2
from training.revision_v2 import features
from training.revision_v2.replay import camera,unpack
from training.revision_v21.executor import LOG
from training.revision_v21.pools import Lineage,allow_fit
from training.revision_v22.contracts import Observation22
from training.revision_v22.events import Scope,SKILLS,reduce_events
from training.revision_v22 import joint_audit
from training.revision_v223 import archive as old
from training.revision_v224 import worker
from . import practice as p,sensors as s,ledger
from .common import *

REPLAY=REPORT/'practice-replay.json'
FIT_PLAN=ROOT/'plans/revision-v225-model.json'
FIT_AUTH=REPORT/'model-authority.json'
CHECKPOINT=REPORT/'models.json'
PACKETS=BASE/'packets'
TEST='B_old_valid'
ROLES=('B_old_fit','A_fit','route_fit','route_cal')
CODES=[[a.x,a.z] for a in PANEL]


def save(file,x):
    buf=io.BytesIO()
    torch.save(x,buf)
    publish(file,buf.getvalue())


def read(file):
    return torch.load(file,map_location='cpu',weights_only=True)


def record_at(f,m,name):
    t=load(f/'outcome.json')['boundaries'][name]
    q=np.vstack((m['initial'][:-1],m['q']))
    return Observation22(*[camera(f/(name+'-'+v+'.png')) for v in ('workspace','wrist')],
              q[t:t+5],m['rest'] if not t else m['targets'][t-1],int(t),int(t))


def y_from_trace(m,out):
    e=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,out),m['q'],m['targets'],
                    joint_audit.termination(out['status']),'u')
    check(e.visual=='u' and e.S.value is None,'Seating supervision prohibited')
    def scalar(v):return float(v) if v is not None else float('nan')
    ow=[scalar(e.O.value),scalar(e.W.value)]
    return dict(outcomes=s.tensor(ow),clear=float(e.O.value is True and e.W.value is True),
                admission=float(e.A.value is True),lift=float(e.L.value is True))


def support_hand(net,f,m,name='arrival'):
    o=record_at(f,m,name)
    pix=s.images(o.workspace,o.wrist)[2]
    return s.hand(pix,o.history,features.patches(net,pix[None])[0])


def placement(net,f,m,out):
    y=y_from_trace(m,out)
    if not y['admission']:return dict(admitted=False)
    # Before motion only the rectified fixture crop is kept. No setup annotations or approach logs.
    images=s.fixture(net,camera(f/'start-workspace.png'))
    r=np.fromfile(f/'motor.bin',dtype=LOG)
    mask=r['stage']==2
    check(mask.any(),'Missing actual P1 invocation')
    summary=r['raw'][mask,88:280].reshape(-1,3,64).mean((0,1))
    return dict(admitted=True,hand=support_hand(net,f,m),fixture=images,
                target=y['outcomes'],effect=s.tensor(summary))


def alternatives(service,f,m,name='start'):
    o=record_at(f,m,name)
    pix=s.images(o.workspace,o.wrist)
    patch=features.patches(service.net,pix).cpu()
    return s.encode_menu(service,o,patch,int(name=='lift'))


def pickup(service,f,m,out):
    forecasts=alternatives(service,f,m)
    ix=CODES.index(load(f/'command.json')['goal'])
    ok=out.get('arrived') is True
    return dict(menu=forecasts,chosen=ix,survived=ok,
                hand=support_hand(service.net,f,m) if ok else None,
                lift=support_hand(service.net,f,m,'lift') if ok else None,
                carry=alternatives(service,f,m,'lift') if ok else None)


def route(service,f,m,out):
    y=y_from_trace(m,out)
    active=int((m['stage']!=3).sum())
    ticks=m['frames'][m['frames']<=active]
    # No settling images in the policy. Current frame can only predict the next response.
    crop=unpack(f/'images.npz')['crops'][:len(ticks)]
    desc=[]
    for i in range(0,len(crop),10):
        views=crop[i:i+10].reshape(-1,128,128,3)
        desc.append(features.patches(service.net,views).mean((-1,-2)).reshape(-1,4,384).cpu())
    q=np.vstack((m['initial'][:-1],m['q']))
    prev=np.vstack((m['rest'],m['targets']))
    body=s.tensor(np.stack([s.body(q[t:t+5],prev[t]) for t in ticks]))
    # Supervise with actual accepted invocations, including an explicit end-of-attempt label.
    used=torch.tensor([int(m['stage'][t]) if t<active else 3 for t in ticks],dtype=torch.long)
    ix=CODES.index(load(f/'command.json')['goal'])
    command=alternatives(service,f,m)
    info={'0':command}
    if 'lift' in out['boundaries'] and (m['stage']==1).any():info['1']=alternatives(service,f,m,'lift')
    # Motion-only state targets from observed encoders. No episode length or boundary flag in a feature.
    labels=[]
    for t in ticks:
        hand_gap=float(m['q'][t,7:].sum())
        xyz=features.robot(m['q'][t])[0][:3]
        near=np.linalg.norm(xyz[:2]-np.array(s.DEST[:2]))<=.015
        held=.018<=hand_gap<=.030
        high=xyz[2]>=.075
        opened=hand_gap>=.045 and near
        stalled=t>=4 and np.abs(m['q'][t,:7]-m['q'][t-4,:7]).max()<.0001
        labels.append([held and high,near,opened,opened and high,stalled])
    return dict(chosen=ix,branch=y,menus=info,visual=torch.cat(desc),
                detail=torch.tensor(crop[:,2].copy()),body=body,used=used,
                ticks=torch.tensor(ticks),flags=s.tensor(labels),
                station=s.fixture(service.net,camera(f/'start-workspace.png')))


def index(role):
    return REPORT/('index-'+role+'.json')


def rows_for(role):
    out=[x for x in load(SCHEDULE)['rows'] if x['role']==role]
    check(role in (*ROLES,TEST) and out,'Missing role')
    return out


def archives():
    """Independent dictionary parents, admitted only under the new development authorization."""
    cfg=load(FIT_PLAN)
    check(cfg['archive']==digest(old.INDEX) and cfg['historical_dictionary']==42,'No archive permission')
    source=old.permitted()
    catalog=load(old.INDEX)
    check(catalog['authority']==digest(old.AUTH) and len(catalog['rows'])==len(source)==42,'Incomplete history')
    records=[]
    hands=[]
    for entry,desc in zip(catalog['rows'],source,strict=True):
        line=Lineage(**desc['lineage'])
        check((line.slot,line.parent,line.source)==(entry['slot'],entry['parent'],entry['seal'])
              and entry['recorded_exit']=='pickup_only','Invalid old A row')
        rec=old.STAGE/'arrival'/(line.slot+'.npz')
        check(digest(rec)==entry['packets']['arrival']['sha'],'Archive data changed')
        with np.load(rec,allow_pickle=False) as view:
            packet={k:view[k] for k in view.files}
        old.validate('arrival',packet)
        records.append(line)
        hands.append(tuple(s.tensor(packet[k]) for k in ('image','finger','patch')))
    allow_fit(records,'A_fit')
    return records,hands


def verify_fit():
    a=load(FIT_AUTH)
    verify(ROOT,a['sources'])
    check(a['plan']==digest(FIT_PLAN) and a['practice']==digest(AUTH) and
          not any(a[k] for k in ('privileged','seating','promotion','confirmation')),'Fit permission')
    return a


def get(role):
    verify_fit()
    if role==TEST:check(CHECKPOINT.exists(),'Validation remains sealed')
    manifest=load(index(role))
    check(manifest['replay']==digest(REPLAY) and manifest['role']==role
          and manifest['authority']==digest(FIT_AUTH),'Wrong bank')
    result=[]
    for r,record in zip(rows_for(role),manifest['rows'],strict=True):
        check(r['slot']==record['slot'] and r['group']==record['parent'],'Reordered role')
        f=PACKETS/role/(r['slot']+'.pt')
        check(record['sha']==digest(f),'Altered tensor')
        result.append((record,read(f)))
    return result


def build(test=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify_fit()
    check(test==CHECKPOINT.exists() and load(REPLAY)['roster']==digest(ROSTER),'Wrong phase')
    book=p.book()
    check(book.head==load(ROSTER)['head'],'Unsealed')
    service=worker.Service()
    roles=[TEST] if test else ROLES
    for role in roles:
        rows=rows_for(role)
        use='screen' if test else 'calibrate' if role=='route_cal' else 'fit'
        ledger.permit(book,role,use,[r['slot'] for r in rows])
        if index(role).exists():
            get(role)
            continue
        output=[]
        for j,r in enumerate(rows):
            slot=r['slot']
            f=STORE/slot
            src=book.sources[slot]
            check(src.payload==digest(f/'seal.json'),'Detached tensor')
            verify(f,load(f/'seal.json'))
            m=unpack(f/'motion.npz')
            out=load(f/'outcome.json')
            path=PACKETS/role/(slot+'.pt')
            if role.startswith('B_'):item=placement(service.net,f,m,out)
            elif role=='A_fit':item=pickup(service,f,m,out)
            else:item=route(service,f,m,out)
            if not path.exists():save(path,item)
            else:check(equal(item,read(path)),'Changed resumed tensor')
            output.append(dict(slot=slot,parent=r['group'],source=src.payload,role=role,
                               started=src.begun,finished=src.finished,sha=digest(path)))
            print(role,j+1,len(rows),flush=True)
        publish(index(role),dict(role=role,rows=output,replay=digest(REPLAY),
                                 authority=digest(FIT_AUTH),time=time.time_ns()))


def equal(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,torch.Tensor):return torch.allclose(a,b,rtol=0,atol=0,equal_nan=True)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b,strict=True))
    return a==b


if __name__=='__main__':build(sys.argv[1:]==['test'])
