"""Prepare compatible historical free pickups, with one sensor file per decision time."""
from collections import Counter
from pathlib import Path
import io
import time
import sys
import torch
import cv2
import numpy as np
from training.revision_v2 import control_data,features
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v2.contracts import fingers,PickupV2,DEST
from training.revision_v21.pools import Lineage,allow_fit,Hand
from training.revision_v222 import sources as prev
from .collect import HERE,REPORT,BASE,ROOT,roles,check,verify,publish,load,digest,hashes,serial

PLAN=ROOT/'plans/revision-v223-archive-preparation.json'
AUTH=REPORT/'archive-authority.json'
INDEX=REPORT/'archive-manifest.json'
STAGE=BASE/'staged-A'
SCHEMA={'reset':{'pickup_key':(12288,),'history':(5,9),'localized_intent':(6,),'destination':(3,)},
        'hand':{'image':(3,128,128),'finger':(4,5),'patch':(16,384)}}


def permitted():
    cfg=load(PLAN)
    check(cfg['source_role']=='A_fit' and cfg['family']=='free' and cfg['draws']==[0,2,4] and
          not any(cfg['permission'].values()),'Unauthorized use')
    bank=prev.auth()['fit']
    authorized={r['slot']:r for r in load(roles.ARCHIVE)['rows'] if r['role']=='A_fit'}
    rows=[r for r in bank if r['draw'] in cfg['draws']]
    allow_fit([Lineage(**r['lineage']) for r in rows],'A_fit')
    for row in rows:
        lineage=row['lineage']
        orig=authorized[lineage['slot']]
        check(orig['group']==lineage['parent'] and orig['goal']==row['goal'] and orig['draw']==row['draw']
              and orig['mode']=='free' and orig['layout']=='tray' and orig['gap'] is None,'Different family')
    check(len(rows)==cfg['expected']==42 and len({r['lineage']['parent'] for r in rows})==3,
          'No replacement or supplemental practice')
    return rows


def validate(where,packet):
    check(where in ('reset','lift','arrival'),'Unregistered sensor time')
    spec=SCHEMA['reset' if where=='reset' else 'hand']
    check(set(packet)==set(spec) and all(type(v) is np.ndarray and v.dtype==np.float32 and
          v.shape==spec[k] and np.isfinite(v).all() for k,v in packet.items()),'Mixed sensor timing')
    if where!='reset':
        Hand(*(torch.from_numpy(packet[k])[None] for k in ('image','finger','patch')))


def register():
    check(not any(f.exists() for f in (AUTH,INDEX,STAGE)),'Already staged')
    files=[PLAN,HERE/'archive.py',HERE/'tests/test_archive.py',prev.AUTH,prev.REPORT/'eligibility.json',
           roles.ARCHIVE,roles.ACTOR/'bundle.json',ROOT/'training/revision_v22/encoder.py',
           ROOT/'training/revision_v2/features.py',ROOT/'training/revision_v2/contracts.py',
           ROOT/'training/revision_v2/control_data.py',ROOT/'training/revision_v2/sensors.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),rows=permitted(),dino=features.DINO_SHA,
                      fit=False,live=False,external=False))


@torch.no_grad()
def build(again):
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    check(auth['rows']==permitted() and auth['dino']==features.DINO_SHA and again==INDEX.exists(),
          'Scope or timing changed')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    net=features.dino()
    output=[]
    seen=set()
    parents={}
    for r in auth['rows']:
        line=r['lineage']
        key=line['slot']
        folder=roles.OLD/'slots'/key
        check(digest(folder/'seal.json')==line['source'],'Unsealed archival source')
        seal=load(folder/'seal.json')
        verify(folder,{k:seal[k] for k in ('command.json','motion.npz','images.npz','outcome.json','issued.bin')})
        cmd=load(folder/'command.json')
        status=load(folder/'outcome.json')
        m=unpack(folder/'motion.npz')
        crops=unpack(folder/'images.npz')['crops']
        sent=np.fromfile(folder/'issued.bin',dtype=[('stage','i1'),('target','<f4',9)])
        check(status['source']==cmd['source']=='actor' and status['actor']==digest(roles.ACTOR/'bundle.json')
              and not status['assistance'] and 'intervention' not in status and cmd['goal']==r['goal'] and
              np.isin(m['stage'],[0,1]).all() and np.array_equal(sent['stage'],m['stage']) and
              np.array_equal(sent['target'],m['targets']) and np.array_equal(m['initial'][-1],m['q'][0]),
              'Different actor or upstream trace')
        stamps={}
        for when in ('reset','lift','arrival'):
            name='start' if when=='reset' else when
            tick=status['boundaries'].get(name)
            if tick is None:
                check(when!='reset','Missing start')
                continue
            check(tick in m['frames'],'Exposure absent')
            views=[name+'-'+k+'.png' for k in ('workspace','wrist')]
            verify(folder,{k:seal[k] for k in views})
            ws,wr=[camera(folder/k) for k in views]
            pix=crops[np.searchsorted(m['frames'],tick)]
            check(np.array_equal(images(ws,wr),pix),'Crop differs from actor')
            if when=='reset':
                check(tick==0,'Late start')
                xy,axis=pickup_frame(ws,wr,m['q'][0])
                check(np.array_equal(xy,cmd['local']['tab_xyz']) and np.array_equal(axis,cmd['local']['tab_axis']),
                      'Nonvisual intent')
                packet=dict(pickup_key=features.patches(net,pix[:2]).flatten().cpu().numpy(),
                     history=m['initial'].copy(),localized_intent=control_data.grasp_goal(cmd['local'],PickupV2(*r['goal'])),
                     destination=np.array(DEST,np.float32))
                pair=digest(serial([seal[k] for k in views]))
                check(parents.setdefault(pair,line['parent'])==line['parent'],'Identical reset across parents')
            else:
                check(tick>=4 and m['stage'][tick-1]==int(when=='arrival'),'Boundary mismatch')
                hand=pix[2]
                packet=dict(image=np.ascontiguousarray(hand.transpose(2,0,1),dtype=np.float32)/255.,
                        finger=fingers(m['q'][tick-4:tick+1],np.arange(tick-4,tick+1),tick),
                        patch=features.patches(net,hand[None])[0].flatten(1).T.contiguous().cpu().numpy())
            validate(when,packet)
            path=STAGE/when/(key+'.npz')
            if not again and not path.exists():
                buf=io.BytesIO()
                np.savez(buf,**packet)
                publish(path,buf.getvalue())
            with np.load(path,allow_pickle=False) as reader:
                check(set(packet)==set(reader.files) and all(np.array_equal(v,reader[k]) for k,v in packet.items()),
                      'Stored sensor mismatch')
            stamps[when]=dict(tick=tick,sha=digest(path))
        check(key not in seen,'Duplicate source')
        seen.add(key)
        output.append(dict(slot=key,parent=line['parent'],seal=line['source'],packets=stamps,
                           recorded_exit=status['status']))
    counts={k:sum(k in r['packets'] for r in output) for k in ('reset','lift','arrival')}
    result=dict(authority=digest(AUTH),rows=output,coverage=counts,parents=3,exits=dict(Counter(
                r['recorded_exit'] for r in output)),trained=False,reader_applied=False,eligible=False)
    if again:check(load(INDEX)==result,'Manifest drift')
    else:publish(INDEX,result)
    print(counts,result['exits'])


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['build']:build(False)
    elif sys.argv[1:]==['verify']:build(True)
    else:raise ValueError('Unknown stage')
