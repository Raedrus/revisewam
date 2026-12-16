"""Post-lock material for ruling out explanations. No alternate decision or fitting."""
from collections import Counter
import sys
import cv2
import numpy as np
from training.revision_v2.replay import camera
from training.revision_v21 import face,face_fit,inspector_rgb as rgb
from training.revision_v22.contracts import check,digest,serial,load,publish,verify,hashes,ROOT
from . import screen as t,tables

REPORT=t.REPORT/'reviewer-diagnostic.json'


def describe(r,weights,P,ref):
    f=t.STORE/r['slot']
    check(r['seal']==digest(f/'seal.json'),'Different archive')
    verify(f,load(f/'seal.json'))
    frames=np.stack([camera(f/(part+'-'+view+'.png')) for part in ('start','settled')
                    for view in ('comparison','workspace')])
    note=load(t.BLIND/(f.name+'.json'))
    check(digest(frames.tobytes())==note['packet'] and note['answer']==r['rgb'],'Different camera packet')
    feat=rgb.descriptor(frames)
    broad,prob,*_=rgb.evaluate(feat,weights)
    broad=broad.decode()
    outlines=[face.top_outline(img,box) for img,box in zip(frames[2:],face.BOXES,strict=True)]
    pose=face.solve(outlines,P) if feat is not None else None
    decision=face.decide(broad,pose,ref)
    check(decision==r['rgb'],'Reviewer changed')
    if feat is None:why='input_quality'
    elif broad=='m':why='broad_miss'
    elif pose is None:
        why='outline_absent' if any(a is None for a in outlines) else 'joint_fit_rejected'
    elif decision=='m':why='surface_miss'
    elif decision=='s':why='accepted'
    elif broad=='u':why='broad_unknown'
    else:why='uncertainty_band'
    return dict(slot=r['slot'],layout=r['layout'],broad=broad,probability=float(prob),review=decision,
                clear=r['clear'],outlines=[a is not None for a in outlines],reason=why,
                displacement=face.displacement(pose,ref) if pose is not None else None)


def run():
    cv2.setNumThreads(1)
    s,g=tables.data()
    check(t.reviewer.verify_reviewer()==load(t.AUTH)['reviewer'],'Model drift')
    model=rgb.decode(face_fit.WEIGHTS.read_bytes())
    with np.load(face_fit.CALIB,allow_pickle=False) as z:P,ref=z['projection'],z['reference']
    details=[describe(r,model,P,ref) for r in s['records'] if r['status']=='withdrawn']
    # Join external scores after reproducing every reviewer output. No feedback channel.
    observed={r['slot']:r for r in g['rows'] if r['scored']}
    check({r['slot'] for r in details}==set(observed),'Missing scoring opportunity')
    stats={}
    for group,items in [('withdrawn',details),('clear',[r for r in details if r['clear']]),
                        ('physical_seats',[r for r in details if observed[r['slot']]['success']])]:
        stats[group]=dict(n=len(items),broad=dict(Counter(r['broad'] for r in items)),
                reasons=dict(Counter(r['reason'] for r in items)),outlines=dict(Counter(
                ''.join('1' if v else '0' for v in r['outlines']) for r in items)))
    return dict(details=details,stats=stats,sensor=digest(t.RESULT),independent=digest(t.SCORE),
            sources=hashes([t.HERE/'diagnosis.py',ROOT/'training/revision_v21/face.py',
                 ROOT/'training/revision_v21/inspector_rgb.py',face_fit.WEIGHTS,face_fit.CALIB]),
            post_hoc=True,training=False,changed_decisions=0)


if __name__=='__main__':
    value=run()
    if sys.argv[1:]==['record']:publish(REPORT,value)
    else:check(sys.argv[1:]==['verify'] and serial(value)==serial(load(REPORT)),'Changed diagnosis')
    print(value['stats'])
