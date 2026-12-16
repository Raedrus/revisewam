"""Reconstruction and historical consistency only. Cannot qualify a new task population."""
from collections import Counter
import io
import time
import sys
import cv2
import numpy as np
from training.revision_v21.contracts import OUT as OLD,REPORT as PREVIOUS
from training.revision_v21 import face_fit,face,inspector_fit
from .contracts import ROOT,DESIGN,HERE,REPORT,load,digest,verify,check,hashes,publish
from .reviewer import clean,verify_reviewer,IDENTITY,FREEZE

PLAN=ROOT/'plans/revision-v22-review-replay.json'
AUTH=REPORT/'review-replay-authority.json'
RESULT=REPORT/'review-replay.json'
ROLES={'face_stage':(48,48),'face_resolution':(64,64),'face_live':(64,60)}


def register():
    cfg=load(PLAN)
    check(not AUTH.exists() and cfg['freeze']==IDENTITY and cfg['design']==digest(DESIGN) and
          not any(cfg[x] for x in ('training','live','confirmation','external','promotion')),
          'Only replay is permitted')
    files=[PLAN,DESIGN,FREEZE,HERE/'reviewer.py',HERE/'reviewer_replay.py',HERE/'tests/test_reviewer.py',
           PREVIOUS/'face-assignments.json',PREVIOUS/'reference-check.json',face_fit.BLIND.parent/'primary.json']
    for name in ROLES:
        files.extend(PREVIOUS/(name+'-'+x+'.json') for x in ('predictions','authority'))
    publish(AUTH,dict(sources=hashes(files),worker=verify_reviewer(),created_ns=time.time_ns()))


def reconstruct():
    # Rebuild only the visual classifier with the original anonymous votes.
    # build() calls train(vec,labels); it has no auxiliary target argument.
    w,P,z,sources=face_fit.build()
    fit=load(face_fit.FIT)
    check(digest(w)==fit['visual_sha'] and sources==fit['rows'],'Fit did not reproduce')
    anchor=[float(np.median(z[:,2])),float(np.median(z[:,7]-z[:,6]))]
    guard=max(.1,float(np.quantile([face.displacement(p,anchor) for p in z],.90,method='higher')))
    payload=io.BytesIO()
    np.savez(payload,projection=P,reference=np.array(anchor+[guard]))
    check(digest(payload.getvalue())==fit['value_sha'],'Changed optical reference')
    return dict(visual=digest(w),optical=digest(payload.getvalue()),sources=len(sources),positive=len(z))


def run():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    check(auth['worker']==verify_reviewer() and not RESULT.exists(),'Wrong frozen reviewer')
    reconstruction=reconstruct()
    seen={r['seal'] for r in load(face_fit.FIT)['rows']}
    records={}
    with clean() as predict:
        for role,(assigned,available) in ROLES.items():
            current=load(PREVIOUS/(role+'-predictions.json'))
            attempts={r['id']:r['seal'] for r in current['attempts']}
            check(len(attempts)==len(current['attempts'])==assigned and
                  len({r['id'] for r in current['rows']})==len(current['rows'])==available and
                  not set(attempts.values()).intersection(seen) and current['freeze']==IDENTITY and
                  current['authority']==digest(PREVIOUS/(role+'-authority.json')),'Changed replay panel')
            seen.update(attempts.values())
            counter=Counter()
            locked=[]
            for r in current['rows']:
                check(attempts[r['id']]==r['seal'],'Uncharged call')
                folder=OLD/'face'/('slots' if role=='face_live' else 'pairs')/r['id']
                answer=predict(inspector_fit.pixels(folder,r))
                check(answer.instrument==auth['worker'] and answer.answer==r['face'],'Reviewer disagreement')
                counter[answer.answer]+=1
                locked.append([r['seal'],answer.pixels,answer.answer])
            records[role]=dict(assigned=assigned,exact=len(locked),unavailable=assigned-available,
                               counts=dict(counter),calls=locked)
            print(role,assigned,available,dict(counter),flush=True)
    verify(ROOT,auth['sources'])
    publish(RESULT,dict(authority=digest(AUTH),instrument=auth['worker'],panels=records,
                       rebuild=reconstruction,replay_only=True,qualification=False,external=False))


if __name__=='__main__':
    cv2.setNumThreads(1)
    {'register':register,'run':run}[sys.argv[1]]()
