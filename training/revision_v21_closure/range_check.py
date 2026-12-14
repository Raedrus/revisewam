"""Post hoc diagnosis of requested X motion only. No deployment or fitting."""
from collections import Counter
from pathlib import Path
import sys,time
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT,check,load,publish,digest,verify
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import finger_gap_m,tip_pose
from training.revision_v21 import opening,carry_fit,handoff
from .compatibility import C,M,inside,bind
from .collect import BASE
from .measure import FINAL
from .nominal import SCOPE
from .feasibility import DETAIL

REG=M/'range-authority.json'
REPORT=M/'range-diagnosis.json'

def register():
    scope=load(SCOPE)
    check(scope['n']==0 and not scope['eligible'],'Only after a negative scope decision')
    bind(REG,[C/'range_check.py',C/'compatibility.py',SCOPE,DETAIL,FINAL,opening.FIT,carry_fit.FIT],
         role='Post hoc rule-out only. Fixed candidates on identical lift images. No placement inference.',
         reason='21 guarded refusals already known at registration. Separate the prior correction from the later pre-opening increment. Check support of both fits, and the optical measurements on any known invalid end pose. No retraining, gate change, model selection or new environment trial.',
         confirmation=False)

def run():
    verify(ROOT,load(REG)['sources'])
    fit=load(opening.FIT)
    previous=load(carry_fit.FIT)
    d=load(DETAIL)
    term={r['id']:r for r in load(FINAL)['rows']}
    rows=[]
    for item in d['rows']:
        i=item['id']
        folder=BASE/'slots'/i
        seal=load(folder/'seal.json')
        names=['motion.npz','lift-wrist.png','outcome.json']
        verify(folder,{k:seal[k] for k in names})
        x=carry_fit.design(camera(folder/'lift-wrist.png'))
        vals={k:float(x@w) for k,w in fit['delta_mm'].items()}
        check(abs(vals['conditioned']-load(folder/'outcome.json')['correction_mm'])<1.e-6 and
              (abs(vals['conditioned'])>12)==(item['status']=='abstain'),'Guard reconstruction failed')
        r=dict(id=i,seal=digest(folder/'seal.json'),x=x.tolist(),goal=item['goal'],mode=item['mode'],
               offsets=vals,over={k:abs(v)>12 for k,v in vals.items()},
               opening=inside(x[1:],fit['rows']),arrival=inside(x[1:],previous['rows']))
        if item['valid'] is False:
            pose=term[i]['pose']
            q=unpack(folder/'motion.npz')['q'][term[i]['tick']]
            r['invalid_reference']=dict(distance=handoff.location(q,pose['centre_mm']),
                    gap_mm=float(finger_gap_m(q)*1000),height_mm=float(tip_pose(q)[0][2]*1000))
        rows.append(r)
    summary={}
    for mode in ['free','flat2']:
        xs=[r for r in rows if r['mode']==mode]
        stops=[r for r in xs if r['over']['conditioned']]
        summary[mode]=dict(over={k:sum(x['over'][k] for x in xs) for k in fit['delta_mm']},
             conditioned_only=sum(not x['over']['arrival'] for x in stops),
             outside_hull={k:sum(not x[k]['hull'] for x in stops) for k in ['opening','arrival']},
             outside_box={k:sum(not x[k]['box'] for x in stops) for k in ['opening','arrival']},
             stopped_request_mm=sorted(x['offsets']['conditioned'] for x in stops))
    publish(REPORT,dict(authority=digest(REG),rows=rows,summary=summary,closed_ns=time.time_ns()))
    print(summary)
    print([r['invalid_reference'] for r in rows if 'invalid_reference' in r])

if __name__=='__main__':
    cv2.setNumThreads(1)
    {'register':register,'run':run}[sys.argv[1]]()
