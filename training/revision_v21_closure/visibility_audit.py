"""Explain the archived A1 abstentions. Never use inferred eligibility to alter a call."""
from collections import Counter
from pathlib import Path
import cv2,sys,time
import numpy as np
from training.revision_v2.contracts import ROOT,check,digest,load,publish,verify
from training.revision_v2.replay import camera,unpack
from training.revision_v21 import foreground
from training.revision_v21.hold_reference import visible_hull, Unseen
from training.revision_v21.contracts import OUT,HERE
from .compatibility import bind,C,M,REG,LOCK,RESULT,Q

REG_VIS=M/'A1-visibility-authority.json'
FINAL_VIS=M/'A1-visibility.json'

def register():
    bind(REG_VIS,[REG,LOCK,RESULT,Q,C/'visibility_audit.py',HERE/'foreground.py',HERE/'hold_reference.py'],
         reason='Post hoc localization of A1 H2 abstentions. No reclassification, no alternative cutoffs.',
         rule='Only cached terminal RGB and joint measurements. Compare actual foreground health and first wrist-hull exclusion in the independent checker. Report common missingness and all prior positive exposures. No seating grade, testing or new motor selection.',
         confirmation=False)

def run():
    verify(ROOT,load(REG_VIS)['sources'])
    table={r['slot']:r for r in load(Q)['rows'] if r['role']=='actor_qualify'}
    rows=[]
    for r in load(LOCK)['rows']:
        slot=r['slot']
        f=OUT/'slots'/slot
        check(digest(f/'seal.json')==r['seal'],'Unsealed')
        hashes=load(f/'seal.json')
        verify(f,{k:hashes[k] for k in ('motion.npz','arrival-wrist.png','arrival-workspace.png')})
        m=unpack(f/'motion.npz')
        t=int(np.flatnonzero(m['stage']==1)[-1])+1
        wr,ws=[camera(f/('arrival-'+name+'.png')) for name in ('wrist','workspace')]
        h=m['q'][t-4:t+1]
        _,parts,_=foreground.crop_pair(wr,ws,h)
        try:
            y=float(visible_hull(wr)[:,1].min())
        except Unseen:
            y=None
        rows.append(dict(slot=slot,goal=table[slot]['goal'],wrist=parts[0].state,workspace=parts[1].state,
                  H2=r['H2']['checked'],upper_row=y,reference_clip=None if y is None else y<333,
                  png=hashes['arrival-wrist.png']))
    publish(FINAL_VIS,dict(authority=digest(REG_VIS),rows=rows,closed_ns=time.time_ns()))
    print(Counter((r['wrist'],r['workspace'],r['H2'],r['reference_clip']) for r in rows))
    for target in sorted({tuple(r['goal']) for r in rows}):
        part=[r for r in rows if tuple(r['goal'])==target]
        print(target,part[0]['slot'],[r['upper_row'] for r in part])

if __name__=='__main__':
    cv2.setNumThreads(1)
    {'register':register,'read':run}[sys.argv[1]]()
