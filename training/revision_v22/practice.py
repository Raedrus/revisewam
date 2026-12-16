"""Recover original optical-development packets only. No grade or metadata on sensor wire."""
import numpy as np
from training.revision_v2.replay import camera
from training.revision_v21_repair.common import AUTH, SCHEDULE, PRACTICE
from .contracts import ROOT, OUT, REPORT, DESIGN, digest, verify, check, serial, load, publish_once

HAND_PLAN=ROOT/'plans/revision-v22-hand-development.json'


def enrollment():
    check(load(HAND_PLAN)['design']==digest(DESIGN) and not load(HAND_PLAN)['live'], 'Development only')
    check(digest(AUTH)=='5ccb6101e998893dae94d71b524087dc34e9b8244f6cba7f013e263d612d1d1a' and
          load(AUTH)['sources'][str(SCHEDULE.relative_to(ROOT))]==digest(SCHEDULE),'Wrong practice')
    assignments=load(SCHEDULE)['rows']
    check(len(assignments)==len({r['slot'] for r in assignments})==84 and
          len({r['group'] for r in assignments})==12,'Incomplete practice')
    folders=[]
    for row in assignments:
        folder=PRACTICE/'slots'/row['slot']
        start=load(folder/'started.json')
        check(start['role']==row['role']=='motor_practice' and start['slot']==folder.name
              and start['authority']==digest(AUTH),'Ineligible record')
        seal=load(folder/'seal.json')
        verify(folder,{k:seal[k] for k in ('started.json','motion.npz','outcome.json')})
        folders.append((folder,row['group']))
    return folders


def sample(folder,boundary,reference=False):
    check(boundary in ('lift','arrival'),'Non-practice view')
    when=load(folder/'outcome.json')['boundaries'].get(boundary)
    if when is None:
        return None
    with np.load(folder/'motion.npz',allow_pickle=False) as data:
        check(when in data['frames'] and when>=4,'Missing measured packet')
        h=data['q'][when-4:when+1]
    keys=['wrist','workspace']+(['comparison'] if reference else [])
    seal=load(folder/'seal.json')
    names=[boundary+'-'+k+'.png' for k in keys]
    verify(folder,{k:seal[k] for k in names})
    return (*[camera(folder/k) for k in names],h)


if __name__=='__main__':
    from training.revision_v21_repair.contour import estimate
    from training.revision_v21.foreground import crop_pair
    from training.revision_v21.stereo import estimate as stereo
    import cv2
    from collections import Counter
    cv2.setNumThreads(1)
    sources=enrollment()
    publish_once(REPORT/'hand-dev-sources.json',dict(plan=digest(HAND_PLAN),authority=digest(AUTH),
            enrollment=[dict(slot=p.name,parent=g,seal=digest(p/'seal.json')) for p,g in sources]))
    records=[]
    for folder,g in sources:
        for part in ('lift','arrival'):
            packet=sample(folder,part)
            row=dict(slot=folder.name,parent=g,part=part)
            if packet is not None:
                _,pieces,_=crop_pair(*packet)
                row['visibility']=[z.state for z in pieces]
                row['partial']=estimate(*packet)
                row['full']=estimate(*packet,censor=False)
            records.append(row)
    publish_once(OUT/'hand-practice.json',records)
    for part in ('lift','arrival'):
        print(part,Counter((tuple(x.get('visibility',[])),x.get('partial',{}).get('reason')) for x in records if x['part']==part))
