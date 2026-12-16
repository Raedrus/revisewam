"""Development audit. One-way comparison of locked optical estimates, no policy updates."""
from collections import Counter
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .contracts import HERE, REPORT, OUT, load, digest, publish_once, check
from .practice import enrollment,sample,HAND_PLAN
from .reference import optical


def pitch(axis):
    return float(-np.rad2deg(np.arcsin(np.clip(axis[2],-1.,1.))))


def main():
    cv2.setNumThreads(1)
    check(load(REPORT/'hand-dev-sources.json')['plan']==digest(HAND_PLAN),'Registration')
    inputs=OUT/'hand-practice.json'
    refs=OUT/'hand-reference.json'
    publish_once(REPORT/'hand-reference-lock.json',
        dict(algorithm=digest(HERE/'reference.py'),comparison=digest(HERE/'observability.py'),
             practice=digest(inputs),registration=digest(REPORT/'hand-dev-sources.json')))
    records=[]
    for folder,g in enrollment():
        for part in ('lift','arrival'):
            packet=sample(folder,part,True)
            if packet is not None:
                w,s,c,h=packet
                value=optical(s,w,c,h[-1])
            else:
                value=dict(reason='absent')
            records.append(dict(slot=folder.name,part=part,measurement=value))
    publish_once(refs,records)
    data=load(inputs)
    summaries=[]
    for part in ('lift','arrival'):
        for visibility in ('clear','housing','crop_edge'):
            group=[]
            for row,ref in zip(data,records,strict=True):
                check((row['slot'],row['part'])==(ref['slot'],ref['part']),'Alignment')
                if row['part']!=part or row.get('visibility',[''])[0]!=visibility:continue
                group.append((row['partial'],ref['measurement']))
            if not group:continue
            compatible=[(x,y) for x,y in group if 'center' in x and 'centre_mm' in y]
            errors=[np.linalg.norm(np.array(x['center'])-y['centre_mm']) for x,y in compatible]
            angles=[abs(x['parameters'][4]-pitch(y['axis'])) for x,y in compatible]
            def quantile(values):
                return np.percentile(values,[50,90,100]).tolist() if values else None
            summary=dict(when=part,visibility=visibility,n=len(group),
                 candidate=sum('center' in x for x,_ in group),
                 reference=Counter(y.get('reason','measured') for _,y in group),joint=len(compatible),
                 euclidean_mm=quantile(errors),pitch_abs_deg=quantile(angles),
                 candidate_over_3mm=sum(1 for e in errors if e>3.))
            summaries.append(summary)
            print(summary,flush=True)
    pairs=[]
    for l,a in zip(data[::2],data[1::2],strict=True):
        if all('parameters' in r['partial'] for r in (l,a)):
            pairs.append([l['partial']['parameters'][4],a['partial']['parameters'][4]])
    x=np.array(pairs)
    publish_once(REPORT/'optical-development.json',dict(reference=digest(refs),summary=summaries,
        paired_pitch=len(x),median_abs_pitch_change=float(np.median(abs(x[:,0]-x[:,1]))),
        p90_abs_pitch_change=float(np.percentile(abs(x[:,0]-x[:,1]),90)),
        authority='Practice observability only. No new threshold or deployment.'))


if __name__=='__main__':
    main()
