"""Blind, non-promotional check of near-identical starting images across parents."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from training.revision_v2.replay import camera
from training.revision_v2.sensors import pickup_frame
from .contracts import REPORT,digest,load,check,publish_once
from .joint import SCHEDULE,SLOTS
from .joint_audit import LOCK

REPORT_FILE=REPORT/'reset-similarity-review.json'


def assess():
    ledger=load(LOCK)
    measurements=defaultdict(list)
    raw={}
    hashes=[]
    signatures={}
    for row,x in zip(load(SCHEDULE)['rows'],ledger['cases'],strict=True):
        folder=SLOTS/x['slot']
        check(x['slot']==row['slot'] and x['seal']==digest(folder/'seal.json'),'Unregistered reset')
        data=load(folder/'seal.json')
        group=row['group']
        images=[]
        for name in ('start-workspace.png','start-wrist.png'):
            key=digest(folder/name)
            check(key==data[name] and raw.setdefault(key,group)==group,'Identical image across parents')
            images.append(camera(folder/name))
        check(x['source']['views']==[data['start-workspace.png']] and data['motion.npz']==digest(folder/'motion.npz'),
              'Changed raw input')
        with np.load(folder/'motion.npz',allow_pickle=False) as m:
            q=m['initial'][-1]
        center,axis=pickup_frame(*images,q)
        obs=np.r_[center[:2]*1000,np.degrees(np.arctan2(axis[1],axis[0]))]
        measurements[group].append(obs)
        signatures.setdefault(group,set()).update(x['source']['sketches'])
        hashes.append(digest(images[0].tobytes()+images[1].tobytes()))
    pairs=[]
    for a,b in combinations(sorted(measurements),2):
        x,y=map(np.array,(measurements[a],measurements[b]))
        check(len(x)==len(y)==28,'Missing repeats')
        gap=np.maximum(y.min(0)-x.max(0),x.min(0)-y.max(0))
        distances=np.linalg.norm(x[:,None,:2]-y[None,:,:2],axis=2)
        within=max(np.linalg.norm(v[:,None,:2]-v[None,:,:2],axis=2).max() for v in (x,y))
        pairs.append(dict(parents=[a,b],smallest_xy_mm=float(distances.min()),
                     largest_within_xy_mm=float(within),axis_gaps=gap.tolist(),
                     min_sketch_bits=min((i^j).bit_count() for i in signatures[a] for j in signatures[b]),
                     distinct_position=bool(gap[:2].max()>0)))
    check([r['parents'] for r in pairs if r['min_sketch_bits']<=2]==ledger['duplicates'],
          'Unaccounted similarity pair')
    out=dict(lock=digest(LOCK),records=len(hashes),unique_decoded_pairs=len(set(hashes)),
        columns=['x_mm','y_mm','yaw_deg'],groups={p:dict(n=len(v),lo=np.min(v,0).tolist(),hi=np.max(v,0).tolist())
          for p,v in measurements.items()},pairs=pairs,all_positions_distinct=all(x['distinct_position'] for x in pairs),
          changes_gate=False,reuse_allowed=False,scope='Post hoc provenance review of initial sensors only. '
              'Distinct measured positions and byte identities do not prove statistical independence.')
    publish_once(REPORT_FILE,out)
    print('Pairs',len(pairs),'distinct',sum(x['distinct_position'] for x in pairs),
          'unique decoded pairs',len(set(hashes)),'min XY',min(x['smallest_xy_mm'] for x in pairs),
          'max within',max(x['largest_within_xy_mm'] for x in pairs))


if __name__=='__main__':assess()
