"""Setup only. Keep the same historical exclusion boxes and prove nominal saturation."""
import random
import numpy as np
from training.revision_v221b import screen as old
from training.revision_v223 import collect as last
from training.revision_v22 import parent_space as p
from training.revision_v22.contracts import load,check,digest,serial


def history():
    paths=(*old.prior.last.HISTORY,old.prior.last.SCHEDULE,old.prior.SCHEDULE,old.SCHEDULE,last.SCHEDULE)
    previous=np.rint(np.array(sorted({tuple(r['jitter']) for path in paths for r in load(path)['rows']}))*p.SCALE).astype(np.int64)
    earlier=p.old_points()
    return earlier,previous,paths


def exhausted(earlier,later):
    # Integer cells have constant L-infinity exclusion. For cylinders, discard a box only
    # when its farthest corner is strictly inside an active exclusion disk.
    def edges(values,lim,distance):
        return np.unique(np.r_[-lim,lim+1,values-distance+1,values+distance].clip(-lim,lim+1))
    ex,ey,ez=[edges(v,lim,p.DIST) for v,lim in zip(later.T,p.LIMIT)]
    ez=np.unique(np.r_[ez,edges(earlier[:,2],p.LIMIT[2],10500)])
    def xy(x,y):return np.stack(np.meshgrid(x,y),-1).reshape(-1,2)
    low=xy(ex[:-1],ey[:-1])
    high=xy(ex[1:]-1,ey[1:]-1)
    boxes=[]
    for z,end in zip(ez,ez[1:]):
        plane=later[abs(later[:,2]-z)<p.DIST,:2]
        mask=(np.max(abs(low[:,None]-plane[None]),2)>=p.DIST).all(1)
        old_xy=earlier[abs(earlier[:,2]-z)<10500,:2]
        for a,b in zip(low[mask],high[mask]):
            if (np.square(np.maximum(abs(old_xy-a),abs(old_xy-b))).sum(1)<9000**2).any():continue
            boxes.append((np.r_[a,z],np.r_[b,end-1]))
    if not boxes:return dict(cells=0,at_most_one=True)
    lo,hi=map(np.asarray,zip(*boxes))
    return dict(cells=len(boxes),lower=lo.min(0).tolist(),upper=hi.max(0).tolist(),
                at_most_one=bool((hi.max(0)-lo.min(0)).max()<p.DIST))


def sample(cfg):
    earlier,later,paths=history()
    bound=exhausted(earlier,later)
    check(bound['at_most_one'] and cfg['parents']==6,'Domain or budget changed')
    used=p.roll.calibrate.previous()
    for path in (p.roll.calibrate.LEDGER,p.roll.entry.SCHEDULE,p.roll.joint.SCHEDULE,
                 p.roll.d.demo_support.SCHEDULE,p.roll.d.SCHEDULE,*p.OLD,*paths,last.roles.ARCHIVE):
        used.update(tuple(r['jitter']) for r in load(path)['rows'])
    rng=random.Random(cfg['seed'])
    parents=[]
    for _ in range(100000):
        direction=1 if len(parents)%2 else -1
        tick=np.array([rng.randint(-20000,20000),rng.randint(-30000,30000),direction*rng.randint(41000,59000)])
        jitter=(tick/10000).tolist()
        if tuple(jitter) in used or not p.separated(tick,earlier) or np.any(abs(later-tick).max(1)<p.DIST):continue
        later=np.vstack([later,tick])
        parents.append((jitter,digest(serial([cfg['cycle'],jitter]))))
        if len(parents)==6:return parents,bound
    raise ValueError('Insufficient distinct setups')
