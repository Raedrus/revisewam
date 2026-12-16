"""Bounded sampling of independent old-task parents. Setup process only."""
import math
import random
import numpy as np
from .contracts import check,digest,load,serial
from . import temporal_validation as valid,release_rollin as roll,release_ledger as ledger

s=valid.coverage.s
OLD=(roll.signed.SCHEDULE,roll.SCHEDULE,s.old.valid.SCHEDULE,s.old.q.SCHEDULE,s.old.paired.SCHEDULE,
     s.old.SCHEDULE,s.SCHEDULE,valid.coverage.demo.test.SCHEDULE,valid.coverage.demo.SCHEDULE,
     valid.coverage.SCHEDULE,valid.SCHEDULE)
SCALE=10000
LIMIT=np.array([20000,30000,40000])
DIST=14000


def previous():
    books=valid.previous()
    return (*books,ledger.authorize(valid.CYCLE,books,use='screen'))


def old_points():
    # Only assignment metadata is used, never outcomes or stored task images.
    old={r['group']:r['jitter'] for path in OLD for r in load(path)['rows']}
    parents={a.parent:a.preparation for book in previous() for a in book.slots.values()}
    check({k:digest(serial(v)) for k,v in old.items()}==parents,'History not pinned')
    return np.rint(np.asarray(list(old.values()))*SCALE).astype(np.int64)


def lattice(points,limits=LIMIT,distance=DIST):
    """Exact complement of the union of forbidden open boxes on the integer lattice."""
    check(points.shape[1:]==(3,) and np.issubdtype(points.dtype,np.integer) and distance>0,'Grid spec')
    edges=[np.unique(np.r_[-hi,hi+1,col-distance+1,col+distance].clip(-hi,hi+1))
           for col,hi in zip(points.T,limits,strict=True)]
    def grid(c):return np.stack(np.meshgrid(*c,indexing='ij'),-1).reshape(-1,3)
    starts=grid([e[:-1] for e in edges])
    widths=grid([np.diff(e) for e in edges])
    for p in points:
        ok=abs(starts-p).max(1)>=distance
        starts,widths=starts[ok],widths[ok]
    count=int(widths.prod(1).sum())
    lower=starts.min(0) if count else None
    upper=(starts+widths-1).max(0) if count else None
    return dict(available=count,total=math.prod(map(int,2*limits+1)),cells=len(starts),
                lower=lower.tolist() if count else None,upper=upper.tolist() if count else None,
                at_most_one=bool(not count or max(upper-lower)<distance))


def separated(q,old):
    delta=np.asarray(old,dtype=np.int64).reshape(-1,3)-q
    return bool(np.all((np.square(delta[:,:2]).sum(1)>=9000**2)|(abs(delta[:,2])>=10500)))


def draw(seed,n,prior=(),cap=100000):
    check(type(n) is int and 0<n<=64 and type(seed) is int and 0<cap<=100000,'Unbounded request')
    old=old_points()
    used=roll.calibrate.previous()
    for path in (roll.calibrate.LEDGER,roll.entry.SCHEDULE,roll.joint.SCHEDULE,
                 roll.d.demo_support.SCHEDULE,roll.d.SCHEDULE,*OLD,*prior):
        used.update(tuple(r['jitter']) for r in load(path)['rows'])
    previous_new={tuple(r['jitter']) for path in prior for r in load(path)['rows']}
    held=[np.rint(np.array(v)*SCALE).astype(np.int64) for v in sorted(previous_new)]
    rng=random.Random(seed)
    groups=[]
    for i in range(cap):
        tick=np.array([rng.randint(-int(v),int(v)) for v in LIMIT])
        values=(tick/SCALE).tolist()
        if tuple(values) in used or not separated(tick,old):continue
        if any(abs(tick-h).max()<DIST for h in held):continue
        held.append(tick)
        groups.append((values,digest(serial(['motor22',values]))))
        if len(groups)==n:return groups
    raise ValueError('No complete distinct allocation inside fixed search budget')
