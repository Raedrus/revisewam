"""Fit-only image and encoder diagnosis. No task outcomes or simulator state."""
from collections import Counter
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import unpack
from training.revision_v21.handoff import evidence
from .contracts import ROOT,HERE,DESIGN,OUT,check,digest,serial,verify,hashes,load,publish
from . import signed_demo as teacher,release_rollin as roll,release_ledger as ledger
from .clearance_teacher import align

REPORT=ROOT/'reports/revision-v22-stability-20261215'
PLAN=ROOT/'plans/revision-v22-motor-sensing.json'
AUTH=REPORT/'sensing-authority.json'
RESULT=REPORT/'sensing-result.json'


def books():
    a=ledger.authorize(teacher.CYCLE)
    b=ledger.authorize(roll.CYCLE,(a,))
    return [('demo_fit',teacher.STORE,a),('actor_rollin_fit',roll.STORE,b)]


def register():
    data=books()
    plan=load(PLAN)
    check(not AUTH.exists() and not RESULT.exists() and plan['design']==digest(DESIGN) and
          [role for role,_,_ in data]==plan['roles'] and not any(plan[k] for k in (
              'live','training','promotion','confirmation','external')),'Offline scope')
    files=[DESIGN,PLAN,HERE/'hold_stability.py',HERE/'clearance_teacher.py',
           HERE/'tests/test_hold_stability.py',HERE/'release_ledger.py',
           ROOT/'training/revision_v21/handoff.py',ROOT/'training/revision_v2/sensors.py',
           ledger.locked(teacher.CYCLE),ledger.locked(roll.CYCLE)]
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),heads=[b.head for _,_,b in data],
                      roles=plan['roles'],promotion=False,confirmation=False,training=False))


def edge(image):
    check(image.shape==(128,128,3) and image.dtype==np.uint8,'Expected wrist crop')
    mask,_=evidence(image)
    _,ids,stats,_=cv2.connectedComponentsWithStats(mask,8)
    region=ids[80:96,58:70]
    labels=region[region>0]
    if not len(labels):return None
    k=int(np.bincount(labels).argmax())
    keep=ids==k
    strip=keep[:,58:70]
    if stats[k,4]<200 or not strip.any(0).all():return None
    top=float(np.median(strip.argmax(0)))
    if top<=1 or top>=79:return None
    band=keep[80:96]
    if not band.any(1).all():return None
    center=float(np.median((band.argmax(1)+127-band[:,::-1].argmax(1))*.5))
    return np.array([top,center])


def first(m):
    ix=np.flatnonzero((m['stage']==2)&(m['targets'][:,7:].sum(axis=1,dtype=np.float64)>=.045))
    return int(ix[0]) if len(ix) else None


def observe(folder,book):
    k=folder.name
    source=book.sources[k]
    check(digest(folder/'seal.json')==source.payload,'Unsigned source')
    seal=load(folder/'seal.json')
    verify(folder,{'motion.npz':seal['motion.npz']})
    m=unpack(folder/'motion.npz')
    out=dict(slot=k,parent=book.slots[k].parent,seal=source.payload,requested=False)
    t=first(m)
    if t is None:return out
    verify(folder,{n:seal[n] for n in ('images.npz','admission.json')})
    gate=load(folder/'admission.json')
    j=gate['tick']
    check(gate['decision']['admit'] is True and j==int(np.flatnonzero(m['stage']==2)[0]),'Unapproved entry')
    start=m['q'][j]
    gap=m['q'][:,7:].sum(1,dtype=np.float64)*1000.
    targets=m['targets'][:,7:].sum(1,dtype=np.float64)*1000.
    desired,B=align(gate['measurement']['parameters'],'yaw')
    pos,A,_=tip_pose(m['q'][t])
    early=np.flatnonzero(targets[j:t]>=16.)
    closed_until=int(j+early[0]) if len(early) else t
    out.update(requested=True,closed_reads=closed_until-j,partial=int(len(early)),gap_mm=float(gap[t]),
               early_loss=bool((gap[j:t+1]<16.).any()),xy_mm=float(1000*np.linalg.norm(pos[:2]-desired[:2])),
               dz_mm=float(1000*(pos[2]-desired[2])),angle_deg=float(
                  np.degrees(Rotation.from_matrix(A@B.T).magnitude())),movement=None)
    ids=np.flatnonzero((m['frames']>=j)&(m['frames']<=closed_until))
    if len(ids)<2:return out
    a,b=ids[0],ids[-1]
    check(m['frames'][a]==j and m['frames'][b]<=t,'Late exposure')
    if np.max(abs(gap[j:m['frames'][b]+1]-gap[j]))>.5:return out
    crops=unpack(folder/'images.npz')['crops']
    x,y=edge(crops[a,2]),edge(crops[b,2])
    if x is not None and y is not None:out['movement']=(y-x).tolist()
    return out


def summarize(rows):
    examples=[r for r in rows if r['requested']]
    visible=[r for r in examples if r['movement'] is not None]
    moved=[r for r in visible if max(abs(np.asarray(r['movement'])))>=2.]
    partial=[r for r in examples if r['partial']]
    def pct(values):
        return np.percentile(values,[50,90,100]).tolist() if len(values) else []
    return dict(assigned=len(rows),parents=len(set(r['parent'] for r in rows)),
        requested=len(examples),tracked=len(visible),moved=len(moved),
        moved_groups=len(set(r['parent'] for r in moved)),partial=len(partial),
        partial_groups=len(set(r['parent'] for r in partial)),
        early_loss=sum(r['early_loss'] for r in examples),dx=pct([r['xy_mm'] for r in examples]),
        dz=pct([abs(r['dz_mm']) for r in examples]),angle=pct([r['angle_deg'] for r in examples]),
        edge_delta=pct([abs(r['movement'][0]) for r in visible]),
        lateral_delta=pct([abs(r['movement'][1]) for r in visible]),
        sufficient=len(moved)*4>=len(examples) and len(set(r['parent'] for r in moved))>=2)


def analyze():
    cv2.setNumThreads(1)
    ctx=load(AUTH)
    verify(ROOT,ctx['sources'])
    stats={}
    records={}
    for k,(role,store,book) in enumerate(books()):
        check(ctx['heads'][k]==book.head and ctx['roles'][k]==role,'Changed provenance')
        rows=[observe(store/slot,book) for slot in book.sources]
        check(all(book.slots[r['slot']].role==role for r in rows),'Cross-role transfer')
        records[role]=rows
        stats[role]=summarize(rows)
        print(role,stats[role],flush=True)
    publish(RESULT,dict(stats=stats,records=records,authority=digest(AUTH),
            motivates_remeasurement=all(x['sufficient'] for x in stats.values()),
            promotion=False,training=False,external=False))


if __name__=='__main__':
    {'register':register,'analyze':analyze}[sys.argv[1]]()
