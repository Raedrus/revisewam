"""Shadow option model. No schedule, timestamps, outcomes or simulation I/O at query."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from training.revision_v2.sensors import tip_pose

OPTIONS=("grasp","carry","place","stop")


@dataclass(frozen=True,slots=True)
class Reading:
    # Same fixed crop order for every option, including STOP.
    rgb: np.ndarray
    q: np.ndarray

    def __post_init__(self):
        if (self.rgb.shape!=(4,128,128,3) or self.rgb.dtype!=np.uint8 or
            self.q.shape!=(5,9) or self.q.dtype!=np.float32 or not np.isfinite(self.q).all()):
            raise ValueError("Malformed sensor window")

    def descriptor(self):
        # Joint summary and uniformly downsampled camera views. No skill-specific encoder.
        im=np.stack([cv2.resize(v,(12,12),interpolation=cv2.INTER_AREA) for v in self.rgb])
        color=im.astype(float).flatten()/255
        q=self.q.astype(float)
        joint=np.r_[q[-1,:7],q[-1,7:]/.04,(q[-1,:7]-q[0,:7])/.1,tip_pose(q[-1])[0]]
        return joint/np.sqrt(joint.size),color/np.sqrt(color.size)


@dataclass(frozen=True,slots=True)
class Prediction:
    option: str
    supported: tuple
    scores: tuple
    expected_endpoint: tuple


def features(items,view):
    if view not in ("rgb","joint","both"):
        raise ValueError("Unknown channel")
    joints,images=map(np.stack,zip(*(x.descriptor() for x in items)))
    return {"joint":joints,"rgb":images,"both":np.column_stack((joints,images))}[view]


class ProgressModel:
    """Nonparametric conditional endpoint dynamics with finite horizon backups.

    Each example is (entry reading, option, measured exit reading). STOP is an
    observed terminal decision, never a certificate that the object seated.
    """
    def __init__(self,transitions,calibration,*,view="both",k=3,horizon=3,discount=.95,
                 shuffle_seed=None):
        if not 0<discount<=1 or horizon<1 or k<1:
            raise ValueError("Invalid planning settings")
        self.view=view
        self.k=k
        src,op,dst=zip(*transitions)
        self.x=features(src,view)
        self.a=np.array([OPTIONS.index(o) for o in op])
        self.groups=[np.flatnonzero(self.a==j) for j in range(len(OPTIONS))]
        if min(map(len,self.groups))<k:
            raise ValueError("Insufficient action demonstrations")
        # Shuffle exits across skills, preserving every entry and action for the control.
        if shuffle_seed is not None:
            dst=[dst[i] for i in np.random.default_rng(shuffle_seed).permutation(len(dst))]
        next_x=features(dst,view)
        self.end=np.stack([np.r_[tip_pose(r.q[-1])[0],r.q[-1,7:].sum()] for r in dst])
        cal,labels=zip(*calibration)
        dist,_=self.neighbours(features(cal,view))
        self.radius=[]
        self.scale=[]
        for j,name in enumerate(OPTIONS):
            per=dist[np.array(labels)==name,j,-1]
            if not len(per):
                raise ValueError("Missing support anchors")
            self.radius.append(max(1e-9,float(per.max())))
            self.scale.append(max(1e-9,float(np.median(per))))
        # Terminal utility is clearance from sensors, without a task-success label.
        # STOP is always a legal abstention from motion at a supported terminal state.
        self.terminal=np.array([float(s.q[-1,7:].sum()>=.045 and tip_pose(s.q[-1])[0][2]>=.09)
                                for s in src])
        self.discount=discount
        self.future=np.zeros(len(src))
        for _ in range(horizon):
            val,_,_=self.backup(next_x)
            self.future=val.max(1)

    def neighbours(self,x):
        d=cdist(x,self.x)
        ids=np.stack([g[np.argsort(d[:,g],axis=1,kind="stable")[:,:self.k]]
                      for g in self.groups],axis=1)
        return np.take_along_axis(d[:,None,:],ids,axis=2),ids

    def backup(self,x):
        d,idx=self.neighbours(x)
        scale=np.array(self.scale)
        support=d[:,:,-1]<=self.radius
        like=np.exp(-.5*(d[:,:,-1]/scale)**2)
        w=np.exp(-.5*((d-d[:,:,:1])/scale[None,:,None])**2)
        w/=w.sum(-1,keepdims=True)
        # For each candidate, draw its measured successor distribution and use
        # the best supported continuation. No successor skill label is supplied.
        val=self.discount*(w*self.future[idx]).sum(-1)
        val[:,-1]=(w[:,-1]*self.terminal[idx[:,-1]]).sum(1)
        endpoint=(w[...,None]*self.end[idx]).sum(2)
        return np.where(support,like*val,0.),support,endpoint

    def decide(self,reading):
        if type(reading) is not Reading:
            raise TypeError("Only a sensor reading is accepted")
        score,mask,end=self.backup(features([reading],self.view))
        best=int(score[0].argmax())
        name=OPTIONS[best] if score[0,best]>0 else ("stop" if mask[0,-1] else "abstain")
        return Prediction(name,tuple(map(bool,mask[0])),tuple(map(float,score[0])),
                          tuple(tuple(map(float,v)) for v in end[0]))

    def direct(self,reading):
        if type(reading) is not Reading:
            raise TypeError("Only a sensor reading is accepted")
        d,_=self.neighbours(features([reading],self.view))
        return OPTIONS[int(d[0,:,0].argmin())]

