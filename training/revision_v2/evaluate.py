"""Independent physical scoring. Never import this module from an actor, trainer or selector."""
import numpy as np
from training.fixture_seat_evaluation.terminal import SeatGeometry,score_terminal
from .contracts import OUT,check,digest,load
from .sensors import tip_pose,finger_gap_m


def envelope(boxes):
    keys=("Seat","EndStopFar","EndStopNear","GuideFarL","GuideNearL","GuideFarR","GuideNearR")
    a=np.asarray([boxes[k] for k in keys],np.float64)
    check(a.shape==(7,2,3) and np.isfinite(a).all() and np.all(a[:,1]>a[:,0]),"Bad bounds")
    seat,far,near,fl,nl,fr,nr=a
    lo=(max(seat[0,0],far[1,0]),max(seat[0,1],fl[1,1],nl[1,1]))
    hi=(min(seat[1,0],near[0,0]),min(seat[1,1],fr[0,1],nr[0,1]))
    check(np.allclose(np.subtract(hi,lo),(.094,.028),atol=2e-5,rtol=0)
          and abs(seat[1,2]-.009)<1e-5,"Unqualified geometry")
    return SeatGeometry(float(seat[1,2]),lo,hi)


def physical(slot):
    folder=OUT/"slots"/slot
    outcome=load(folder/"outcome.json")
    check(digest(folder/"outcome.json")==load(folder/"seal.json")["outcome.json"],"Changed terminal branch")
    if outcome["status"]!="withdrawn":
        return dict(success=False,status=outcome["status"],unaided=False)
    a=load(OUT/"audit_only"/(slot+".json"))
    check(digest(folder/"seal.json")==a["seal"],"Unsealed")
    q=np.asarray(a["q"],np.float32)
    check(outcome["boundaries"]["settled"]-outcome["boundaries"]["withdrawal"]==45,"Settlement")
    g=score_terminal(a["state"],envelope(a["boxes"]),tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
    return dict(status=g["status"],success=g["success"],checks=g["checks"],
                unaided=bool(g["success"] and outcome["source"]=="actor" and outcome["open_commanded"]))
