"""Descriptive, no-grade read on every new conditioned trajectory. No control decisions."""
import cv2
import numpy as np
from training.revision_v2.contracts import load,digest,check,DEST
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.revision_v2.handoff import centre,arrival
from .contracts import HERE,REPORT,once
from .opening import LEDGER,BASE,TEST
from .hold_reference import reference
from .handoff import location,gate
from .geometry import Unseen
from .landing import settled,held
from .stereo import estimate
from .visibility import observed_hold


def compute(f):
    info=load(f/"outcome.json")
    m=unpack(f/"motion.npz")
    out=dict(seal=digest(f/"seal.json"),status=info["status"],delta_mm=info["correction_mm"])
    t=info["boundaries"].get("arrival")
    if t is None:
        return out
    h=m["q"][t-4:t+1]
    q=h[-1]
    w,s,v=(camera(f/("arrival-"+n+".png")) for n in ("wrist","workspace","comparison"))
    a=centre(w,q)
    tip=tip_pose(q)[0]
    out.update(legacy_mm=None if a is None else float(np.linalg.norm(a-np.array(DEST[:2]))*1000),
               legacy=arrival(w,q),tip_mm=float(1000*tip[2]),gap_mm=float(1000*finger_gap_m(q)))
    z=observed_hold(w,s,h)
    if z is not None:
        out.update(wrist_mm=location(q,z.parameters[:3]),pitch_deg=z.parameters[4])
    try:
        independent=reference(s,w,v,q)
        xy=location(q,independent["centre_mm"])
        out.update(optical_mm=xy,in_band=gate(q,xy),support=independent["overlap"])
    except Unseen as e:
        out.update(reason=str(e))
    if (f/"request-wrist.png").is_file():
        t=info["request_exposure"]
        h=m["q"][t-4:t+1]
        wr=camera(f/"request-wrist.png")
        try:
            e=estimate(wr,np.zeros_like(wr),h,wrist_only=True)
            if e.stable:
                out.update(before=held(np.array(e.parameters),h[-1]),request_tick=t-info["boundaries"]["arrival"])
        except Unseen:
            pass
    if "settled" in info["boundaries"]:
        out["end"]=settled(camera(f/"settled-comparison.png"),camera(f/"settled-workspace.png"))
    return out


if __name__=="__main__":
    cv2.setNumThreads(1)
    rows=[]
    for r in load(LEDGER)["rows"]:
        if r["role"]==TEST and r["variant"]=="conditioned":
            f=BASE/"slots"/r["slot"]
            check(all(digest(f/k)==v for k,v in load(f/"seal.json").items()),"Altered record")
            rows.append(dict(slot=r["slot"],**compute(f)))
    check(len(rows)==24,"Missing observation")
    once(REPORT/"opening-diagnosis.json",dict(rows=rows,source=digest(HERE/"opening_diagnosis.py"),
        scope="Post-hoc sensor check only. No labels, dispatch or adaptation."))
