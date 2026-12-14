"""Descriptive replay on the first filmed CARRY reset. No judge, setup label or physical score."""
import cv2
import numpy as np
from training.revision_v2.rgb import read_native
from training.revision_v2.contracts import load,digest
from training.revision_v2.replay import unpack
from training.revision_v2.sensors import tip_pose
from .contracts import HERE,REPORT,OUT,once
from .landing import held
from .stereo import estimate
from .geometry import Unseen
from .events import reduce_events


def replay(folder):
    m=unpack(folder/"motion.npz")
    info=load(folder/"outcome.json")
    req=reduce_events(m,info).D.tick
    if req is None or not reduce_events(m,info).D.value:
        return []
    a=info["boundaries"]["arrival"]
    q=m["q"]
    ts=[int(t) for t in m["frames"] if a<=t<=req]
    selected={ts[0],ts[-1]}
    for h in (55,45,40,35,30,25,20):
        crossings=[t for t in ts if tip_pose(q[t])[0][2]*1000<h]
        if crossings:
            selected.add(crossings[0])
    rows=[]
    for t,ws,w in read_native(folder,m["frames"]):
        if t not in selected:
            continue
        r=dict(until_request=int(req-t),tip_z_mm=float(tip_pose(q[t])[0][2]*1000),t=t)
        try:
            e=estimate(w,np.zeros_like(w),q[t-4:t+1],wrist_only=True)
            if e.stable:
                r.update(held(np.array(e.parameters),q[t]))
            else:
                r.update(reason="uncertain silhouette")
        except Unseen as err:
            r.update(reason=str(err))
        rows.append(r)
    return rows


if __name__=="__main__":
    cv2.setNumThreads(1)
    results=[]
    for r in load(REPORT/"carry-assignments.json")["rows"]:
        if not r["native"]:
            continue
        folder=OUT/"slots"/r["slot"]
        row=replay(folder)
        print(r["slot"],[(round(t["tip_z_mm"]),round(t.get("x_mm",-999),2)) for t in row],flush=True)
        results.append(dict(slot=r["slot"],seal=digest(folder/"seal.json"),exposures=row))
    once(REPORT/"approach-optics.json",dict(rows=results,source=digest(HERE/"approach_read.py"),
         solver=digest(HERE/"landing.py"),scope="First filmed reset. Observation only."))
