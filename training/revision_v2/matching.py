"""Pair reset views from the same preparation. Preserve the live reset as a separate record."""
import numpy as np
from .contracts import OUT,ROOT,check,load,digest,publish,verify
from .sensors import pickup_frame
from .collect import png,npz
from .replay import unpack,camera

DEVELOP=ROOT/"plans/revision-v2-development.json"


def compatible(reset,source,q,q0,cfg):
    xy1,v1=pickup_frame(*reset,q)
    xy2,v2=pickup_frame(*source,q0)
    d=float(np.linalg.norm(xy1[:2]-xy2[:2])*1000)
    a=float(np.degrees(np.arccos(np.clip(v1@v2,-1,1))))
    j=float(abs(q-q0).max())
    return dict(position_mm=d,angle_deg=a,joints=j,
        eligible=d<=cfg["max_sensed_xy_delta_mm"] and a<=cfg["max_sensed_axis_delta_deg"]
                 and j<=cfg["max_joint_delta"])


class Matched:
    def __init__(self,env,folder,identity):
        self.env=env
        self.folder=folder
        self.ref=OUT/"matched"/identity
        self.first=True

    def __getattr__(self,key):
        return getattr(self.env,key)

    def capture(self):
        raw,q=self.env.capture()
        if not self.first:
            return raw,q
        self.first=False
        k=("workspace","wrist")
        ref=self.ref
        original=[raw[name] for name in k]
        if not ref.exists():
            ref.mkdir(parents=True,exist_ok=False)
            for name in k:
                png(ref/(name+".png"),raw[name])
            npz(ref/"joints.npz",q=q)
            publish(ref/"seal.json",{p.name:digest(p) for p in ref.iterdir()})
        verify(ref,load(ref/"seal.json"))
        common=[camera(ref/(name+".png")) for name in k]
        q0=unpack(ref/"joints.npz")["q"]
        agreement=compatible(original,common,q,q0,load(DEVELOP)["matching"])
        result=dict(raw)
        for i,name in enumerate(k):
            png(self.folder/("fresh-"+name+".png"),original[i])
            if agreement["eligible"]:
                result[name]=common[i]
        publish(self.folder/"match.json",dict(reference=digest(ref/"seal.json"),**agreement))
        return result,q
