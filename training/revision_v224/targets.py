"""Sensor target extraction. Never imported by the forecasting process."""
from pathlib import Path
import numpy as np
import torch
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import tip_pose
from training.revision_v2.feedback import lift_ok
from training.revision_v2.handoff import arrival
from training.revision_v2.replay import camera
from .common import check,digest,load


def measurement(folder,name,q):
    scores=load(folder/'outcome.json')
    t=scores['boundaries'].get(name)
    m=dict(midpoint_px=None,gap_mm=None,tip_mm=None,accepted=0.,unresolved=0.,visible=False,
           upper=None,lower=None,boundary=t)
    if t is None:return m
    path=folder/(name+'-wrist.png')
    check(0<t<len(q) and digest(path)==load(folder/'seal.json')[path.name],'Unverified boundary')
    wrist=camera(path)
    point=wrist_points(wrist)
    a,b=[round(960*float(x)) for x in point[2:4]]
    ok=bool(point[-1] and 0<a<b<960 and float(point[5])*960*1280>=300)
    eligible=lift_ok(q[t]) if name=='lift' else arrival(wrist,q[t])
    return dict(midpoint_px=(a+b)/2 if ok else None,gap_mm=1000*float(q[t,7:].sum()),
        tip_mm=1000*float(tip_pose(q[t])[0][2]),accepted=float(eligible is True),
        unresolved=float(eligible is None),visible=ok,upper=a,lower=b,boundary=t)


def vector(obs,ticks):
    def value(k):return float('nan') if obs[k] is None else obs[k]
    return [value('midpoint_px'),value('gap_mm'),value('tip_mm'),ticks,obs['accepted'],obs['unresolved']]


def targets(folder,q,skill,n):
    measure=measurement(folder,('lift','arrival')[skill],q)
    response=vector(measure,n)
    arrival_obs=measurement(folder,'arrival',q)
    categories=[float('nan')]*4
    if measure['visible']:
        k=sum(measure['midpoint_px']>=bound for bound in (432,528,624))
        categories=[float(i==k) for i in range(4)]
    return torch.tensor([*response,float('nan') if not arrival_obs['visible'] else arrival_obs['midpoint_px'],
                         arrival_obs['accepted'],*categories],dtype=torch.float32)
