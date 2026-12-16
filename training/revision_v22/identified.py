"""Canonical calibration feature order. Reuse the deployed polynomial byte for byte."""
import numpy as np
import torch
from training.revision_v2.actors import point_design
from training.revision_v2.features import wrist_points
from training.revision_v2.contracts import check
from training.revision_v21_repair.contour import estimate
from .carry_adapter import regress, goal_request, UNITS, CONTROLS


def optical_features(wrist,fit,endpoint):
    design=point_design(torch.from_numpy(wrist_points(wrist)))
    pos=1000*float(design@torch.as_tensor(endpoint,dtype=design.dtype))
    centre=fit['parameters']
    prior=np.array([pos+centre[0],centre[4]])
    keys=np.array([prior[0]/5.,prior[1]/8.,centre[0]/30.,(centre[2]+9)/5.])
    check(np.isfinite(keys).all(),'Nonfinite measured features')
    return prior,keys


def prediction(model,wrist,workspace,history,variant):
    check(variant in CONTROLS,'Unknown intervention')
    if variant=='anchor':
        return dict(extra=[0.,0.])
    fit=estimate(wrist,workspace,history)
    if 'parameters' not in fit:
        return dict(reason='unresolved_lift')
    prior,x=optical_features(wrist,fit,model['endpoint'])
    distance=float(np.linalg.norm(np.atleast_2d(model['support'])-x,axis=1).min())
    if distance>model['radius']:
        return dict(reason='outside_support',distance=distance)
    coeff=np.asarray(model['coefficient'])
    pred=prior+np.r_[1.,x]@coeff[:-2]
    request=(np.array(model['constant']) if variant=='constant' else goal_request(coeff,pred,variant))
    check(np.isfinite(request).all() and abs(request/UNITS).sum()<=1.+1.e-8,'Unsafe extrapolation')
    return dict(extra=request.tolist(),distance=distance,prediction=pred.tolist())
