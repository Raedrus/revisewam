"""A two-input intervention is learned in physical units, without a simulator oracle."""
import math
import numpy as np
from training.revision_v2.contracts import check
from training.revision_v2.features import wrist_points
from training.revision_v21_repair.contour import estimate

UNITS=np.array([2.,4.])
CONTROLS=('anchor','constant','x','both')


def optical_features(wrist,fit,endpoint):
    # Same ten-term design as the arrival policy. This is a frozen baseline,
    # never an observed arrival in the current trial.
    pixels=wrist_points(wrist)
    a=(float(pixels[2])-.37)*18
    b=(float(pixels[3])-.72)*6
    design=np.array([1.,a,b,a*a,a*b,b*b,a**3,a*a*b,a*b*b,b**3])
    pos=1000*(design@np.asarray(endpoint))
    centre=fit['parameters']
    prior=np.array([pos+centre[0],centre[4]])
    keys=np.array([prior[0]/5.,prior[1]/8.,centre[0]/30.,(centre[2]+9)/5.])
    check(np.isfinite(keys).all(),'Nonfinite lift features')
    return prior,keys


def regress(features,prior,inputs,outcome,parents):
    """The group vector defines weights only. No fit record enters deployment."""
    n=len(features)
    check(features.shape==(n,4) and prior.shape==inputs.shape==outcome.shape==(n,2)
          and len(parents)==n and n>0,'Incomplete practice')
    check((np.abs(inputs/UNITS).sum(1)<=1+1.e-8).all(),'Unsupported perturbation')
    X=np.column_stack([np.ones(n),features,inputs])
    Y=outcome-prior
    _,groups,counts=np.unique(parents,return_inverse=True,return_counts=True)
    weight=(n/len(counts)/counts[groups])**.5
    X=X*weight[:,None]
    Y=Y*weight[:,None]
    reg=np.diag([0.,.1,.1,.1,.1,.05,.05])
    coeff=np.linalg.solve(X.T@X+reg,X.T@Y)
    replica=np.linalg.lstsq(np.vstack((X,np.sqrt(reg))),np.vstack((Y,np.zeros((7,2)))),rcond=None)[0]
    err=float(abs(coeff-replica).max())
    check(err<1.e-9,'Numerical reproduction failed')
    return coeff,err


def goal_request(coeff,pred,axes):
    """Damped inverse in the measured local map. Units are mm and degrees."""
    check(axes in ('x','both'),'Command axes')
    B=coeff[-2:].T
    if axes=='x':
        v=np.array([-pred[0]*B[0,0]/(B[0,0]**2+.025),0.])
    else:
        v=-np.linalg.solve(B.T@B+np.eye(2)*.025,B.T@pred)
    # Interior of the convex hull of all four applied axis perturbations.
    norm=float(np.abs(v/UNITS).sum())
    return v*(math.tanh(norm)/norm) if norm else v


def prediction(model,wrist,workspace,history,variant):
    check(variant in CONTROLS,'No assignment-dependent controls')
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
