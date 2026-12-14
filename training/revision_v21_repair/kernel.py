"""Local residual calibration. The model input is only the two wrist contour limits."""
import math
import numpy as np
from training.revision_v2.contracts import check

def xy(design):
    # Recover Euclidean distances in the native camera's vertical pixel scale.
    d=np.asarray(design,dtype=np.float64)
    check(d.shape==(2,) and np.isfinite(d).all(),'Invalid lift observation')
    return d*np.array([960./18,960./6])

def validate(head):
    check(set(head)=={'x','y','h'} and type(head['h']) in (float,int) and
          0<head['h']<1e4 and 0<len(head['x'])==len(head['y'])<=84,'Calibration schema')
    x=np.asarray(head['x'],float)
    y=np.asarray(head['y'],float)
    check(x.shape==(len(y),2) and y.ndim==1 and np.isfinite(x).all() and
          np.isfinite(y).all(),'Invalid reference arrays')
    return x,y

def local(head,design):
    x,y=validate(head)
    kernel=np.exp(-.5*np.square((x-xy(design))/head['h']).sum(axis=1))
    return float(kernel@y/(1+kernel.sum()))

def residual(model,design):
    check(set(model) in ({'arrival'},{'arrival','drift'}),'Unexpected update')
    return sum(local(head,design) for head in model.values())

def predict(model,prior,design):
    v=np.asarray(prior,float)
    check(v.shape==(3,) and np.isfinite(v).all(),'Invalid prior')
    return float(v@np.r_[1.,design]+residual(model,design))

def admitted(mm):
    return math.isfinite(mm) and abs(mm)<=12.
