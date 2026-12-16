"""Offline, support-constrained CARRY proposal. No assignment, outcome or simulator input."""
import numpy as np
from scipy.spatial import ConvexHull
from .identified import optical_features
from training.revision_v2.contracts import check
from training.revision_v21_repair.contour import estimate

CONTROLS=('anchor','constant','x','both','prior_same_support')
LIMITS=np.array([10.,8.])


def inverse(B,error,x_only=False):
    check(B.shape==error.shape+(2,) and error.shape==(2,) and np.isfinite(B).all()
          and np.isfinite(error).all(),'Unresolved inverse')
    if x_only:
        v=np.array([-error[0]*B[0,0]/(B[0,0]**2+.025),0.])
    else:
        v=-np.linalg.solve(B.T@B+np.eye(2)*.025,B.T@error)
    return LIMITS*np.tanh(v/LIMITS)


def local_constraints(x,cloud,group,actions,radius):
    # A command must lie in the intersection of two distinct local parents'
    # action hulls. Each hull contains a measured zero reference. Use only
    # nearby commands in each parent, never a global Cartesian product.
    dist=np.linalg.norm(cloud-x,axis=1)
    feasible=[]
    for key in np.unique(group):
        mask=(group==key)&(dist<=radius)
        points=np.unique(actions[mask],axis=0)
        if len(points)<3 or not np.any((points==0).all(1)) or np.linalg.matrix_rank(points)<2:continue
        extent=float(np.min(dist[mask]))
        feasible.append((extent,int(key),ConvexHull(points).equations))
    if len(feasible)<2:return None
    return np.concatenate([h for _,_,h in sorted(feasible,key=lambda r:r[:2])[:2]])


def project(proposal,constraints,base,x_only=False):
    """Exact nearest feasible point in the 2D polytope, including edges and corners."""
    check(abs(base)<=12 and np.isfinite(proposal).all() and np.isfinite(constraints).all(),
          'Illegal base or response')
    upper=min(10.,11.95-base) if base<11.95 else 0.
    lower=max(-10.,-11.95-base) if base>-11.95 else 0.
    pitch=0. if x_only else 8.
    p=np.vstack([constraints,[1.,0.,-upper],[-1.,0.,lower],[0.,1.,-pitch],[0.,-1.,-pitch]])
    normals,bias=p[:,:2],p[:,2]
    check(np.all(bias<=1e-8),'Missing measured origin')
    candidates=[proposal,np.zeros(2)]
    for i,n in enumerate(normals):
        candidates.append(proposal-n*((proposal@n+bias[i])/(n@n)))
        for j in range(i):
            mat=normals[[i,j]]
            if abs(np.linalg.det(mat))>1e-9:
                candidates.append(np.linalg.solve(mat,-bias[[i,j]]))
    points=np.stack(candidates)
    points=points[np.all(points@normals.T+bias<=1.e-8,axis=1)]
    best=points[np.argmin(np.square(points-proposal).sum(1))]
    if x_only:best[1]=0.
    wire=best.astype(np.float32).astype(float)
    check(np.max(normals@wire+bias)<=1.e-6 and abs(base+wire[0])<=12 and
          np.all(abs(wire)<=LIMITS),'Unattainable command')
    return wire


def propose(model,prior,x,base,arm):
    check(arm in CONTROLS,'Unknown decoder')
    if not np.isfinite(base) or abs(base)>12:return dict(reason='range_stop')
    if arm=='anchor':return dict(extra=[0.,0.])
    if np.linalg.norm(np.asarray(model['original_support'])-x,axis=1).min()>model['radius']:
        return dict(reason='outside_prior_support')
    constraints=local_constraints(x,np.asarray(model['support']),np.asarray(model['block']),
                                 np.asarray(model['commands']),model['radius'])
    if constraints is None:return dict(reason='no_paired_response')
    coeff=np.asarray(model['original'] if arm=='prior_same_support' else model['coefficient'])
    error=prior+np.r_[1.,x]@coeff[:-2,:2]
    request=(np.asarray(model['constant']) if arm=='constant'
             else inverse(coeff[-2:,:2].T,error,arm=='x'))
    u=project(request,constraints,base,arm=='x')
    return dict(extra=u.tolist(),request=request.tolist(),prediction=error.tolist(),
                constrained=bool(np.linalg.norm(request-u)>1.e-6))


def predict(model,wrist,workspace,history,arm):
    # Derive the cumulative reference from this packet only.
    from training.revision_v2.features import wrist_points
    from training.revision_v2.actors import point_design
    import torch
    design=point_design(torch.from_numpy(wrist_points(wrist))).numpy()[:3].astype(float)
    base=float(design@np.asarray(model['delta']))
    if arm=='anchor':return propose(model,None,None,base,arm)
    optical=estimate(wrist,workspace,history)
    if 'parameters' not in optical:return dict(reason='unresolved_lift')
    prior,x=optical_features(wrist,optical,model['endpoint'])
    return propose(model,prior,x,base,arm)
