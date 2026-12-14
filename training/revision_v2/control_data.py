"""Causal encoder windows and masked imitation labels on approved training slots."""
import numpy as np
from .contracts import OUT,HORIZON,STRIDE,check,PickupV2,DEST
from .sensors import tip_pose


def grasp_goal(loc, intent):
    """World frame target point, orientation, and normalized requested action."""
    axis=np.array(loc["tab_axis"])
    yaw=np.arctan2(axis[1],axis[0])
    xy=np.asarray(loc["tab_xyz"])[:2]+axis*intent.x*.001
    return np.r_[xy,intent.z*.001,yaw,intent.normalized()].astype(np.float32)


def steps(q,u,valid=None):
    """Row k is relative to q_t, not to a future measurement."""
    n=len(u)
    check(len(q)==n+1 and n>0,"Missing post-action observation")
    index=np.arange(n)[:,None]+np.arange(HORIZON)[None,:]
    mask=index<n
    ix=index.clip(max=n-1)
    if valid is not None:
        mask &= valid[ix]
    chunk=np.concatenate([u[ix,:7]-q[:-1,None,:7],u[ix,7:8]],-1)
    events=(index==n-1).astype(np.int64)
    chunk[~mask]=0.
    events[~mask]=-100
    return chunk,events,mask


def views(stage,crops):
    # GRASP pickup and start wrist. CARRY wrist only. PLACE nest and hand.
    ids=((0,1),(1,2),(3,2))[stage]
    return crops[:,ids,:,:,:]


def align(m,stage):
    at=np.flatnonzero(m["stage"]==stage)
    check(len(at)>0 and np.all(np.diff(at)==1),"Noncontiguous skill")
    lo,hi=at[0],at[-1]+1
    f=m["frames"]
    ids=np.searchsorted(f,at,side="right")-1
    age=at-f[ids]
    check(ids.min()>=0 and age[0]==0 and np.all((age>=0)&(age<STRIDE)),"Noncausal images")
    qall=np.concatenate([m["initial"][:-1],m["q"]])
    qhist=qall[at[:,None]+np.arange(5)]
    check(np.array_equal(qhist[:,-1],m["q"][lo:hi]),"State indexing")
    prev=np.concatenate((m["rest"][None],m["targets"]))[at]
    return lo,hi,ids,age,qhist,prev


def episode(row,stage):
    # Deliberately no open-ended loader and no access to audit_only.
    from .replay import audit,unpack
    check(row["role"]=="demo_fit","Only demo_fit is an imitation source")
    m,cmd,info=audit(row,False)
    check(cmd["source"]=="teacher","Expected expert targets")
    if stage not in m["stage"]:
        return None
    lo,hi,ids,age,hist,prev=align(m,stage)
    q=m["q"][lo:hi+1]
    u=m["targets"][lo:hi]
    goal=grasp_goal(cmd["local"],PickupV2(*cmd["goal"])) if stage==0 else np.array(DEST,np.float32)
    frames=unpack(OUT/"slots"/row["slot"]/"images.npz")["crops"]
    unique,idx=np.unique(ids,return_inverse=True)
    crops=views(stage,frames[unique])
    chunk,events,mask=steps(q,u)
    return dict(q=q,prev=prev,goal=goal,age=age,hist=hist,crops=crops,frame_idx=idx,
                chunk=chunk,events=events,mask=mask)

