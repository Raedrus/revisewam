"""Policy state consistency for diagnosis and prospective, separately admitted repairs.

The observed actor encodes 40 recurrent coordinates followed by 24 known
kinematic and task-context coordinates. Only the former are unconstrained.
No measurements after the current packet are required by project().
"""
import torch
from .contracts import check
from .sensors import TOP_DOWN
from training.world_model.models_v2 import B,STATE


def rotvec(m):
    # Unit quaternion with the largest component as pivot. Stable near pi.
    m00,m11,m22=m[...,0,0],m[...,1,1],m[...,2,2]
    a=m[...,2,1]-m[...,1,2]
    b=m[...,0,2]-m[...,2,0]
    c=m[...,1,0]-m[...,0,1]
    xy=m[...,0,1]+m[...,1,0]
    xz=m[...,0,2]+m[...,2,0]
    yz=m[...,1,2]+m[...,2,1]
    candidates=torch.stack([torch.stack(row,-1) for row in (
        [1+m00+m11+m22,a,b,c],[a,1+m00-m11-m22,xy,xz],
        [b,xy,1-m00+m11-m22,yz],[c,xz,yz,1-m00-m11+m22])],-2)
    pivot=candidates.diagonal(dim1=-2,dim2=-1).argmax(-1)
    q=candidates.gather(-2,pivot[...,None,None].expand(*pivot.shape,1,4)).squeeze(-2)
    q=torch.where(q[...,:1]<0,-q,q)
    axis=q[...,1:]
    norm=axis.norm(dim=-1,keepdim=True)
    # Both expressions are finite at the identity, including when backpropagating.
    factor=2*torch.atan2(norm,q[...,:1])/norm.clamp_min(1e-12)
    return axis*torch.where(norm<1e-12,2/q[...,:1].clamp_min(1e-12),factor)


def pose(fk,q):
    arm=q[...,:7].double()
    s,c=arm.sin(),arm.cos()
    z,o=torch.zeros_like(arm),torch.ones_like(arm)
    turn=torch.stack([c,-s,z,s,c,z,z,z,o],-1).unflatten(-1,(3,3))
    orientation=torch.eye(3,dtype=arm.dtype,device=arm.device)
    for j in range(7):
        orientation=orientation@fk.rotations[j].double()@turn[...,j,:,:]
    vector=rotvec(orientation@fk.hand.double()@arm.new_tensor(TOP_DOWN.T))
    tip,_=fk(q)
    return torch.cat([tip,vector.to(q)],-1)


def project(actor,fk,x,u,proposed):
    """Constrain a predicted successor within a skill. Call only before a new skill reset."""
    check(x.shape==proposed.shape and x.shape[-1]==STATE and u.shape==x[...,B:B+9].shape,
          "State-consistency shape")
    q=proposed[...,B:B+9]
    now=pose(fk,x[...,B:B+9])
    later=pose(fk,q)
    return torch.cat([proposed[...,:40],(later-actor.pose_mean)/actor.pose_scale,
                  (later-now)/actor.vel_scale,q[...,7:]/.04,u[...,7:]/.04,
                  x[...,56:B],q,u,(x[...,-1:]+1)%3],-1)

